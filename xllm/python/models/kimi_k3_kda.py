# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import torch
from torch import nn
from xllm_kernel.ops.attention.gdn import causal_conv1d_prefill
from xllm_kernel.ops.attention.kda import causal_conv1d_update_v2, chunk_kda_fwd, recurrent_kda
from xllm_kernel.ops.normalization import l2_norm

from xllm.python.attention.backend import AttentionMetadata, host_query_boundaries, resolve_linear_state_io_indices
from xllm.python.layers import Attention, ColumnParallelLinear, RowParallelLinear
from xllm.python.layers.kda import KdaForgetGate
from xllm.python.model_executor.forward_context import get_forward_context
from xllm.python.models.kimi_k3_moe import build_projection, load_projection

if TYPE_CHECKING:
    from xllm.python.model_loader import ScopedWeightLoader
    from xllm.python.models.kimi_k3 import KimiK3TextConfig, ParallelConfig

_L2NORM_EPS = 1e-6


@dataclass
class KimiK3KDAMetadata:
    query_start_loc: torch.Tensor
    state_indices: torch.Tensor
    initial_slots: torch.Tensor | None = None
    reset_mask: torch.Tensor | None = None
    cu_seqlens_host: list[int] | None = None
    conv_state_indices_host: list[int] | None = None
    conv_initial_state_mode_host: list[int] | None = None
    verify: bool = False
    restore: tuple[torch.Tensor, torch.Tensor] | None = None

    @classmethod
    def build(cls, raw: AttentionMetadata, tokens: int) -> KimiK3KDAMetadata:
        read_indices, write_indices = resolve_linear_state_io_indices(raw)
        if write_indices is None:
            raise RuntimeError("Kimi KDA requires framework linear-state slots")
        prefill = raw.is_prefill or raw.is_chunked_prefill
        num_seqs = write_indices.numel()
        if write_indices.shape != (num_seqs,) or (not prefill and num_seqs > tokens):
            raise ValueError("Kimi KDA requires one state slot per sequence")
        starts = raw.q_cu_seq_lens
        if starts.shape != (num_seqs + 1,):
            raise RuntimeError("Kimi KDA requires one cumulative query boundary per state slot")
        if not prefill:
            return cls(starts, torch.where(write_indices > 0, write_indices, -1), verify=tokens > num_seqs)
        if raw.has_initial_state is None or raw.has_initial_state.shape != (num_seqs,):
            raise RuntimeError("Kimi KDA prefill requires one initial-state flag per sequence")
        offsets = host_query_boundaries(raw)
        if offsets is None:
            raise RuntimeError("Kimi KDA prefill requires host query boundaries")
        has_initial_state = raw.has_initial_state.bool()
        modes = [int(value) for value in has_initial_state.cpu().tolist()]
        slots = write_indices.long()
        restore = reset_mask = None
        initial_slots = slots if any(modes) else None
        if initial_slots is not None:
            if read_indices is not write_indices:
                valid = (write_indices > 0) & has_initial_state
                initial_slots = torch.where(valid, read_indices, write_indices).long()
                restore = slots[valid], initial_slots[valid]
            if not all(modes):
                reset_mask = (~has_initial_state).view(-1, 1, 1, 1)
        return cls(
            starts,
            slots,
            initial_slots,
            reset_mask,
            offsets,
            write_indices.cpu().tolist(),
            modes,
            restore=restore,
        )

    @cached_property
    def recurrent_layout(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        slots = self.state_indices
        padding = slots < 0
        count = slots.numel()
        if count == 1:
            return self.query_start_loc, slots.long().contiguous(), padding, None, None
        # Pack live rows first and represent padding as empty sequences for recurrent_kda.
        positions = torch.arange(count, device=slots.device, dtype=torch.float32)
        order = torch.argsort(padding.float() * count + positions)
        counts = (~padding).cumsum(0, dtype=torch.int32)
        boundaries = torch.arange(count + 1, device=slots.device, dtype=torch.int32).minimum(counts[-1])
        return boundaries, slots.long().index_select(0, order), padding, order, (counts - 1).clamp_min(0)


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    if x.dtype == torch.bfloat16:
        return l2_norm(x, _L2NORM_EPS)
    x32 = x.float()
    return (x32 * torch.rsqrt((x32 * x32).sum(-1, keepdim=True) + _L2NORM_EPS)).to(x.dtype)


class KimiK3KDAAttention(Attention):
    conv_weight_t: torch.Tensor | None

    def __init__(
        self,
        config: KimiK3TextConfig,
        parallel: ParallelConfig,
        layer_id: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        linear_attn_config = config.linear_attn_config
        heads = int(linear_attn_config["num_heads"])
        dim = int(linear_attn_config["head_dim"])
        tp_size = parallel.tp_size
        super().__init__(heads, heads, dim, sliding_window=0, layer_id=layer_id)
        hidden_size = config.hidden_size
        self.conv_size = int(linear_attn_config["short_conv_kernel_size"])
        lower_bound = linear_attn_config["gate_lower_bound"]
        self.hidden_size = hidden_size
        self.parallel = parallel
        self.local_num_heads = self.num_heads // tp_size
        self.local_projection_size = self.local_num_heads * self.head_dim
        self.o_norm_eps = config.rms_norm_eps
        local_proj = self.local_projection_size

        for name in ("q_proj", "k_proj", "v_proj"):
            setattr(
                self,
                name,
                build_projection(
                    hidden_size,
                    local_proj,
                    tp_size,
                    quantized=config.uses_quantized_weights,
                    dtype=dtype,
                    device=device,
                ),
            )
        self.g_proj = ColumnParallelLinear(hidden_size, local_proj, tp_size, dtype=dtype, device=device)
        self.b_proj = ColumnParallelLinear(hidden_size, self.local_num_heads, tp_size, dtype=dtype, device=device)
        self.f_a_proj = ColumnParallelLinear(hidden_size, self.head_dim, tp_size, dtype=dtype, device=device)
        self.forget_gate = KdaForgetGate(self.head_dim, self.local_num_heads, lower_bound).to(
            device=device, dtype=dtype
        )
        self.register_buffer("conv_weight_t", None, persistent=False)
        self.o_norm_weight = nn.Parameter(torch.empty(self.head_dim, dtype=dtype, device=device), requires_grad=False)
        self.o_proj = RowParallelLinear(
            local_proj,
            hidden_size,
            tp_size,
            dtype=dtype,
            device=device,
            reduce_results=False,
            use_checkpoint_layout=True,
        )

    def load_weights(self, weights: ScopedWeightLoader) -> set[str]:
        if self.conv_weight_t is not None:
            raise RuntimeError("Kimi KDA cannot reload weights after layout preparation")
        loaded: set[str] = set()

        def load(parameter: torch.Tensor, name: str, dim: int | None = None) -> None:
            weights.load_tensor(parameter, name, dim=dim, rank=self.parallel.tp_rank, world_size=self.parallel.tp_size)
            loaded.add(name)

        for name in ("q_proj", "k_proj", "v_proj"):
            loaded.update(load_projection(getattr(self, name), weights, name, self.parallel))
        load(self.forget_gate.f_b_proj.weight, "f_b_proj.weight", 0)
        for name in ("g_proj", "b_proj"):
            load(getattr(self, name).weight, f"{name}.weight", 0)
        load(self.f_a_proj.weight, "f_a_proj.weight")
        load(self.o_proj.weight, "o_proj.weight", 1)

        conv_parts: list[torch.Tensor] = []
        for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
            key = f"{name}.weight"
            value = weights.get_tensor(key)
            value = weights.shard_value(value, key, 0, self.parallel.tp_rank, self.parallel.tp_size)
            if value.ndim == 3:
                value = value.squeeze(1)
            if value.shape != (self.local_projection_size, self.conv_size):
                raise ValueError(f"Kimi KDA {key} has an incompatible convolution shape")
            conv_parts.append(value)
            loaded.add(key)
        a_log = weights.get_tensor("A_log")
        if a_log.ndim == 4 and a_log.shape[:2] == (1, 1) and a_log.shape[-1] == 1:
            a_log = a_log.flatten()
        if a_log.ndim != 1 or a_log.numel() < self.num_heads:
            raise ValueError("Kimi KDA A_log must contain at least num_heads entries")
        # Official checkpoints pad this array (e.g. 96 heads in 128 entries).
        a_log = weights.shard_value(a_log[: self.num_heads], "A_log", 0, self.parallel.tp_rank, self.parallel.tp_size)
        weights.copy(self.forget_gate.A_log, a_log, "A_log")
        loaded.add("A_log")
        load(self.forget_gate.dt_bias, "dt_bias", 0)
        load(self.o_norm_weight, "o_norm.weight")
        self.o_proj.process_weights_after_loading()
        self.conv_weight_t = torch.cat(conv_parts).t().contiguous().to(self.o_norm_weight)
        return loaded

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.conv_weight_t is None:
            raise RuntimeError("Kimi KDA requires layout preparation before forward")
        if hidden_states.ndim != 2 or hidden_states.shape[1] != self.hidden_size:
            raise ValueError("Kimi KDA input must have shape [tokens, hidden_size]")
        context = get_forward_context()
        if context.cp_context is not None:
            raise NotImplementedError("Kimi KDA requires CP=1")
        cache = context.layer_caches[self.layer_id]
        if cache.conv is None or cache.ssm is None:
            raise RuntimeError(f"Kimi KDA layer {self.layer_id} requires framework conv/ssm caches")
        if not cache.conv.shape[0] or not cache.ssm.shape[0] or cache.ssm.shape[0] % cache.conv.shape[0]:
            raise ValueError("KDA state slots do not align with convolution history")
        conv = cache.conv[:, : self.conv_size - 1]
        stride = cache.ssm.shape[0] // cache.conv.shape[0]
        state = cache.ssm[::stride]
        if conv.shape[1:] != (self.conv_size - 1, 3 * self.local_projection_size):
            raise ValueError("Kimi KDA convolution state has an incompatible layout")
        if state.shape[1:] != (self.local_num_heads, self.head_dim, self.head_dim) or state.dtype != torch.float32:
            raise ValueError("Kimi KDA requires FP32 local-head VK state")
        metadata = context.layer_shared_cache.get(KimiK3KDAMetadata)
        if metadata is None:
            metadata = KimiK3KDAMetadata.build(context.metadata, hidden_states.shape[0])
            context.layer_shared_cache[KimiK3KDAMetadata] = metadata
        if metadata.verify and stride * metadata.state_indices.numel() < hidden_states.shape[0]:
            raise ValueError("Kimi verification requires a recurrent checkpoint for each token")
        gate_shape = (hidden_states.shape[0], self.local_num_heads, self.head_dim)
        mixed_qkv = torch.cat(
            (self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)), dim=-1
        )
        raw_gate = self.forget_gate.f_b_proj(self.f_a_proj(hidden_states)).reshape(gate_shape)
        beta = self.b_proj(hidden_states).float().sigmoid()
        output_gate = self.g_proj(hidden_states).reshape(gate_shape)
        if metadata.verify:
            core = context.attention_backend.execute_linear(
                mixed_qkv.T.unsqueeze(0),
                beta.unsqueeze(0),
                self.layer_id,
                self.conv_weight_t,
                self.forget_gate,
                "silu",
                raw_gate.unsqueeze(0),
            )
        elif metadata.state_indices.numel():
            run = self._prefill if metadata.cu_seqlens_host is not None else self._recurrent
            core = run(mixed_qkv, raw_gate, beta, conv, state, metadata)
        else:
            core = mixed_qkv.new_zeros((1, *gate_shape))
        local_out = self._gated_rms_norm(core, output_gate.unsqueeze(0)).reshape(
            hidden_states.shape[0], self.local_projection_size
        )
        return self.o_proj(local_out)

    def _recurrent(
        self,
        mixed_qkv: torch.Tensor,
        raw_gate: torch.Tensor,
        beta: torch.Tensor,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        metadata: KimiK3KDAMetadata,
    ) -> torch.Tensor:
        packed_cu, packed_slots, padding, order, restore = metadata.recurrent_layout
        output = causal_conv1d_update_v2(
            mixed_qkv,
            self.conv_weight_t.transpose(0, 1),
            conv_state,
            state_indices=metadata.state_indices,
            query_start_loc=metadata.query_start_loc,
        )
        mixed_qkv = output.masked_fill_(padding[:, None], 0)
        q, k, v = (x.reshape_as(raw_gate) for x in mixed_qkv.chunk(3, dim=-1))

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.contiguous() if order is None else tensor.index_select(0, order)

        output, _ = recurrent_kda(
            pack(q),
            pack(k),
            pack(v),
            pack(raw_gate),
            pack(beta),
            initial_state=recurrent_state,
            cu_seqlens=packed_cu,
            ssm_state_indices=packed_slots,
            a_log=self.forget_gate.A_log,
            dt_bias=self.forget_gate.dt_bias,
            inplace_final_state=True,
            use_gate_in_kernel=True,
            safe_gate=True,
            lower_bound=self.forget_gate.safe_gate_lower_bound,
        )
        if restore is not None:
            output = output.index_select(0, restore)
        output = output.masked_fill(padding.view(-1, 1, 1), 0)
        return output.reshape(1, *v.shape)

    def _prefill(
        self,
        mixed_qkv: torch.Tensor,
        raw_gate: torch.Tensor,
        beta: torch.Tensor,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        metadata: KimiK3KDAMetadata,
    ) -> torch.Tensor:
        if metadata.restore is not None:
            writes, reads = metadata.restore
            conv_state.index_copy_(0, writes, conv_state.index_select(0, reads))
        mixed_qkv = causal_conv1d_prefill(
            mixed_qkv,
            self.conv_weight_t,
            conv_state=conv_state,
            state_indices=metadata.conv_state_indices_host,
            has_initial_state=metadata.conv_initial_state_mode_host,
            query_start_loc=metadata.cu_seqlens_host,
        )
        q, k, v = (x.reshape(1, *raw_gate.shape) for x in mixed_qkv.chunk(3, dim=-1))
        slots = metadata.state_indices
        if metadata.initial_slots is None:
            initial_state = recurrent_state.new_zeros((slots.numel(), *recurrent_state.shape[1:]))
        else:
            initial_state = recurrent_state.index_select(0, metadata.initial_slots)
            if metadata.reset_mask is not None:
                initial_state.masked_fill_(metadata.reset_mask, 0)

        output, final_state = chunk_kda_fwd(
            _l2norm(q.contiguous()),
            _l2norm(k.contiguous()),
            v.contiguous(),
            raw_gate.unsqueeze(0).contiguous(),
            beta.unsqueeze(0).contiguous(),
            initial_state=initial_state,
            cu_seqlens=metadata.cu_seqlens_host,
            use_gate_in_kernel=True,
            a_log=self.forget_gate.A_log,
            dt_bias=self.forget_gate.dt_bias,
            safe_gate=True,
            lower_bound=self.forget_gate.safe_gate_lower_bound,
        )
        recurrent_state.index_copy_(0, slots, final_state)
        return output

    def _gated_rms_norm(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        y = x32 * torch.rsqrt((x32 * x32).mean(-1, keepdim=True) + self.o_norm_eps) * self.o_norm_weight.float()
        return (y * torch.sigmoid(gate.float())).to(x.dtype)
