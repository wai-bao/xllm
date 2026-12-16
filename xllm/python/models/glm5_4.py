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

"""GLM-5.4 BF16 inference on Ascend A3."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar, cast

import torch
import torch.nn.functional as F
import torch_npu
from torch import nn

from scripts.logger import logger
from xllm.python import distributed, kernels
from xllm.python.attention.backend import AttentionMetadata, LayerCache, host_request_spans
from xllm.python.attention.kv_shard_layout import KVShardLayout
from xllm.python.kernels_npu.mla import mla_decode_bank
from xllm.python.kernels_npu.sparse_attention import PagedSparseDecode, merge_mla_banks
from xllm.python.layers.attention import Attention
from xllm.python.layers.embedding import HiddenParallelEmbedding
from xllm.python.layers.linear import ColumnParallelLinear
from xllm.python.layers.moe_parallel import shared_expert_stream
from xllm.python.model_executor.cp_utils import CpContext, cp_merge_rows, cp_shard_positions, cp_shard_rows
from xllm.python.model_executor.forward_context import (
    ForwardContext,
    get_forward_context,
    in_acl_graph,
    record_layer_event,
    wait_for_kv_layer,
)
from xllm.python.model_loader.scoped_weight_loader import ScopedWeightLoader, StateDictLike
from xllm.python.models.base import MultimodalEmbeddings, PyModelBase
from xllm.python.models.deepseek_v32 import create_hadamard_matrix
from xllm.python.platform import current_platform


class Glm54WeightLoader(ScopedWeightLoader):
    def __init__(self, shards: Sequence[StateDictLike], parallel_config: dict[str, Any]) -> None:
        super().__init__(shards)
        self.size, self.rank = parallel_config["tp_size"], parallel_config["tp_rank"]

    @staticmethod
    def _build_state_dict_index(state_dicts: Sequence[StateDictLike]) -> dict[str, StateDictLike]:
        index = {}
        for shard in state_dicts:
            keys = getattr(shard, "keys", None)
            if keys is None:
                raise TypeError("GLM-5.4 requires enumerable checkpoint keys")
            for name in keys():
                if name in index:
                    raise ValueError(f"Duplicate GLM weight: {name}")
                index[name] = shard
        return index

    def load_sharded(self, weight: torch.Tensor, name: str, dim: int) -> None:
        self.load_tensor(weight, name, dim=dim, rank=self.rank, world_size=self.size)

    def mtp_projection(self) -> str:
        keys = [name for name in self._state_dict_by_key if name.endswith(".eh_proj.weight")]
        if len(keys) != 1:
            raise ValueError("GLM-5.4 requires exactly one MTP projection")
        return keys[0]

    def projection(self, name: str, dim: int | None = None) -> torch.Tensor:
        weight = self.get_tensor(name + ".weight")
        shard = weight if dim is None else self.shard_value(weight, name, dim, self.rank, self.size)
        if weight.dtype == torch.bfloat16:
            return shard.contiguous()
        if weight.dtype != torch.float8_e4m3fn or shard.shape[1] % 32:
            raise ValueError(f"Invalid MXFP8 projection {name}")
        scale = self.get_tensor(name + ".weight_scale_inv")
        if scale.dtype != torch.uint8 or scale.shape != (weight.shape[0], weight.shape[1] // 32):
            raise ValueError(f"Invalid MXFP8 scale for {name}")
        values = shard.cpu().float().unflatten(-1, (-1, 32))
        if dim is not None:
            scale = self.shard_value(scale, name, dim, self.rank, self.size)
        factors = torch.exp2(scale.cpu().float() - 127)
        return values.mul_(factors.unsqueeze(-1)).flatten(-2).bfloat16()


class Glm54Linear(nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.register_buffer("weight", None)

    def load(self, loader: Glm54WeightLoader, name: str, dim: int | None = None) -> None:
        self.weight = loader.projection(name, dim).to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)

    def forward_partials(self, x: torch.Tensor, part: int | None) -> torch.Tensor:
        inputs = x.chunk(2, dim=-1)
        weights = self.weight.chunk(2, dim=-1)
        if part is not None:
            return F.linear(inputs[part], weights[part])
        return torch.stack([F.linear(value, weight) for value, weight in zip(inputs, weights, strict=True)])


def _gather_paired_tp(value: torch.Tensor, dim: int, tp_size: int) -> torch.Tensor:
    pair = distributed.all_gather(value, dim=dim, world_size=2, group_name="cp")
    return distributed.tp_all_gather(pair, dim=dim, world_size=tp_size)


def _sum_from_local_rank(partials: torch.Tensor, rank: int) -> torch.Tensor:
    reduced = partials[rank]
    for peer, value in enumerate(partials.unbind(0)):
        if peer != rank:
            reduced = reduced + value
    return reduced


class Glm54MLP(nn.Module):
    def __init__(self, device: torch.device, projection_parts: int, *, shared: bool = False) -> None:
        super().__init__()
        self.gate_up = Glm54Linear(device)
        self.down = Glm54Linear(device)
        self.projection_parts = projection_parts
        self.shared = shared

    def load(self, loader: Glm54WeightLoader, name: str) -> None:
        self.gate_up.weight = torch.cat([loader.projection(name + key, dim=0) for key in ("gate_proj", "up_proj")]).to(
            self.gate_up.device
        )
        self.down.load(loader, name + "down_proj", dim=1)

    def forward(self, x: torch.Tensor, part: int | None = None) -> torch.Tensor:
        activated = torch_npu.npu_swiglu(self.gate_up(x), dim=-1)
        if self.projection_parts == 1:
            return self.down(activated)
        partials = self.down.forward_partials(activated, part)
        if part is not None:
            return partials
        return partials.float().sum(dim=0) if self.shared else partials.flatten(0, 1)


def _grouped_mm(x: torch.Tensor, weight: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_grouped_matmul(
        x=[x],
        weight=[weight],
        split_item=2,
        group_type=0,
        group_list=groups,
        group_list_type=0,
        output_dtype=torch.bfloat16,
    )[0]


class Glm54MoE(nn.Module):
    def __init__(self, model_config: dict[str, Any], parallel_config: dict[str, Any], device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.experts = model_config["n_routed_experts"]
        self.ep_size = parallel_config["ep_size"]
        self.cross_dp_ep = parallel_config["cross_dp_ep"]
        self.local = self.experts // (self.ep_size if self.ep_size > 1 else parallel_config["tp_size"])
        self.start = (parallel_config["ep_rank"] if self.ep_size > 1 else parallel_config["tp_rank"]) * self.local
        self.topk = model_config["num_experts_per_tok"]
        self.routed_scale = model_config["routed_scaling_factor"]
        self.shared = Glm54MLP(device, parallel_config["tp_projection_parts"], shared=True)
        if self.ep_size > 1:
            owner = parallel_config["tp_rank"] if self.cross_dp_ep else parallel_config["ep_rank"]
            owners = parallel_config["tp_size"]
            self.owns_tokens = owner < owners
            self.owned_tokens = slice(owner, None, owners) if self.owns_tokens else slice(0, 0, owners)
            self.ep_args = {
                "group_ep": parallel_config["group_ep"],
                "ep_world_size": self.ep_size,
                "ep_rank_id": parallel_config["ep_rank"],
                "moe_expert_num": self.experts,
            }
            self._shared_stream = shared_expert_stream(device)
            hidden = model_config["hidden_size"]
            window = int(os.environ.get("HCCL_BUFFSIZE", "200")) * 1024**2
            bytes_per_token = ((2 * hidden + 512) * self.experts + 2 * hidden * self.topk) * 2
            self.tokens_per_rank = min(256, max(1, 9 * window // (10 * bytes_per_token)))
        for name in ("gate", "correction", "w13", "w2"):
            self.register_buffer(name, None)

    def load(self, loader: Glm54WeightLoader, name: str) -> None:
        self.gate = loader.get_tensor(name + "gate.weight").to(self.device, torch.float32)
        self.correction = loader.get_tensor(name + "gate.e_score_correction_bias").to(self.device, torch.float32)
        self.shared.load(loader, name + "shared_experts.")
        for i in range(self.local):
            prefix = f"{name}experts.{self.start + i}."
            gate = loader.projection(prefix + "gate_proj")
            intermediate_size, hidden = gate.shape
            if i == 0:
                self.w13 = torch.empty(
                    (self.local, hidden, 2 * intermediate_size), dtype=torch.bfloat16, device=self.device
                )
                self.w2 = torch.empty((self.local, intermediate_size, hidden), dtype=torch.bfloat16, device=self.device)
            up = loader.projection(prefix + "up_proj")
            self.w13[i].copy_(torch.cat((gate, up)).T.contiguous())
            self.w2[i].copy_(loader.projection(prefix + "down_proj").T.contiguous())

    def _experts_forward(self, expanded: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
        gate_up = _grouped_mm(expanded, self.w13, groups)
        return _grouped_mm(torch_npu.npu_swiglu(gate_up, dim=-1), self.w2, groups)

    def _dispatch_experts(
        self,
        x: torch.Tensor,
        routing: tuple[torch.Tensor, torch.Tensor] | None,
        active_tokens: int | None,
        graph_slots: torch.Tensor | None,
        owned_tokens: slice,
    ) -> torch.Tensor:
        owner_count = owned_tokens.step
        source = x[owned_tokens]
        token_count = source.shape[0]
        capacity = (x.shape[0] + owner_count - 1) // owner_count
        padding = capacity - token_count
        if padding:
            source = F.pad(source, (0, 0, 0, padding))
        source = source.contiguous()
        if routing is None:
            indices, expert_scales = self._route(source)
            expert_ids = indices.to(torch.int32)
        else:
            indices, weights = routing
            expert_ids = indices[owned_tokens].to(torch.int32)
            expert_scales = weights[owned_tokens]
            if padding:
                expert_ids = F.pad(expert_ids, (0, 0, 0, padding))
                expert_scales = F.pad(expert_scales, (0, 0, 0, padding))
        if graph_slots is not None:
            owned = graph_slots[owned_tokens] > 0
            if padding:
                owned = F.pad(owned, (0, padding))
        else:
            live_count = token_count
            if active_tokens is not None:
                live_count = len(range(min(active_tokens, x.shape[0]))[owned_tokens])
            owned = torch.arange(capacity, device=x.device) < live_count
        expert_ids = expert_ids.contiguous()
        expert_scales = expert_scales.contiguous()
        expanded, _, assist, counts, ep_counts, tp_counts, _ = torch_npu.npu_moe_distribute_dispatch_v2(
            x=source,
            expert_ids=expert_ids,
            x_active_mask=owned,
            expert_token_nums_type=1,
            **self.ep_args,
        )
        groups = counts.to(torch.int64).cumsum(dim=0)
        if in_acl_graph():
            # Assign unused rows to the final group, as zero inputs, so both
            # grouped matmuls cover the complete buffer on each replay.
            live = torch.arange(expanded.shape[0], device=x.device) < groups[-1]
            expanded = expanded.masked_fill(~live[:, None], 0)
            graph_groups = torch.cat((groups[:-1], torch.full_like(groups[-1:], expanded.shape[0])))
            returned = self._experts_forward(expanded, graph_groups).masked_fill(~live[:, None], 0)
        else:
            valid_tokens = int(groups[-1].item())
            returned = torch.zeros_like(expanded)
            if valid_tokens:
                returned[:valid_tokens].copy_(self._experts_forward(expanded[:valid_tokens], groups))
        combined = torch_npu.npu_moe_distribute_combine_v2(
            expand_x=returned,
            expert_ids=expert_ids,
            assist_info_for_combine=assist,
            ep_send_counts=ep_counts,
            tp_send_counts=tp_counts,
            expert_scales=expert_scales,
            x_active_mask=owned,
            **self.ep_args,
        )
        output = torch.zeros_like(x, dtype=torch.float32)
        output[owned_tokens].copy_(combined[:token_count])
        return output

    def forward_ep(self, x: torch.Tensor, owner_lane: int | None = None) -> torch.Tensor:
        token_count = x.shape[0]
        active_tokens = None
        padded_tokens = token_count
        metadata = get_forward_context().metadata if self.cross_dp_ep else None
        graph_slots = metadata.slot_mapping if metadata is not None and metadata.dsa_graph_mode else None
        if metadata is not None and graph_slots is None:
            counts = metadata.dp_execution_token_counts
            if not counts:
                raise ValueError("Cross-replica GLM-5.4 EP requires group-wide DP token counts")
            active_tokens = 0 if getattr(metadata, "is_dummy", False) else token_count
            padded_tokens = max(counts)
        routing = self._route(x) if token_count and not in_acl_graph() else None
        if padded_tokens > token_count:
            padding = (0, 0, 0, padded_tokens - token_count)
            x = F.pad(x, padding)
            if routing is not None:
                indices, weights = routing
                routing = F.pad(indices, padding), F.pad(weights, padding)
        owned_tokens = self.owned_tokens if owner_lane is None else slice(owner_lane, None, self.ep_size)
        dispatch_tokens = owned_tokens.step * self.tokens_per_rank
        if x.shape[0] <= dispatch_tokens:
            output = self._dispatch_experts(x, routing, active_tokens, graph_slots, owned_tokens)
            return output[:token_count] if padded_tokens > token_count else output

        outputs = []
        for start in range(0, x.shape[0], dispatch_tokens):
            chunk = slice(start, start + dispatch_tokens)
            routes = None if routing is None else (routing[0][chunk], routing[1][chunk])
            live = None if active_tokens is None else active_tokens - start
            slots = None if graph_slots is None else graph_slots[chunk]
            outputs.append(self._dispatch_experts(x[chunk], routes, live, slots, owned_tokens))
        return torch.cat(outputs)[:token_count]

    def _route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = F.linear(x.float(), self.gate).sigmoid()
        indices = (scores + self.correction).topk(self.topk, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20) * self.routed_scale
        return indices, weights

    def forward(self, x: torch.Tensor, owner_lane: int | None = None) -> torch.Tensor:
        if owner_lane is not None:
            part = owner_lane % self.shared.projection_parts
            return self.forward_ep(x, owner_lane) + self.shared(x, part).float()
        if self.ep_size > 1:
            if not self.owns_tokens:
                return self.forward_ep(x)
            if not in_acl_graph():
                return self.forward_ep(x) + self.shared(x).float()
            current = torch.npu.current_stream(x.device)
            self._shared_stream.wait_stream(current)
            x.record_stream(self._shared_stream)
            with torch.npu.stream(self._shared_stream):
                shared = self.shared(x)
            routed = self.forward_ep(x)
            current.wait_stream(self._shared_stream)
            shared.record_stream(current)
            return routed + shared.float()
        if x.shape[0] == 0:
            return x.float()
        indices, weights = self._route(x)
        shared = self.shared(x).float()
        if self.local == self.experts:
            experts, route_indices = indices.flatten().sort()
        else:
            local_ids = indices.flatten() - self.start
            route_indices = torch.where((local_ids >= 0) & (local_ids < self.local))[0]
            if route_indices.numel() == 0:
                return shared
            experts, order = local_ids.index_select(0, route_indices).sort()
            route_indices = route_indices.index_select(0, order)
        token_indices = route_indices // self.topk
        groups = torch.searchsorted(experts, torch.arange(1, self.local + 1, device=x.device))
        expanded = x.index_select(0, token_indices)
        result = self._experts_forward(expanded, groups)
        route_weights = weights.flatten().index_select(0, route_indices)
        routed = x.new_zeros((x.shape[0] * self.topk, x.shape[1]), dtype=torch.float32)
        routed.index_copy_(0, route_indices, result.float() * route_weights[:, None])
        return routed.view(x.shape[0], self.topk, x.shape[1]).sum(dim=1) + shared


@dataclass(frozen=True)
class RequestSpan:
    start: int
    slots: torch.Tensor
    causal_ends: torch.Tensor
    window_indices: torch.Tensor
    index_slots: torch.Tensor
    positions: torch.Tensor
    prefill: bool


def _block_table(metadata: AttentionMetadata) -> torch.Tensor:
    table = metadata.block_table
    if table is None:
        table = next((t for t in metadata.multi_block_tables if t is not None), None)
    if table is None:
        raise ValueError("GLM-5.4 requires a paged block table")
    return table


@dataclass(frozen=True)
class ShardedKvBatch:
    layout: KVShardLayout
    pages: torch.Tensor
    compact_table: torch.Tensor
    index_table: torch.Tensor
    write_indices: torch.Tensor | None
    write_slots: torch.Tensor
    index_slots: torch.Tensor
    local_writes: tuple[torch.Tensor, torch.Tensor] | None
    current_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)

    @classmethod
    def build_eager(
        cls, metadata: AttentionMetadata, layout: KVShardLayout, *, preserve_local_kv: bool
    ) -> ShardedKvBatch:
        table = _block_table(metadata)
        pages, compact = torch.unique(table.clamp_min(0).long(), sorted=True, return_inverse=True)
        slots = metadata.slot_mapping.flatten().long()
        write_slots = layout.localize_slots(slots)
        owned = (write_slots >= 0).nonzero().flatten()
        local_writes = None
        if preserve_local_kv:
            # MTP can direct a placeholder write to reserved block zero.
            local_indices = (slots >= layout.logical_block_size).nonzero().flatten()
            live_slots = slots.index_select(0, local_indices)
            compact_pages = torch.searchsorted(pages, live_slots // layout.logical_block_size)
            local_slots = compact_pages * layout.logical_block_size + live_slots % layout.logical_block_size
            local_writes = local_indices, local_slots
        return cls(
            layout,
            pages,
            compact,
            table,
            owned,
            write_slots.index_select(0, owned),
            slots,
            local_writes,
        )

    @classmethod
    def build_graph(
        cls, metadata: AttentionMetadata, layout: KVShardLayout, *, preserve_local_kv: bool
    ) -> ShardedKvBatch:
        table = _block_table(metadata)
        slots = metadata.slot_mapping.flatten().long()
        slot_indices = torch.arange(slots.numel(), device=slots.device)
        padding = slot_indices % layout.physical_block_size
        block_size = layout.logical_block_size
        live = slots >= block_size
        owned_slots = layout.localize_slots(slots)
        write_slots = torch.where(owned_slots >= layout.physical_block_size, owned_slots, padding)
        index_slots = torch.where(live, slots, padding)
        page_ids = torch.arange(table.numel(), dtype=table.dtype, device=table.device).view_as(table)
        starts = torch.arange(0, table.shape[1] * block_size, block_size, device=table.device)
        page_table = torch.where(starts < metadata.kv_seq_lens[:, None], table.clamp_min(0), 0)
        pages = page_table.flatten().long()
        local_writes = None
        if preserve_local_kv:
            # Every verify row may read a current token from any other row
            # belonging to the same sequence. Find that page in each compact
            # row and direct masked writes to distinct temporary slots.
            write_pages = slots // block_size
            matches = (page_table[:, :, None] == write_pages) & live
            offsets = torch.where(matches, page_ids[:, :, None].long() * block_size, -1).amax(dim=1)
            padding_base = table.numel() * block_size
            copy_indices = slot_indices.expand(table.shape[0], -1)
            local_slots = torch.where(
                offsets >= 0,
                offsets + slots % block_size,
                padding_base + torch.arange(copy_indices.numel(), device=slots.device).view_as(copy_indices),
            ).flatten()
            local_writes = copy_indices.reshape(-1), local_slots
        return cls(
            layout,
            pages,
            layout.expand_indexer_block_table(page_ids),
            layout.expand_indexer_block_table(page_table),
            None,
            write_slots,
            index_slots,
            local_writes,
        )

    def materialize(
        self, bank: LayerCache, current: tuple[torch.Tensor, torch.Tensor] | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = bank.key.index_select(0, self.pages)
        rotary = bank.value.index_select(0, self.pages)
        shard_count = self.layout.dcp_size
        values = torch.cat((key, rotary), dim=-1)
        values = distributed.all_gather(values, dim=0, world_size=shard_count, group_name="cp")
        values = values.unflatten(0, (shard_count, self.pages.numel())).transpose(0, 1).flatten(0, -2)
        if current is not None and self.local_writes is not None:
            local_indices, local_slots = self.local_writes
            # TP4 paired lanes keep their own BF16 residuals. Reuse the exact
            # KV they just computed for this forward, even for peer-owned slots.
            current_kv = torch.cat(current, dim=-1).index_select(0, local_indices)
            if self.write_indices is None:
                padding = (local_slots.numel() + self.layout.physical_block_size - 1) // self.layout.physical_block_size
                values = F.pad(values, (0, 0, 0, padding * self.layout.physical_block_size))
            values.index_copy_(0, local_slots, current_kv)
        latent, key_rope = values.split((key.shape[-1], rotary.shape[-1]), dim=-1)
        if self.write_indices is None:
            return latent.contiguous(), key_rope.contiguous()
        return latent, key_rope


def pcp_request_spans(requests: list[RequestSpan], context: CpContext) -> list[RequestSpan]:
    segments = []
    offset = 0
    parts = 2 * context.cp_size
    owners = (context.cp_rank, parts - 1 - context.cp_rank)
    for request in requests:
        length = request.causal_ends.shape[0]
        chunk = (length + parts - 1) // parts
        for i, owner in enumerate(owners):
            start = owner * chunk
            stop = min(start + chunk, length)
            if start < stop:
                # Right-aligned causal masking needs the prefix through this segment.
                prefix_end = request.slots.numel() - length + stop
                segments.append(
                    replace(
                        request,
                        start=offset + i * chunk,
                        slots=request.slots[:prefix_end],
                        positions=request.positions[:prefix_end],
                        index_slots=request.index_slots[:prefix_end],
                        causal_ends=request.causal_ends[start:stop],
                        window_indices=request.window_indices[start:stop],
                    )
                )
        offset += 2 * chunk
    return segments


@dataclass(frozen=True)
class Glm54AttentionMetadata:
    caches: list[LayerCache]
    requests: list[RequestSpan] | PagedSparseDecode
    slots: torch.Tensor
    sharded_kv: ShardedKvBatch | None
    pcp: CpContext | None
    mtp_topk: torch.Tensor | None
    cos: torch.Tensor
    sin: torch.Tensor

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        left, right = x[..., ::2], x[..., 1::2]
        cos, sin = self.cos, self.sin
        return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)


class Glm54Indexer(nn.Module):
    def __init__(self, model: dict[str, Any], device: torch.device) -> None:
        super().__init__()
        self.heads = model["index_n_heads"]
        self.dim = model["index_head_dim"]
        self.register_buffer("hadamard", create_hadamard_matrix(self.dim, torch.float32, device), persistent=False)
        self.topk = model["index_topk"]
        self.rope_dim = model["qk_rope_head_dim"]
        self.query = Glm54Linear(device)
        self.key = Glm54Linear(device)
        self.norm = nn.LayerNorm(self.dim, eps=1e-6, device=device, dtype=torch.float32)
        self.score = nn.Linear(model["hidden_size"], self.heads, bias=False, device=device, dtype=torch.float32)

    def load(self, loader: Glm54WeightLoader, name: str) -> None:
        self.query.load(loader, name + "wq_b")
        self.key.load(loader, name + "wk")
        loader.load_tensor(self.norm.weight, name + "k_norm.weight")
        loader.load_tensor(self.norm.bias, name + "k_norm.bias")
        loader.load_tensor(self.score.weight, name + "weights_proj.weight")

    def _rotate(self, x: torch.Tensor, batch: Glm54AttentionMetadata) -> torch.Tensor:
        rot, plain = x.split((self.rope_dim, self.dim - self.rope_dim), dim=-1)
        rotated = torch.cat((batch.rotate(rot), plain), dim=-1)
        return ((rotated.float() @ self.hadamard) * self.dim**-0.5).to(x.dtype)

    def forward(
        self,
        x: torch.Tensor,
        q_c: torch.Tensor,
        cache: torch.Tensor,
        batch: Glm54AttentionMetadata,
    ) -> list[torch.Tensor]:
        requests, pcp = batch.requests, batch.pcp
        key = self.key(x)
        key = self._rotate(self.norm(key.float()).to(x.dtype).unsqueeze(1), batch).squeeze(1)
        storage = cache.view(-1, self.dim)
        if pcp is not None:
            key = cp_merge_rows(key, pcp)
        storage.index_copy_(0, batch.slots, key)
        reused = batch.mtp_topk
        if isinstance(requests, PagedSparseDecode):
            capacity = requests.index_table.shape[1] * cache.shape[1]
            if requests.candidates is None:
                requests.candidates = torch.arange(min(self.topk, capacity), device=x.device).expand(x.shape[0], -1)
            if capacity <= self.topk:
                return [requests.candidates]
            lengths = requests.lengths
            if reused is None:
                q = self._rotate(self.query(q_c).reshape(-1, self.heads, self.dim), batch)
                indices = requests.select(q, cache, self.score(x.float()), self.topk)
            else:
                indices = reused[:, : self.topk]
            return [torch.where(lengths[:, None] > self.topk, indices, requests.candidates)]
        if reused is None and any(request.slots.numel() > self.topk for request in requests):
            q = self._rotate(self.query(q_c).reshape(-1, self.heads, self.dim), batch).float()
            weights = self.score(x.float()) * q.shape[1] ** -0.5

        result = []
        for request in requests:
            positions = request.positions
            if request.slots.numel() <= self.topk:
                result.append(positions.expand(request.causal_ends.shape[0], -1))
                continue
            end = request.start + request.causal_ends.shape[0]
            if reused is not None:
                result.append(reused[request.start : end])
                continue
            keys = storage.index_select(0, request.index_slots).float().T
            topk_chunks = []
            for start in range(request.start, end, 8):
                stop = min(start + 8, end)
                local = slice(start - request.start, stop - request.start)
                scores = ((q[start:stop] @ keys) * self.dim**-0.5).relu()
                scores = (scores * weights[start:stop, :, None]).sum(dim=1)
                causal_ends = request.causal_ends[local]
                scores.masked_fill_(positions[None, :] >= causal_ends[:, None], -torch.inf)
                topk_chunks.append(scores.topk(self.topk, dim=-1).indices)
            result.append(topk_chunks[0] if len(topk_chunks) == 1 else torch.cat(topk_chunks))
        return result


def _gather_bank(
    storage: tuple[torch.Tensor, torch.Tensor],
    slots: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    slots = slots[indices.clamp_min(0)]
    key, rope = storage
    physical_slots = slots.flatten()
    latent = key.index_select(0, physical_slots)
    rotary = rope.index_select(0, physical_slots).to(latent.dtype)
    return torch.cat((latent, rotary), dim=-1).reshape(*slots.shape, key.shape[-1] + rope.shape[-1])


class Glm54MlaAttention(Attention):
    def __init__(
        self, model_config: dict[str, Any], parallel_config: dict[str, Any], layer_id: int, device: torch.device
    ) -> None:
        self.projection_parts = parallel_config["tp_projection_parts"]
        self.projection_part = parallel_config["cp_rank"]
        self.nope = model_config["qk_nope_head_dim"]
        self.rope = model_config["qk_rope_head_dim"]
        self.latent = model_config["kv_lora_rank"]
        self.q_rank = model_config["q_lora_rank"]
        self.v_dim = model_config["v_head_dim"]
        super().__init__(
            model_config["num_attention_heads"] // parallel_config["tp_size"], 1, self.nope + self.rope, 0, layer_id
        )
        self.device = device
        self.qkv_a = Glm54Linear(device)
        self.q_b = Glm54Linear(device)
        self.out = Glm54Linear(device)
        self.q_norm = nn.RMSNorm(self.q_rank, eps=model_config["rms_norm_eps"], device=device, dtype=torch.bfloat16)
        self.kv_norm = nn.RMSNorm(self.latent, eps=model_config["rms_norm_eps"], device=device, dtype=torch.bfloat16)
        start = model_config["loop_prelude_layers"]
        self.reuse_kv = start <= layer_id < start + model_config["loop_layers"] and model_config["loop_cycles"] > 1
        self.indexer = Glm54Indexer(model_config, device) if model_config["indexer_types"][layer_id] == "full" else None
        self.register_buffer("w_uk", None)
        self.register_buffer("w_uv", None)

    def _attend(
        self,
        q: torch.Tensor,
        prefix: tuple[torch.Tensor, torch.Tensor],
        window_bank: tuple[torch.Tensor, torch.Tensor] | None,
        requests: list[RequestSpan] | PagedSparseDecode,
        topk: list[torch.Tensor],
    ) -> torch.Tensor:
        if isinstance(requests, PagedSparseDecode):
            return requests.attend(self, q, prefix, window_bank, topk[0])
        output: list[torch.Tensor] = []
        for request, topk_indices in zip(requests, topk, strict=True):
            query_len = request.causal_ends.shape[0]
            for start in range(0, query_len, 8):
                stop = min(start + 8, query_len)
                indices = topk_indices[start:stop]
                query = q[request.start + start : request.start + stop]
                valid = (indices >= 0) & (indices < request.causal_ends[start:stop, None])
                if not request.prefill and query_len == 1:
                    live_indices = indices[valid]
                    if live_indices.numel():
                        result = mla_decode_bank(query, prefix, request.slots[live_indices], self.scale)
                    else:
                        result = (
                            torch.zeros_like(query[..., : self.latent]),
                            query.new_full((*query.shape[:2], 1), -torch.inf, dtype=torch.float32),
                        )
                    if window_bank is not None:
                        slots = request.slots[request.window_indices.flatten()]
                        output.append(merge_mla_banks(result, mla_decode_bank(query, window_bank, slots, self.scale)))
                    else:
                        output.append(result[0])
                    continue
                keys = _gather_bank(prefix, request.slots, indices)
                if window_bank is not None:
                    window = request.window_indices[start:stop]
                    window_keys = _gather_bank(window_bank, request.slots, window)
                    keys = torch.cat((keys, window_keys), dim=1)
                    valid = torch.cat((valid, window >= 0), dim=1)
                keys = keys.float()
                scores = torch.bmm(query.float(), keys.transpose(1, 2)).mul_(self.scale)
                mask = ~valid[:, None, :]
                prob = scores.masked_fill_(mask, -torch.inf).softmax(dim=-1).masked_fill_(mask, 0)
                output.append(torch.bmm(prob, keys[..., : self.latent]).to(q.dtype))
        return output[0] if len(output) == 1 else torch.cat(output)

    def load(self, loader: Glm54WeightLoader, name: str) -> None:
        self.qkv_a.weight = torch.cat(
            (loader.projection(name + "q_a_proj"), loader.projection(name + "kv_a_proj_with_mqa"))
        ).to(self.device)
        self.q_b.load(loader, name + "q_b_proj", dim=0)
        self.out.load(loader, name + "o_proj", dim=1)
        loader.load_tensor(self.q_norm.weight, name + "q_a_layernorm.weight")
        loader.load_tensor(self.kv_norm.weight, name + "kv_a_layernorm.weight")
        values = loader.projection(name + "kv_b_proj", dim=0).reshape(
            self.num_heads, self.nope + self.v_dim, self.latent
        )
        key, value = values.to(self.device).split((self.nope, self.v_dim), dim=1)
        self.w_uk = key.contiguous()
        self.w_uv = value.transpose(1, 2).contiguous()
        if self.indexer is not None:
            self.indexer.load(loader, name + "indexer.")

    def forward(
        self,
        x: torch.Tensor,
        batch: Glm54AttentionMetadata,
        slot: int,
        topk: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        pcp, sharded_kv = batch.pcp, batch.sharded_kv
        cache = batch.caches[slot]
        source = batch.caches[self.layer_id] if self.reuse_kv and slot != self.layer_id else None
        indexer = self.indexer if source is None else None
        query, k_c, k_rope = self.qkv_a(x).split((self.q_rank, self.latent, self.rope), dim=-1)
        q_c = self.q_norm(query)
        q = self.q_b(q_c).unflatten(-1, (self.num_heads, -1))
        q_nope, q_rope = q.split((self.nope, self.rope), dim=-1)
        q_rope = batch.rotate(q_rope)
        latent = self.kv_norm(k_c)
        rotary = batch.rotate(k_rope[:, None]).squeeze(1)
        if pcp is not None:
            latent, rotary = cp_merge_rows(torch.cat((latent, rotary), dim=-1), pcp).split(
                (self.latent, self.rope), dim=-1
            )
        current_kv = (latent, rotary)
        write_slots = batch.slots if sharded_kv is None else sharded_kv.write_slots
        if sharded_kv is not None and sharded_kv.write_indices is not None:
            latent = latent.index_select(0, sharded_kv.write_indices)
            rotary = rotary.index_select(0, sharded_kv.write_indices)
        latent_cache = cache.key.view(-1, self.latent)
        rotary_cache = cache.value.view(-1, self.rope)
        latent_cache.index_copy_(0, write_slots, latent)
        rotary_cache.index_copy_(0, write_slots, rotary)
        if indexer is not None:
            topk = indexer(x, q_c, cache.index, batch)

        stored = (latent_cache, rotary_cache) if sharded_kv is None else sharded_kv.materialize(cache, current_kv)
        q_latent = torch.bmm(q_nope.transpose(0, 1).contiguous(), self.w_uk).transpose(0, 1)
        q = torch.cat((q_latent, q_rope), dim=-1)
        prefix, window_bank = stored, None
        if source is not None:
            window_bank = stored
            prefix = (
                (source.key.view(-1, self.latent), source.value.view(-1, self.rope))
                if sharded_kv is None
                else sharded_kv.materialize(source, sharded_kv.current_kv.get(self.layer_id))
            )
        elif self.reuse_kv and sharded_kv is not None and sharded_kv.local_writes is not None:
            sharded_kv.current_kv[self.layer_id] = current_kv
        attended = self._attend(q, prefix, window_bank, batch.requests, topk)
        v = torch.bmm(attended.transpose(0, 1).contiguous(), self.w_uv).transpose(0, 1)
        v = v.reshape(-1, self.num_heads * self.v_dim)
        if self.projection_parts == 1:
            projected = self.out(v)
            if pcp is None:
                return projected, topk
            projected = projected.unsqueeze(0)
        elif pcp is None:
            return self.out.forward_partials(v, self.projection_part), topk
        else:
            projected = self.out.forward_partials(v, None)
        if pcp.query_index.numel() != pcp.total_local:
            projected = projected.new_zeros((projected.shape[0], pcp.total_local, projected.shape[-1])).index_copy_(
                1, pcp.query_index, projected
            )
        return projected, topk


class Glm54DecoderLayer(nn.Module):
    def __init__(
        self, model_config: dict[str, Any], parallel_config: dict[str, Any], layer_id: int, device: torch.device
    ) -> None:
        super().__init__()
        self.size = parallel_config["tp_size"]
        self.prefill_cp = parallel_config["prefill_cp"]
        self.projection_parts = parallel_config["tp_projection_parts"]
        self.attn = Glm54MlaAttention(model_config, parallel_config, layer_id, device)
        hidden = model_config["hidden_size"]
        self.input_norm = nn.RMSNorm(hidden, eps=model_config["rms_norm_eps"], device=device, dtype=torch.bfloat16)
        self.post_norm = nn.RMSNorm(hidden, eps=model_config["rms_norm_eps"], device=device, dtype=torch.bfloat16)
        self.mlp = (
            Glm54MoE(model_config, parallel_config, device)
            if model_config["mlp_layer_types"][layer_id] == "sparse"
            else Glm54MLP(device, self.projection_parts)
        )
        self.first_projection_rank = parallel_config["tp_rank"] * self.projection_parts
        self.projection_part = parallel_config["cp_rank"]

    def load(self, loader: Glm54WeightLoader, name: str) -> None:
        loader.load_tensor(self.input_norm.weight, name + "input_layernorm.weight")
        loader.load_tensor(self.post_norm.weight, name + "post_attention_layernorm.weight")
        self.attn.load(loader, name + "self_attn.")
        self.mlp.load(loader, name + "mlp.")

    def forward(
        self,
        x: torch.Tensor,
        batch: Glm54AttentionMetadata,
        slot: int,
        topk: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        attn, indices = self.attn(self.input_norm(x), batch, slot, topk)
        pcp = batch.pcp
        paired = pcp is None and self.projection_parts > 1
        if self.size > 1:
            if pcp is None:
                attn = attn.unsqueeze(0)
            if paired:
                partials = _gather_paired_tp(attn, 0, self.size)
            else:
                partials = distributed.tp_all_gather(attn, dim=0, world_size=self.size)
            normalized, x = kernels.fused_add_rms_norm(partials, x, self.post_norm.weight, self.post_norm.eps)
        else:
            x = x + attn
            normalized = self.post_norm(x)
        if paired:
            lane = self.first_projection_rank + self.projection_part
            ffn = self.mlp(normalized, self.projection_part if isinstance(self.mlp, Glm54MLP) else lane)
            partials = _gather_paired_tp(ffn, 0, self.size).reshape(-1, *x.shape)
            return x + _sum_from_local_rank(partials, lane).to(x.dtype), indices
        moe = self.mlp if isinstance(self.mlp, Glm54MoE) else None
        moe_cp = pcp if moe is not None else None
        if moe_cp is not None:
            normalized = cp_merge_rows(normalized, moe_cp)
        ffn = self.mlp(normalized)
        if self.projection_parts > 1 and moe is None:
            partials = distributed.tp_all_gather(ffn, dim=0, world_size=self.size).reshape(-1, *x.shape)
            ffn = _sum_from_local_rank(partials, self.first_projection_rank)
        elif self.prefill_cp and moe is not None:
            if moe.owns_tokens:
                distributed.tp_all_reduce(ffn)
            ffn = distributed.all_gather(ffn, 0, 2, "cp")[: ffn.shape[0]]
        elif self.size > 1:
            distributed.tp_all_reduce(ffn)
        if moe_cp is not None:
            ffn = cp_shard_rows(ffn, moe_cp)
        return x + ffn.to(x.dtype), indices


def _mrope_axes(sections: list[int]) -> list[int]:
    remaining = sections.copy()
    axes = []
    for pair in range(sum(sections)):
        axis = pair % 3
        while remaining[axis] == 0:
            axis = (axis + 1) % 3
        axes.append(axis)
        remaining[axis] -= 1
    return axes


class Glm54Base(nn.Module):
    layer_order: tuple[int, ...]
    index_slots: tuple[int, ...]
    inv_freq: torch.Tensor

    def __init__(self, model_config: dict[str, Any], parallel_config: dict[str, Any], device: torch.device) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(
            model_config["hidden_size"], eps=model_config["rms_norm_eps"], device=device, dtype=torch.bfloat16
        )
        rope = model_config["qk_rope_head_dim"]
        theta = model_config["rope_parameters"]["rope_theta"]
        self.register_buffer(
            "inv_freq", theta ** (-torch.arange(0, rope, 2, device=device, dtype=torch.float32) / rope)
        )
        self.cross_dp_ep = parallel_config["cross_dp_ep"]
        self.model_config = model_config
        self.parallel_config = parallel_config

    def validate_caches(self, caches: list[LayerCache]) -> None:
        if len(caches) != len(self.layer_order):
            raise ValueError("GLM-5.4 requires one KV bank per effective layer")
        if any(cache.key is None or cache.value is None for cache in caches):
            raise ValueError("GLM-5.4 requires separate MLA latent and rotary caches")
        if any(caches[slot].index is None for slot in self.index_slots):
            raise ValueError("GLM-5.4 full indexer requires an index cache")

    def prepare_attention(
        self,
        context: ForwardContext,
        rotary: torch.Tensor,
        pcp: CpContext | None = None,
        *,
        mtp_topk: torch.Tensor | None = None,
    ) -> Glm54AttentionMetadata:
        metadata = context.metadata
        caches = context.layer_caches
        model_config, parallel_config = self.model_config, self.parallel_config
        page_size = caches[0].key.shape[1]
        window_size = model_config["loop_swa_window"]
        graph = in_acl_graph()
        spans = None if graph else host_request_spans(metadata)
        if parallel_config["kv_split_size"] > 1:
            build = ShardedKvBatch.build_graph if graph else ShardedKvBatch.build_eager
            sharded_kv = build(
                metadata,
                KVShardLayout(page_size, parallel_config["kv_split_size"], parallel_config["cp_rank"]),
                preserve_local_kv=pcp is None and parallel_config["tp_projection_parts"] > 1,
            )
            slots = sharded_kv.index_slots
            table, index_table = sharded_kv.compact_table, sharded_kv.index_table
            if not graph:
                page_size = sharded_kv.layout.logical_block_size
        else:
            sharded_kv = None
            table = index_table = _block_table(metadata)
            slots = metadata.slot_mapping.flatten().long()
            if graph:
                padding = torch.arange(slots.numel(), device=slots.device) % page_size
                slots = torch.where(slots >= 0, slots, padding)
        if spans is None:
            requests: list[RequestSpan] | PagedSparseDecode = PagedSparseDecode(
                table, page_size, metadata.kv_seq_lens.clamp_min(1), index_table, window_size
            )
        else:
            prefill = metadata.is_prefill or metadata.is_chunked_prefill
            requests = []
            for request_index, ((start, end), length) in enumerate(spans):
                positions = torch.arange(length, device=table.device)
                page_ids = positions // page_size
                within_page = positions % page_size
                kv_slots = table[request_index].gather(0, page_ids).long() * page_size + within_page
                index_slots = kv_slots
                if sharded_kv is not None and length > model_config["index_topk"]:
                    index_slots = index_table[request_index].gather(0, page_ids).long() * page_size + within_page
                causal_ends = positions[length - (end - start) :].int() + 1
                window_tokens = min(window_size, length)
                window = causal_ends[:, None] - window_tokens + positions[:window_tokens]
                requests.append(RequestSpan(start, kv_slots, causal_ends, window, index_slots, positions, prefill))
            if pcp is not None:
                requests = pcp_request_spans(requests, pcp)
        angles = rotary.float() * self.inv_freq
        cos = angles.cos().to(self.norm.weight.dtype).unsqueeze(1)
        sin = angles.sin().to(self.norm.weight.dtype).unsqueeze(1)
        return Glm54AttentionMetadata(caches, requests, slots, sharded_kv, pcp, mtp_topk, cos, sin)

    def skip_dummy_compute(self, metadata: AttentionMetadata) -> bool:
        return getattr(metadata, "is_dummy", False) and (
            not getattr(metadata, "dsa_graph_mode", False)
            if self.cross_dp_ep
            else self.parallel_config["replica_local_dp"]
        )

    def can_execute_graph(self, batch_size: int, metadata: AttentionMetadata) -> bool:
        lengths = metadata.kv_seq_lens_host_values
        return (
            not metadata.is_mixed
            and (self.cross_dp_ep or not getattr(metadata, "is_dummy", False))
            and lengths is not None
            and len(lengths) == batch_size
            and all(length > 0 for length in lengths)
        )


class Glm54Model(Glm54Base):
    mrope_axes: torch.Tensor | None

    def __init__(self, model_config: dict[str, Any], parallel_config: dict[str, Any], device: torch.device) -> None:
        super().__init__(model_config, parallel_config, device)
        sections = model_config["rope_parameters"].get("mrope_section")
        axes = torch.tensor(_mrope_axes(sections), device=device) if sections is not None else None
        self.register_buffer("mrope_axes", axes, persistent=False)
        start, count, cycles = (
            model_config["loop_prelude_layers"],
            model_config["loop_layers"],
            model_config["loop_cycles"],
        )
        depth = model_config["num_hidden_layers"]
        self.prelude = range(start)
        self.loop = range(start, start + count)
        self.layer_order = tuple(self.prelude) + tuple(self.loop) * cycles + tuple(range(self.loop.stop, depth))
        self.postlude = range(start + count * cycles, len(self.layer_order))
        self.index_slots = tuple(
            slot
            for slot in (*self.prelude, *self.loop, *self.postlude)
            if model_config["indexer_types"][self.layer_order[slot]] == "full"
        )
        if not self.index_slots or self.index_slots[0] != 0:
            raise ValueError("GLM-5.4 requires a full indexer in the first layer")
        hidden = model_config["hidden_size"]
        size = parallel_config["tp_size"]
        self.embed_tokens = HiddenParallelEmbedding(
            model_config["vocab_size"], hidden // size, size, dtype=torch.bfloat16, device=device
        )
        self.layers = nn.ModuleList(Glm54DecoderLayer(model_config, parallel_config, i, device) for i in range(depth))
        self.gates = nn.ModuleList(nn.Linear(hidden, 1, device=device, dtype=torch.bfloat16) for _ in range(cycles))

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        context = get_forward_context()
        if self.skip_dummy_compute(context.metadata):
            if self.cross_dp_ep:
                hidden = self.norm.weight.new_empty((0, self.norm.weight.numel()))
                for physical in self.layer_order:
                    mlp = self.layers[physical].mlp
                    if isinstance(mlp, Glm54MoE):
                        mlp.forward_ep(hidden)
            return self.norm.weight.new_zeros((input_ids.numel(), self.norm.weight.numel()))
        self.validate_caches(context.layer_caches)
        if positions.ndim != 1 and (positions.ndim != 2 or positions.shape[0] != 3 or self.mrope_axes is None):
            raise ValueError("GLM-5.4 expects 1D text positions or [3, tokens] mRoPE positions")
        pcp = context.cp_context
        if pcp is not None and (getattr(context.metadata, "is_spec_verify", False) or positions.shape[-1] < 256):
            pcp = None
        if pcp is not None:
            positions = cp_shard_positions(positions, pcp) if positions.ndim == 1 else cp_shard_rows(positions.T, pcp).T
        rotary = positions[:, None] if positions.ndim == 1 else positions.index_select(0, self.mrope_axes).T
        batch = self.prepare_attention(context, rotary, pcp)
        x = self.embed_tokens(input_ids.flatten()) if inputs_embeds is None else inputs_embeds
        if pcp is not None:
            x = cp_shard_rows(x, pcp)

        def run(value: torch.Tensor, slot: int, indices: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
            physical = self.layer_order[slot]
            wait_for_kv_layer(slot)
            result = self.layers[physical](value, batch, slot, indices)
            record_layer_event(slot)
            return result

        topk: list[torch.Tensor] = []
        for slot in self.prelude:
            x, topk = run(x, slot, topk)
        cycle_zero_topk = []
        for cycle, gate in enumerate(self.gates):
            cycle_input = x
            beta = gate(F.rms_norm(cycle_input, (x.shape[-1],))).sigmoid()
            if cycle == 0:
                for slot in self.loop:
                    x, topk = run(x, slot, topk)
                    cycle_zero_topk.append(topk)
            else:
                start = self.loop.start + cycle * len(self.loop)
                for slot, indices in enumerate(cycle_zero_topk, start):
                    x, _ = run(x, slot, indices)
            x = cycle_input + beta * (x - cycle_input)
        for slot in self.postlude:
            x, topk = run(x, slot, topk)
        hidden = self.norm(x)
        return cp_merge_rows(hidden, pcp) if pcp is not None else hidden


def build_parallel_config(parallel: dict[str, Any], execution: dict[str, Any], device: torch.device) -> dict[str, Any]:
    size = int(parallel["tp_size"])
    rank = int(parallel["tp_rank"])
    if device.type != "npu" or (
        "910_93" not in torch.npu.get_device_name(device)
        and current_platform.get_ascend_soc_generation(resolve_ambiguous=True) != "a3"
    ):
        raise ValueError("GLM-5.4 requires Ascend A3")
    dp_size = int(parallel.get("dp_size", 1))
    cp_size = int(parallel.get("cp_size", 1))
    kv_split_size = int(parallel.get("kv_split_size", 1))
    if cp_size not in (1, 2) or parallel.get("layerwise_split_size", 1) != 1:
        raise ValueError("GLM-5.4 requires CP1 or CP2 and a single layerwise split")
    if kv_split_size not in (1, cp_size):
        raise ValueError("GLM-5.4 KV sharding requires the KV split to match PCP2")
    if dp_size > 1 and execution.get("enable_eplb"):
        raise ValueError("GLM-5.4 DP does not support EPLB")
    ep_size = int(parallel.get("ep_size", 1))
    ep_rank = int(parallel.get("ep_rank", 0))
    cp_rank = int(parallel.get("cp_rank", 0))
    if not 0 <= rank < size or not 0 <= cp_rank < cp_size:
        raise ValueError("GLM-5.4 requires valid TP and CP ranks")
    if cp_size == 2:
        if dp_size != 1 or size < 2 or ep_size != size * cp_size or ep_rank != rank + size * cp_rank:
            raise ValueError("GLM-5.4 PCP requires one EP group spanning both TP groups")
    elif ep_size not in (1, size, dp_size * size):
        raise ValueError("GLM-5.4 EP must cover one TP replica or all DP replicas")
    if execution.get("enable_graph") and size > 1 and ep_size == 1:
        raise ValueError("GLM-5.4 tensor-parallel ACL Graph requires expert parallel dispatch")
    cross_dp_ep = dp_size > 1 and ep_size == dp_size * size
    local_ep = dp_size > 1 and not cross_dp_ep
    return {
        "tp_rank": rank,
        "tp_size": size,
        "cp_rank": cp_rank,
        "prefill_cp": cp_size == 2,
        "kv_split_size": kv_split_size,
        "ep_size": ep_size,
        "ep_rank": rank if local_ep and ep_size > 1 else ep_rank,
        "cross_dp_ep": cross_dp_ep,
        "replica_local_dp": local_ep,
        "tp_projection_parts": 2 if cp_size == 2 and size == 4 else 1,
    }


def build_model_config(config: dict[str, Any], parallel: dict[str, Any]) -> dict[str, Any]:
    if "text_config" not in config:
        config = json.loads((Path(config["model_path"]) / "config.json").read_text())
    cfg: dict[str, Any] = config["text_config"]
    size = parallel["tp_size"]
    ep_size = parallel["ep_size"]
    experts = cfg["n_routed_experts"]
    if experts <= 0 or experts % max(size, ep_size):
        raise ValueError("GLM-5.4 requires a positive expert count divisible by the expert parallel size")
    quant = config.get("quantization_config")
    if quant and (
        quant.get("quant_method"),
        quant.get("fmt"),
        quant.get("scale_fmt"),
        quant.get("weight_block_size"),
    ) != (
        "mxfp8",
        "e4m3",
        "ue8m0",
        [1, 32],
    ):
        raise ValueError("GLM-5.4 requires BF16 or [1,32] E4M3/UE8M0 MXFP8 weights")
    hidden = cfg["hidden_size"]
    if size > 1 and (hidden % 64 or not 128 <= hidden <= 8192):
        raise ValueError("GLM-5.4 TP RMSNorm requires a multiple of 64 in [128, 8192]")
    if any(cfg[key] % size for key in ("hidden_size", "vocab_size", "num_attention_heads")) or any(
        cfg[key] % (64 * size) for key in ("intermediate_size", "moe_intermediate_size")
    ):
        raise ValueError("GLM-5.4 weights are incompatible with the requested tensor parallel size")
    if cfg["n_group"] != 1 or cfg["topk_group"] != 1 or not cfg["norm_topk_prob"]:
        raise ValueError("GLM-5.4 requires single-group normalized sigmoid routing")
    if (
        not cfg["rope_interleave"]
        or not cfg["indexer_rope_interleave"]
        or cfg["rope_parameters"]["rope_type"] != "default"
    ):
        raise ValueError("GLM-5.4 requires interleaved default RoPE")
    sections = cfg["rope_parameters"].get("mrope_section")
    if sections is not None and (
        len(sections) != 3 or min(sections) <= 0 or sum(sections) * 2 != cfg["qk_rope_head_dim"]
    ):
        raise ValueError("GLM-5.4 mRoPE requires three positive sections covering the rotary dimensions")
    return cfg


class PairedColumnParallelLinear(ColumnParallelLinear):
    projection_part: int

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight.chunk(2, dim=0)[self.projection_part]
        return _gather_paired_tp(F.linear(x, weight), -1, self.tp_size)


def _column_projection(
    parallel: dict[str, Any], device: torch.device, inputs: int, outputs: int
) -> ColumnParallelLinear:
    size = parallel["tp_size"]
    linear = PairedColumnParallelLinear if parallel["tp_projection_parts"] > 1 else ColumnParallelLinear
    proj = linear(inputs, outputs // size, size, gather_output=True, dtype=torch.bfloat16, device=device)
    if isinstance(proj, PairedColumnParallelLinear):
        proj.projection_part = parallel["cp_rank"]
    return proj


class Glm54ForCausalLM(PyModelBase):
    model_cls: ClassVar[type[Glm54Base]] = Glm54Model
    supports_execution_config = True

    def __init__(
        self,
        config: dict[str, Any],
        parallel_config: dict[str, Any],
        device: torch.device,
        *,
        execution_config: dict[str, Any],
    ) -> None:
        super().__init__()
        parallel_config = build_parallel_config(parallel_config, execution_config, device)
        model_config = build_model_config(config, parallel_config)
        ep_size = parallel_config["ep_size"]
        if ep_size > 1:
            name, group_rank, group_size = distributed.moe_ep_hccl_info(
                device, group_name="tp" if parallel_config["replica_local_dp"] else "moe_ep"
            )
            if (group_rank, group_size) != (parallel_config["ep_rank"], ep_size):
                raise ValueError("GLM-5.4 EP communicator does not match expert ownership")
            parallel_config["group_ep"] = name
        self.model = self.model_cls(model_config, parallel_config, device)
        if isinstance(self.model, Glm54Model):
            self.lm_head = _column_projection(
                parallel_config, device, model_config["hidden_size"], model_config["vocab_size"]
            )
        else:
            self.lm_head = None

    @torch.no_grad()
    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        model = cast("Glm54Model", self.model)
        layers = cast("Sequence[Glm54DecoderLayer]", model.layers)
        loader = Glm54WeightLoader(state_dicts, model.parallel_config)
        prefix = "model.language_model."
        loader.load_sharded(model.embed_tokens.weight, prefix + "embed_tokens.weight", dim=1)
        loader.load_sharded(cast("ColumnParallelLinear", self.lm_head).weight, "lm_head.weight", dim=0)
        loader.load_tensor(model.norm.weight, prefix + "norm.weight")
        for cycle, gate in enumerate(cast("Sequence[nn.Linear]", model.gates)):
            loader.load_tensor(gate.weight, f"loop_region_gate_1_{cycle}.weight")
            loader.load_tensor(gate.bias, f"loop_region_gate_1_{cycle}.bias")
        for layer_id, layer in enumerate(layers):
            layer.load(loader, f"{prefix}layers.{layer_id}.")
            if loader.rank == 0 and (layer_id + 1) % 8 == 0:
                logger.info(f"GLM-5.4 loaded {layer_id + 1}/{len(layers)} physical layers")


class Glm54VLModel(Glm54ForCausalLM):
    accepts_visual_masks = True

    def __init__(
        self,
        config: dict[str, Any],
        parallel_config: dict[str, Any],
        device: torch.device,
        *,
        execution_config: dict[str, Any],
    ) -> None:
        if execution_config.get("enable_graph") or execution_config.get("num_speculative_tokens"):
            raise ValueError("GLM-5.4 multimodal requires eager execution without speculation")
        from xllm.python.models.glm5_next_vl import Glm5NextVisionConfig, Glm5NextVisionModel

        root = (
            config
            if "vision_config" in config and "text_config" in config
            else json.loads((Path(config["model_path"]) / "config.json").read_text())
        )
        vision, text = root["vision_config"], root["text_config"]
        if not text["rope_parameters"].get("mrope_section"):
            raise ValueError("GLM-5.4 vision requires mRoPE sections")
        if vision["out_hidden_size"] != text["hidden_size"]:
            raise ValueError("Vision projection must match the language model hidden size")
        cfg = Glm5NextVisionConfig.from_dict({**vision, "mm_attention_bias": vision["attention_bias"]}, parallel_config)
        cfg.swiglu_limit = None
        super().__init__(
            root,
            parallel_config,
            device,
            execution_config=execution_config,
        )
        self.vision_model = Glm5NextVisionModel(cfg)
        frequencies = self.vision_model.rotary_pos_emb.inv_freq
        self.vision_model.to(device=device, dtype=torch.bfloat16)
        self.vision_model.rotary_pos_emb.inv_freq = frequencies.to(device=device)

    def encode(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        return self.vision_model(pixel_values, grid_thw)

    def get_input_embeddings(
        self,
        input_ids: torch.Tensor,
        image_embeds: torch.Tensor | None = None,
        video_embeds: torch.Tensor | None = None,
        *,
        image_mask: torch.Tensor | None = None,
        video_mask: torch.Tensor | None = None,
    ) -> MultimodalEmbeddings:
        model = cast("Glm54Model", self.model)
        input_ids = input_ids.flatten()
        visual: list[tuple[torch.Tensor, torch.Tensor]] = []
        for embeddings, mask in ((image_embeds, image_mask), (video_embeds, video_mask)):
            if mask is None:
                if embeddings is not None:
                    raise ValueError("Visual embeddings require scheduled masks")
                continue
            if mask.dtype != torch.bool or mask.numel() != input_ids.numel():
                raise ValueError("Expected one boolean visual mask entry per token")
            if embeddings is None:
                continue
            if embeddings.ndim != 2 or embeddings.shape[1] != model.model_config["hidden_size"]:
                raise ValueError("Invalid visual embedding width")
            visual.append((embeddings, mask))
        hidden = model.embed_tokens(input_ids)
        for embeddings, mask in visual:
            hidden.masked_scatter_(mask.reshape(-1, 1), embeddings.to(hidden))
        return MultimodalEmbeddings(hidden)

    @torch.no_grad()
    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        self.vision_model.load_weights(state_dicts)
        super().load_weights(state_dicts)


class Glm54MtpModel(Glm54Base):
    def __init__(self, model_config: dict[str, Any], parallel_config: dict[str, Any], device: torch.device) -> None:
        model_config = model_config | {
            "mlp_layer_types": ["sparse"],
            "indexer_types": ["full"],
            "loop_swa_window": 1,
        }
        super().__init__(model_config, parallel_config, device)
        self.layer_order = self.index_slots = (0,)
        self.embed_tokens: nn.Module | None = None
        hidden = model_config["hidden_size"]
        self.enorm = nn.RMSNorm(hidden, eps=model_config["rms_norm_eps"], device=device, dtype=torch.bfloat16)
        self.hnorm = nn.RMSNorm(hidden, eps=model_config["rms_norm_eps"], device=device, dtype=torch.bfloat16)
        self.eh_proj = _column_projection(parallel_config, device, 2 * hidden, hidden)
        self.layer = Glm54DecoderLayer(model_config, parallel_config, 0, device)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
        mtp_topk_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None, torch.Tensor]:
        context = get_forward_context()
        if self.skip_dummy_compute(context.metadata):
            if self.cross_dp_ep:
                empty = self.norm.weight.new_empty((0, self.norm.weight.numel()))
                self.layer.mlp.forward_ep(empty)
            hidden = self.norm.weight.new_zeros((input_ids.numel(), self.norm.weight.numel()))
            indices = torch.arange(self.model_config["index_topk"], device=input_ids.device)
            return hidden, None, indices.expand(input_ids.numel(), -1)
        if self.embed_tokens is None:
            raise RuntimeError("GLM-5.4 MTP requires the target token embedding")
        if input_embedding is None:
            raise RuntimeError("GLM-5.4 MTP requires the carried hidden states")
        self.validate_caches(context.layer_caches)
        positions = positions.reshape(-1, 1)
        batch = self.prepare_attention(context, positions, mtp_topk=mtp_topk_indices)
        token_hidden = self.embed_tokens(input_ids.flatten()).masked_fill(positions == 0, 0)
        x = self.eh_proj(torch.cat((self.enorm(token_hidden), self.hnorm(input_embedding)), dim=-1))
        wait_for_kv_layer(0)
        x, topk = self.layer(x, batch, 0, [])
        record_layer_event(0)
        hidden = self.norm(x)
        index_topk = self.model_config["index_topk"]
        for i, indices in enumerate(topk):
            if indices.shape[1] != index_topk:
                suffix = torch.arange(indices.shape[1], index_topk, device=indices.device)
                topk[i] = torch.cat((indices, suffix.expand(indices.shape[0], -1)), dim=1)
        return hidden, None, (topk[0].contiguous() if len(topk) == 1 else torch.cat(topk))


class Glm54MtpForCausalLM(Glm54ForCausalLM):
    model_cls: ClassVar[type[Glm54Base]] = Glm54MtpModel

    @torch.no_grad()
    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        model = cast("Glm54MtpModel", self.model)
        loader = Glm54WeightLoader(state_dicts, model.parallel_config)
        projection = loader.mtp_projection()
        projection_root = projection.removesuffix("eh_proj.weight")
        root = "model.layers.0." if projection_root == "model." else projection_root
        norm_name = root + "shared_head.norm.weight"
        if not loader.has(norm_name):
            norm_name = "model.shared_head.norm.weight"
        loader.load_tensor(model.norm.weight, norm_name)
        loader.load_tensor(model.enorm.weight, projection_root + "enorm.weight")
        loader.load_tensor(model.hnorm.weight, projection_root + "hnorm.weight")
        loader.load_sharded(model.eh_proj.weight, projection, dim=0)
        model.layer.load(loader, root)
        logger.info(f"GLM-5.4 loaded the MTP draft layer from {root}")
