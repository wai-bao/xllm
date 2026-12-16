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

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from xllm.python.attention.backend import LayerCache, MlaUnabsorbedPrefill
from xllm.python.model_executor.forward_context import ForwardContext, forward_context
from xllm.python.model_executor.runners.acl_graph import StaticGraphAttentionMetadata as _StaticAttentionMetadata
from xllm.python.models import kimi_k3_kda as kda_module
from xllm.python.models.kimi_k3 import (
    KimiK3ForCausalLM,
    KimiK3ForConditionalGeneration,
    KimiK3MLAAttention,
)


def _checkpoint() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(41)
    shapes = {
        "q_proj.weight": (16, 12),
        "k_proj.weight": (16, 12),
        "v_proj.weight": (16, 12),
        "g_proj.weight": (16, 12),
        "b_proj.weight": (4, 12),
        "f_a_proj.weight": (4, 12),
        "f_b_proj.weight": (16, 4),
        "o_proj.weight": (12, 16),
        "q_conv1d.weight": (16, 1, 4),
        "k_conv1d.weight": (16, 4),
        "v_conv1d.weight": (16, 1, 4),
        "A_log": (8,),
        "dt_bias": (16,),
        "o_norm.weight": (4,),
    }
    return {name: torch.randn(shape, generator=generator) * 0.15 for name, shape in shapes.items()}


def _delta_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    outputs: list[torch.Tensor] = []
    for token_index in range(q.shape[0]):
        query = F.normalize(q[token_index].float(), dim=-1, eps=1e-6) * q.shape[-1] ** -0.5
        key = F.normalize(k[token_index].float(), dim=-1, eps=1e-6)
        decay = (-a_log.exp().unsqueeze(-1) * F.softplus(gate[token_index].float() + dt_bias.view_as(key))).exp()
        state = state * decay.unsqueeze(-2)
        prediction = (state * key.unsqueeze(-2)).sum(-1)
        residual = (v[token_index].float() - prediction) * beta[token_index].unsqueeze(-1)
        state = state + residual.unsqueeze(-1) * key.unsqueeze(-2)
        outputs.append((state * query.unsqueeze(-2)).sum(-1))
    output = torch.stack(outputs) if outputs else v.new_empty(v.shape)
    return output, state


@pytest.fixture
def cpu_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python import kernels
    from xllm.python.kernels_npu.linear import prepare_row_parallel_weight

    monkeypatch.setattr(kernels, "rms_norm", lambda x, w, eps: F.rms_norm(x, (x.shape[-1],), w, eps))
    monkeypatch.setattr(kernels, "prepare_row_parallel_weight", prepare_row_parallel_weight)

    def conv(
        x: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        *,
        state_indices: list[int] | torch.Tensor,
        query_start_loc: list[int] | torch.Tensor,
        has_initial_state: list[int] | None = None,
        pad_slot_id: int = -1,
    ) -> torch.Tensor:
        if isinstance(state_indices, torch.Tensor):
            weight = weight.t()
            state_indices = state_indices.tolist()
        output = torch.zeros_like(x)
        for index, slot in enumerate(state_indices):
            if slot == pad_slot_id:
                continue
            cache = conv_state[slot]
            if has_initial_state is not None and not has_initial_state[index]:
                cache = torch.zeros_like(cache)
            for token_index in range(query_start_loc[index], query_start_loc[index + 1]):
                window = torch.cat((cache, x[token_index : token_index + 1]))
                output[token_index] = F.silu((window * weight).sum(0))
                cache = window[1:]
            conv_state[slot].copy_(cache)
        return output

    def recurrent(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor,
        beta: torch.Tensor,
        *,
        initial_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output = torch.zeros_like(v)
        for sequence, slot in enumerate(ssm_state_indices.tolist()):
            start, end = cu_seqlens[sequence : sequence + 2].tolist()
            if start == end:
                continue
            assert slot >= 0
            result, state = _delta_reference(
                q[start:end],
                k[start:end],
                v[start:end],
                gate[start:end],
                beta[start:end],
                initial_state[slot],
                a_log,
                dt_bias,
            )
            output[start:end] = result
            initial_state[slot].copy_(state)
        return output, initial_state

    def chunk(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor,
        beta: torch.Tensor,
        *,
        initial_state: torch.Tensor,
        cu_seqlens: list[int],
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs: list[torch.Tensor] = []
        states: list[torch.Tensor] = []
        for sequence, (start, end) in enumerate(zip(cu_seqlens[:-1], cu_seqlens[1:])):
            result, state = _delta_reference(
                q[0, start:end],
                k[0, start:end],
                v[0, start:end],
                gate[0, start:end],
                beta[0, start:end],
                initial_state[sequence],
                a_log,
                dt_bias,
            )
            outputs.append(result)
            states.append(state)
        return torch.cat(outputs).unsqueeze(0), torch.stack(states)

    monkeypatch.setattr(kda_module, "causal_conv1d_prefill", conv)
    monkeypatch.setattr(kda_module, "recurrent_kda", recurrent)
    monkeypatch.setattr(kda_module, "chunk_kda_fwd", chunk)
    monkeypatch.setattr(kda_module, "causal_conv1d_update_v2", conv)


def _config() -> dict:
    return {
        "dtype": "float32",
        "text_config": {
            "hidden_size": 12,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 16,
            "vocab_size": 32,
            "q_lora_rank": 4,
            "kv_lora_rank": 4,
            "qk_nope_head_dim": 4,
            "qk_rope_head_dim": 4,
            "v_head_dim": 4,
            "first_k_dense_replace": 2,
            "num_experts": 4,
            "num_experts_per_token": 2,
            "moe_intermediate_size": 8,
            "routed_expert_hidden_size": 8,
            "linear_attn_config": {
                "num_heads": 4,
                "head_dim": 4,
                "short_conv_kernel_size": 4,
                "use_full_rank_gate": True,
                "kda_layers": [1],
                "full_attn_layers": [2],
            },
        },
        "vision_config": {
            "patch_size": 2,
            "vt_hidden_size": 4,
            "vt_intermediate_size": 8,
            "vt_num_attention_heads": 2,
            "vt_num_hidden_layers": 1,
            "qkv_hidden_size": 8,
            "init_pos_emb_height": 2,
            "init_pos_emb_width": 2,
            "init_pos_emb_time": 2,
        },
    }


class _StateDict(dict[str, torch.Tensor]):
    def has(self, name: str) -> bool:
        return name in self

    def get_tensor(self, name: str) -> torch.Tensor:
        return self[name]


def _weights(model: KimiK3ForCausalLM) -> _StateDict:
    generator = torch.Generator().manual_seed(421)
    values = _StateDict(
        (name, torch.randn(parameter.shape, generator=generator) * 0.1) for name, parameter in model.named_parameters()
    )
    for layer_id in range(model.cfg.n_layers):
        prefix = f"model.layers.{layer_id}."
        attn = prefix + "self_attn."
        if layer_id + 1 in model.cfg.linear_attn_config["kda_layers"]:
            for name in list(values):
                if name.startswith(attn):
                    del values[name]
            values.update({attn + name: value for name, value in _checkpoint().items()})
        else:
            fused = values.pop(attn + "qkv_a_proj.weight")
            values[attn + "q_a_proj.weight"] = fused[: model.cfg.q_lora_rank]
            values[attn + "kv_a_proj_with_mqa.weight"] = fused[model.cfg.q_lora_rank :]
        gate_up = values.pop(prefix + "mlp.gate_up_proj.weight")
        values[prefix + "mlp.gate_proj.weight"], values[prefix + "mlp.up_proj.weight"] = gate_up.chunk(2)
    return values


class _AbsorbedMLAOracle:
    def __init__(self) -> None:
        self.kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def execute_mla(
        self,
        q: torch.Tensor,
        q_pe: torch.Tensor,
        k: torch.Tensor,
        k_pe: torch.Tensor,
        layer: KimiK3MLAAttention,
        topk: torch.Tensor | None,
        unabsorbed_prefill: MlaUnabsorbedPrefill | None = None,
    ) -> torch.Tensor:
        old = self.kv.get(layer.layer_id)
        history = 0 if old is None else old[0].shape[0]
        if old is not None:
            k, k_pe = torch.cat((old[0], k)), torch.cat((old[1], k_pe))
        self.kv[layer.layer_id] = (k.clone(), k_pe.clone())
        value = k
        if unabsorbed_prefill is not None:
            k, value = unabsorbed_prefill.key_nope, unabsorbed_prefill.value
        scores = (torch.einsum("thd,shd->hts", q, k) + torch.einsum("thd,shd->hts", q_pe, k_pe)) * layer.scale
        allowed = torch.arange(k.shape[0])[None, :] <= history + torch.arange(q.shape[0])[:, None]
        scores.masked_fill_(~allowed, float("-inf"))
        return torch.einsum("hts,shd->thd", scores.softmax(-1), value)


def _context(
    backend: _AbsorbedMLAOracle,
    caches: list[LayerCache],
    token_count: int,
    prefill: bool,
    initial: bool = False,
    write_slot: int = 1,
) -> ForwardContext:
    metadata = SimpleNamespace(
        is_prefill=prefill,
        is_chunked_prefill=False,
        is_spec_verify=False,
        q_cu_seq_lens=torch.tensor([0, token_count], dtype=torch.int32),
        q_cu_seq_lens_host_values=[0, token_count],
        linear_state_read_indices=torch.tensor([1]),
        linear_state_indices=torch.tensor([write_slot]),
        has_initial_state=torch.tensor([initial]),
    )
    return ForwardContext(backend, torch.device("cpu"), metadata, caches)


def _caches(model: KimiK3ForCausalLM) -> list[LayerCache]:
    kda = model.model.layers[0].self_attn
    return [
        LayerCache(
            key=None,
            value=None,
            conv=torch.zeros(3, kda.conv_size + 1, 3 * kda.local_projection_size),
            ssm=torch.zeros(6, kda.local_num_heads, kda.head_dim, kda.head_dim),
        ),
        LayerCache(None, None),
    ]


@pytest.mark.usefixtures("cpu_kernels")
def test_hybrid_checkpoint_and_first_decode_match_full_prefill() -> None:
    model = KimiK3ForCausalLM(_config(), {}, torch.device("cpu"))
    values = _weights(model)
    shards = [
        _StateDict(
            {"language_model." + key: value for index, (key, value) in enumerate(values.items()) if index % 2 == part}
        )
        for part in range(2)
    ]
    loaded = model.load_weights(shards)
    assert "model.layers.0.self_attn.q_conv1d.weight" in loaded
    assert "model.layers.1.self_attn.kv_b_proj.weight" in loaded
    tokens = torch.tensor([1, 7, 9, 3])
    caches = _caches(model)
    backend = _AbsorbedMLAOracle()
    with torch.no_grad(), forward_context(_context(backend, caches, 3, True)):
        model(tokens[:3], torch.arange(3))
    with torch.no_grad(), forward_context(_context(backend, caches, 1, False, True)):
        decoded = model(tokens[3:], torch.tensor([3]))
    full_caches = _caches(model)
    with torch.no_grad(), forward_context(_context(_AbsorbedMLAOracle(), full_caches, 4, True)):
        full = model(tokens, torch.arange(4))
    torch.testing.assert_close(decoded, full[-1:], atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(caches[0].conv[1, :3], full_caches[0].conv[1, :3])
    torch.testing.assert_close(caches[0].ssm[2], full_caches[0].ssm[2], atol=2e-5, rtol=2e-4)
    assert torch.count_nonzero(caches[0].ssm[1]) == 0


@pytest.mark.usefixtures("cpu_kernels")
def test_prefix_continuation_restores_framework_read_slot() -> None:
    model = KimiK3ForCausalLM(_config(), {}, torch.device("cpu"))
    model.load_weights([_weights(model)])
    layer = model.model.layers[0].self_attn
    hidden = torch.randn(4, 12)
    caches = _caches(model)
    caches[0].ssm[2].fill_(float("nan"))
    with torch.no_grad(), forward_context(_context(_AbsorbedMLAOracle(), caches, 2, True)):
        layer(hidden[:2])
    saved = caches[0].ssm[2].clone()
    with torch.no_grad(), forward_context(_context(_AbsorbedMLAOracle(), caches, 2, True, True, write_slot=2)):
        continuation = layer(hidden[2:])
    full_caches = _caches(model)
    with torch.no_grad(), forward_context(_context(_AbsorbedMLAOracle(), full_caches, 4, True)):
        full = layer(hidden)
    torch.testing.assert_close(continuation, full[2:])
    torch.testing.assert_close(caches[0].ssm[2], saved)
    torch.testing.assert_close(caches[0].ssm[4], full_caches[0].ssm[2])


@pytest.mark.usefixtures("cpu_kernels")
def test_decode_preserves_padding_state() -> None:
    model = KimiK3ForCausalLM(_config(), {}, torch.device("cpu"))
    model.load_weights([_weights(model)])
    layer = model.model.layers[0].self_attn
    caches = _caches(model)
    metadata = _StaticAttentionMetadata(
        slot_mapping=torch.zeros(2, dtype=torch.int64),
        q_cu_seq_lens=torch.arange(3, dtype=torch.int32),
        q_cu_seq_lens_host_values=(0, 1, 2),
        linear_state_indices=torch.tensor([1, 0]),
        has_initial_state=torch.tensor([True, False]),
    )
    with torch.no_grad(), forward_context(ForwardContext(_AbsorbedMLAOracle(), torch.device("cpu"), metadata, caches)):
        layer(torch.randn(2, 12))
    assert torch.count_nonzero(caches[0].conv[0]) == 0
    assert torch.count_nonzero(caches[0].ssm[0]) == 0


def test_item_masks_preserve_video_before_image_order() -> None:
    vlm = KimiK3ForConditionalGeneration(_config(), {}, torch.device("cpu"))
    tokens = torch.tensor([3, 3, 3])
    text = vlm.language_model.get_input_embeddings(tokens)
    image = torch.full_like(text[:1], 14.0)
    video = torch.full_like(text[:1], 27.0)
    merged = vlm.get_input_embeddings(
        tokens,
        image,
        video,
        image_mask=torch.tensor([False, True, False]),
        video_mask=torch.tensor([True, False, False]),
    ).input_embedding
    torch.testing.assert_close(merged[0], video[0])
    torch.testing.assert_close(merged[1], image[0])
    torch.testing.assert_close(merged[2], text[2])
