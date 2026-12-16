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

"""Capturable DeepSeek MLA preprocessing regions for Ascend NPU."""

from __future__ import annotations

import torch
import torch_npu
from xllm_kernel.ops.attention.mla import has_mla_preprocess_v2, is_nz_cache
from xllm_kernel.ops.attention.mla import mla_preprocess_v2 as deepseek_mla_preprocess_decode_v2
from xllm_kernel.ops.attention.mla.npu.weights import prepare_mla_preprocess_v2_q_b, prepare_mla_preprocess_v2_qkv
from xllm_kernel.ops.gemm import matmul_ein_sum
from xllm_kernel.ops.kv_cache import reshape_paged_cache

from xllm.python.model_executor.forward_context import get_forward_context_or_none

from .normalization import rms_norm, rms_norm_dynamic_quant
from .quantization import dynamic_quant, quant_matmul, quant_matmul_out, quantize_per_tensor

MLA_PREPROCESS_V2_MAX_TOKENS = 1024
_MLA_PREPROCESS_V2_KV_LORA_RANK = 512
_MLA_PREPROCESS_V2_QK_ROPE_HEAD_DIM = 64
_KV_RMSNORM_ROPE_CACHE = getattr(
    torch_npu,
    "npu_kv_rmsnorm_rope_cache",
    None,
)


def mla_decode_bank(
    query: torch.Tensor, bank: tuple[torch.Tensor, torch.Tensor], slots: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    query_latent, query_rope = query.split((bank[0].shape[-1], bank[1].shape[-1]), dim=-1)
    latent, rope = bank
    key_latent = latent.index_select(0, slots)[None, None]
    key_rope = rope.index_select(0, slots).to(latent.dtype)[None, None]
    output, lse = torch_npu.npu_fused_infer_attention_score_v2(
        query_latent.unsqueeze(2).contiguous(),
        key_latent,
        key_latent,
        query_rope=query_rope.unsqueeze(2).contiguous(),
        key_rope=key_rope,
        num_query_heads=query.shape[1],
        num_key_value_heads=1,
        input_layout="BNSD",
        softmax_scale=scale,
        return_softmax_lse=True,
    )
    return output.squeeze(2), lse.squeeze(2)


def supports_mla_preprocess_v2(
    kv_lora_rank: int,
    qk_rope_head_dim: int,
) -> bool:
    """Return whether MLAPO v2 supports this MLA layout."""
    return (
        kv_lora_rank == _MLA_PREPROCESS_V2_KV_LORA_RANK
        and qk_rope_head_dim == _MLA_PREPROCESS_V2_QK_ROPE_HEAD_DIM
        and has_mla_preprocess_v2()
    )


def supports_mla_kv_cache_slot_reuse(kv_cache: torch.Tensor) -> bool:
    """Whether this cache writer consumes the model's shared INT64 slots."""
    return _KV_RMSNORM_ROPE_CACHE is not None and not is_nz_cache(kv_cache)


def _apply_mla_rope_and_cache(
    q: torch.Tensor,
    w_uk: torch.Tensor,
    kv: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache: torch.Tensor,
    rope_cache: torch.Tensor,
    kv_norm_epsilon: float,
    slot_mapping_int64: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens = q.shape[0]
    num_heads, nope_dim, kv_lora_rank = w_uk.shape
    rope_dim = rope_cos.shape[-1]
    q_nope, q_rope = q.view(num_tokens, num_heads, nope_dim + rope_dim).split([nope_dim, rope_dim], dim=-1)
    q_latent = matmul_ein_sum(q_nope, w_uk)
    q_pe = torch_npu.npu_interleave_rope(q_rope.unsqueeze(2), rope_cos, rope_sin).squeeze(2)
    # xLLM's PA_NZ cache is an internal FRACTAL_NZ tensor. The torch-npu
    # operator currently accepts PA_NZ only as a physically packed ND tensor,
    # so keep the established cache writer for the internal-format variant.
    if supports_mla_kv_cache_slot_reuse(kv_cache):
        _KV_RMSNORM_ROPE_CACHE(
            kv.view(num_tokens, 1, 1, kv.shape[-1]),
            kv_norm_weight,
            rope_cos,
            rope_sin,
            slot_mapping.to(torch.int64) if slot_mapping_int64 is None else slot_mapping_int64,
            rope_cache,
            kv_cache,
            epsilon=kv_norm_epsilon,
            cache_mode="PA",
        )
        return q_latent, q_pe

    k_latent_raw, k_rope_raw = kv.split([kv_lora_rank, rope_dim], dim=-1)
    k_latent = rms_norm(k_latent_raw, kv_norm_weight, kv_norm_epsilon).view(num_tokens, 1, kv_lora_rank)
    k_pe = torch_npu.npu_interleave_rope(
        k_rope_raw.view(num_tokens, 1, 1, rope_dim),
        rope_cos,
        rope_sin,
    ).view(num_tokens, 1, rope_dim)
    reshape_paged_cache(
        slot_mapping,
        k_latent,
        k_pe,
        kv_cache,
        rope_cache,
    )
    return q_latent, q_pe


@torch.library.custom_op(
    "xllm_python::deepseek_mla_preprocess_decode",
    mutates_args={"kv_cache", "rope_cache"},
)
def deepseek_mla_preprocess_decode(
    hidden: torch.Tensor,
    qkv_input_scale: torch.Tensor,
    qkv_input_offset: torch.Tensor,
    qkv_weight: torch.Tensor,
    qkv_deq_scale: torch.Tensor,
    qkv_quant_bias: torch.Tensor,
    q_norm_weight: torch.Tensor,
    q_b_input_scale: torch.Tensor,
    q_b_input_offset: torch.Tensor,
    q_b_weight: torch.Tensor,
    q_b_deq_scale: torch.Tensor,
    q_b_quant_bias: torch.Tensor,
    w_uk: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache: torch.Tensor,
    rope_cache: torch.Tensor,
    q_norm_epsilon: float,
    kv_norm_epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the complete capturable DeepSeek decode MLA preprocessing path."""
    hidden_int8 = quantize_per_tensor(
        hidden,
        qkv_input_scale,
        qkv_input_offset,
        torch.qint8,
        -1,
    )
    qkv_a = quant_matmul(
        hidden_int8,
        qkv_weight,
        False,
        qkv_deq_scale,
        None,
        None,
        qkv_quant_bias,
        torch.bfloat16,
    )
    kv, q_a = qkv_a.split([kv_norm_weight.numel() + rope_cos.shape[-1], q_norm_weight.numel()], dim=-1)
    q_c = rms_norm(q_a, q_norm_weight, q_norm_epsilon)
    q_c_quant = quantize_per_tensor(
        q_c,
        q_b_input_scale,
        q_b_input_offset,
        torch.qint8,
        -1,
    )
    q = quant_matmul(
        q_c_quant,
        q_b_weight,
        False,
        q_b_deq_scale,
        None,
        None,
        q_b_quant_bias,
        torch.bfloat16,
    )
    q_latent, q_pe = _apply_mla_rope_and_cache(
        q, w_uk, kv, kv_norm_weight, rope_cos, rope_sin, slot_mapping, kv_cache, rope_cache, kv_norm_epsilon
    )
    return q_c, q_latent, q_pe


@torch.library.custom_op(
    "xllm_python::deepseek_mla_preprocess_decode_dynamic",
    mutates_args={"kv_cache", "rope_cache"},
)
def deepseek_mla_preprocess_decode_dynamic(
    hidden: torch.Tensor,
    qkv_weight: torch.Tensor,
    qkv_weight_scale: torch.Tensor,
    q_norm_weight: torch.Tensor,
    q_b_weight: torch.Tensor,
    q_b_weight_scale: torch.Tensor,
    w_uk: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache: torch.Tensor,
    rope_cache: torch.Tensor,
    q_norm_epsilon: float,
    kv_norm_epsilon: float,
    fuse_q_norm_quant: bool,
    hidden_scale: torch.Tensor | None = None,
    slot_mapping_int64: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Preprocess MLA and return Q-A and the activation scale used by Q-B.

    Fusion is enabled only when the indexer can consume the same INT8 Q-A as
    Q-B; otherwise it receives the normalized floating-point activation.
    """
    if slot_mapping_int64 is not None and (
        slot_mapping_int64.dtype != torch.int64
        or slot_mapping_int64.shape != slot_mapping.shape
        or slot_mapping_int64.device != slot_mapping.device
        or not slot_mapping_int64.is_contiguous()
    ):
        raise ValueError("prepared MLA slots must be contiguous INT64 matching the original slot mapping")
    forward_context = get_forward_context_or_none()

    def project(
        x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, token_scale: torch.Tensor
    ) -> torch.Tensor:
        if forward_context is None or forward_context.execution_state is None:
            return quant_matmul(x, weight, False, weight_scale, None, token_scale, None, torch.bfloat16)
        output = torch.empty((x.shape[0], weight.shape[1]), dtype=torch.bfloat16, device=x.device)
        return quant_matmul_out(x, weight, False, weight_scale, None, token_scale, None, torch.bfloat16, output)

    if hidden_scale is None:
        hidden_int8, hidden_scale = dynamic_quant(hidden)
    else:
        hidden_int8 = hidden
        hidden_scale = hidden_scale.reshape(-1)
    qkv_a = project(hidden_int8, qkv_weight, qkv_weight_scale, hidden_scale)
    kv, q_a = qkv_a.split([kv_norm_weight.numel() + rope_cos.shape[-1], q_norm_weight.numel()], dim=-1)
    if fuse_q_norm_quant:
        q_c_int8, q_c_scale = rms_norm_dynamic_quant(q_a, q_norm_weight, q_norm_epsilon)
        q_c = q_c_int8
    else:
        q_c = rms_norm(q_a, q_norm_weight, q_norm_epsilon)
        q_c_int8, q_c_scale = dynamic_quant(q_c)
    q = project(q_c_int8, q_b_weight, q_b_weight_scale, q_c_scale)
    q_latent, q_pe = _apply_mla_rope_and_cache(
        q,
        w_uk,
        kv,
        kv_norm_weight,
        rope_cos,
        rope_sin,
        slot_mapping,
        kv_cache,
        rope_cache,
        kv_norm_epsilon,
        slot_mapping_int64,
    )
    return q_c, q_c_scale, q_latent, q_pe


__all__ = [
    "MLA_PREPROCESS_V2_MAX_TOKENS",
    "deepseek_mla_preprocess_decode",
    "deepseek_mla_preprocess_decode_dynamic",
    "deepseek_mla_preprocess_decode_v2",
    "has_mla_preprocess_v2",
    "prepare_mla_preprocess_v2_q_b",
    "prepare_mla_preprocess_v2_qkv",
    "supports_mla_preprocess_v2",
]
