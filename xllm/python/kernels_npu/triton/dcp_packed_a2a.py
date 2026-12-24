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
"""DCP packed AllToAll: pack output+LSE into one HCCL payload, then fused LSE combine.

Source: vllm-ascend ``vllm_ascend/ops/triton/sfa_cp.py`` (PR 14457).
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from xllm.python.model_executor.forward_context import get_execution_buffer, in_acl_graph

from .utils import get_vectorcore_num


@triton.jit
def _pack_dcp_output_lse_kernel(
    output_ptr: tl.tensor,
    lse_ptr: tl.tensor,
    send_ptr: tl.tensor,
    empty_ptr: tl.tensor | None,
    output_stride_t: int,
    output_stride_h: int,
    output_stride_d: int,
    lse_stride_t: int,
    lse_stride_h: int,
    send_stride_scatter: int,
    send_stride_replicated: int,
    head_dim: int,
    num_heads: int,
    total_rows: int,
    LSE_PACK_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    program_idx = tl.program_id(0)
    num_programs = tl.num_programs(0)
    d_offsets = tl.arange(0, BLOCK_D)

    for linear_idx in range(program_idx, total_rows, num_programs):
        token_idx = (linear_idx // num_heads).to(tl.int64)
        head_idx = (linear_idx % num_heads).to(tl.int64)

        send_base = head_idx * send_stride_scatter + token_idx * send_stride_replicated
        output_offsets = token_idx * output_stride_t + head_idx * output_stride_h + d_offsets * output_stride_d
        d_mask = d_offsets < head_dim
        output = tl.load(output_ptr + output_offsets, mask=d_mask, other=0.0)
        tl.store(send_ptr + send_base + d_offsets, output, mask=d_mask)

        lse = tl.load(lse_ptr + token_idx * lse_stride_t + head_idx * lse_stride_h).to(tl.float32)
        if empty_ptr is not None:
            lse = tl.where(tl.load(empty_ptr + token_idx), -float("inf"), lse)
        if LSE_PACK_DIM == 1:
            tl.store(
                send_ptr + send_base + head_dim,
                lse.to(send_ptr.dtype.element_ty),
            )
        else:
            finite_lse = (lse == lse) & (lse != float("inf")) & (lse != -float("inf"))
            abs_lse = tl.abs(lse)
            nonzero_lse = abs_lse != 0.0
            safe_abs_lse = tl.where(finite_lse & nonzero_lse, abs_lse, 1.0)
            lse_exponent = tl.floor(tl.log2(safe_abs_lse))
            lse_exponent = tl.maximum(-126.0, tl.minimum(lse_exponent, 127.0))
            significand = tl.where(
                finite_lse & nonzero_lse,
                abs_lse * tl.exp2(23.0 - lse_exponent),
                0.0,
            )
            significand_hi = tl.floor(significand / 65536.0)
            significand_remainder = significand - significand_hi * 65536.0
            significand_mid = tl.floor(significand_remainder / 256.0)
            significand_lo = significand_remainder - significand_mid * 256.0
            exponent_code = lse_exponent + 128.0
            exponent_code = tl.where(lse < 0.0, -exponent_code, exponent_code)
            exponent_code = tl.where(finite_lse, exponent_code, 0.0)
            tl.store(
                send_ptr + send_base + head_dim,
                exponent_code.to(send_ptr.dtype.element_ty),
            )
            tl.store(
                send_ptr + send_base + (head_dim + 1),
                significand_hi.to(send_ptr.dtype.element_ty),
            )
            tl.store(
                send_ptr + send_base + (head_dim + 2),
                significand_mid.to(send_ptr.dtype.element_ty),
            )
            tl.store(
                send_ptr + send_base + (head_dim + 3),
                significand_lo.to(send_ptr.dtype.element_ty),
            )


@triton.jit
def _load_packed_lse(
    recv_ptr: tl.tensor, recv_base: tl.tensor, head_dim: int, LSE_PACK_DIM: tl.constexpr
) -> tuple[tl.tensor, tl.tensor]:
    if LSE_PACK_DIM == 1:
        lse = tl.load(recv_ptr + recv_base + head_dim).to(tl.float32)
        valid_lse = (lse == lse) & (lse != float("inf")) & (lse != -float("inf"))
    else:
        exponent_code = tl.load(recv_ptr + recv_base + head_dim).to(tl.float32)
        significand_hi = tl.load(recv_ptr + recv_base + (head_dim + 1)).to(tl.float32)
        significand_mid = tl.load(recv_ptr + recv_base + (head_dim + 2)).to(tl.float32)
        significand_lo = tl.load(recv_ptr + recv_base + (head_dim + 3)).to(tl.float32)
        packed_valid = exponent_code != 0.0
        sign = tl.where(exponent_code < 0.0, -1.0, 1.0)
        safe_exponent = tl.abs(exponent_code) - 128.0
        significand = significand_hi * 65536.0 + significand_mid * 256.0 + significand_lo
        lse = sign * significand * tl.exp2(safe_exponent - 23.0)
        valid_lse = packed_valid & (lse == lse) & (lse != float("inf")) & (lse != -float("inf"))
    return lse, valid_lse


@triton.jit
def _fused_dcp_lse_combine_kernel(
    recv_ptr: tl.tensor,
    output_ptr: tl.tensor,
    local_output_ptr: tl.tensor | None,
    local_lse_ptr: tl.tensor | None,
    recv_stride_rank: int,
    recv_stride_scatter: int,
    recv_stride_replicated: int,
    local_output_stride_t: int,
    local_output_stride_h: int,
    local_output_stride_d: int,
    local_lse_stride_t: int,
    local_lse_stride_h: int,
    head_dim: int,
    num_heads: int,
    total_rows: int,
    DCP_SIZE: tl.constexpr,
    LSE_PACK_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    d_offsets = tl.arange(0, BLOCK_D)

    for linear_idx in range(tl.program_id(0), total_rows, tl.num_programs(0)):
        token_idx = (linear_idx // num_heads).to(tl.int64)
        head_idx = (linear_idx % num_heads).to(tl.int64)

        lse_max = -float("inf")
        if local_output_ptr is not None:
            local_lse_value = tl.load(
                local_lse_ptr + token_idx * local_lse_stride_t + head_idx * local_lse_stride_h
            ).to(tl.float32)
            local_valid = (
                (local_lse_value == local_lse_value)
                & (local_lse_value != float("inf"))
                & (local_lse_value != -float("inf"))
            )
            lse_max = tl.where(local_valid, local_lse_value, -float("inf"))
        for rank_idx in tl.static_range(DCP_SIZE):
            recv_base = (
                rank_idx * recv_stride_rank + head_idx * recv_stride_scatter + token_idx * recv_stride_replicated
            )
            lse, valid_lse = _load_packed_lse(recv_ptr, recv_base, head_dim, LSE_PACK_DIM)
            lse_max = tl.maximum(lse_max, tl.where(valid_lse, lse, -float("inf")))

        safe_lse_max = tl.where(lse_max != -float("inf"), lse_max, 0.0)
        weight_sum = 0.0
        merged = tl.zeros([BLOCK_D], dtype=tl.float32)
        d_mask = d_offsets < head_dim
        for rank_idx in tl.static_range(DCP_SIZE):
            recv_base = (
                rank_idx * recv_stride_rank + head_idx * recv_stride_scatter + token_idx * recv_stride_replicated
            )
            lse, valid_lse = _load_packed_lse(recv_ptr, recv_base, head_dim, LSE_PACK_DIM)
            weight = tl.where(valid_lse, tl.exp(lse - safe_lse_max), 0.0)
            partial_output = tl.load(
                recv_ptr + recv_base + d_offsets,
                mask=d_mask,
                other=0.0,
            ).to(tl.float32)
            partial_output = tl.where(valid_lse, partial_output, 0.0)
            merged += partial_output * weight
            weight_sum += weight

        if local_output_ptr is not None:
            local_weight = tl.where(local_valid, tl.exp(local_lse_value - safe_lse_max), 0.0)
            local_offsets = (
                token_idx * local_output_stride_t + head_idx * local_output_stride_h + d_offsets * local_output_stride_d
            )
            local_output_value = tl.load(
                local_output_ptr + local_offsets,
                mask=d_mask,
                other=0.0,
            ).to(tl.float32)
            merged += tl.where(local_valid, local_output_value, 0.0) * local_weight
            weight_sum += local_weight

        denominator = tl.where(weight_sum > 0.0, weight_sum, 1.0)
        merged /= denominator
        tl.store(output_ptr + (token_idx * num_heads + head_idx) * head_dim + d_offsets, merged, mask=d_mask)


def _buffer(name: str, like: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    if not in_acl_graph():
        return like.new_empty(shape)
    return get_execution_buffer((name, *shape, like.dtype), lambda: like.new_empty(shape))


def _normalize_lse(context: torch.Tensor, lse: torch.Tensor) -> torch.Tensor:
    if lse.dtype != torch.float32 or lse.device != context.device:
        raise TypeError("DCP requires FP32 LSE on the attention device")
    tokens, heads, _ = context.shape
    if lse.shape == (tokens, heads):
        return lse
    if lse.shape in ((1, tokens, heads), (tokens, heads, 1), (1, tokens, heads, 1)):
        return lse.view(tokens, heads)
    raise RuntimeError("DCP LSE must match the output token and head dimensions")


def dcp_all_to_all(
    context: tuple[torch.Tensor, torch.Tensor] | None,
    group: dist.ProcessGroup,
    current: tuple[torch.Tensor, torch.Tensor] | None = None,
    empty_shards: torch.Tensor | None = None,
) -> torch.Tensor:
    size = group.size()
    if context is not None:
        output, lse = context
        lse = _normalize_lse(output, lse)
    elif current is not None:
        output, lse = current[0], None
    else:
        raise ValueError("DCP requires context or current attention")
    tokens, heads, head_dim = output.shape
    if context is not None and heads % size:
        raise ValueError(f"DCP requires {heads} heads divisible by {size}")
    local_heads = heads if context is None else heads // size
    if min(tokens, local_heads, head_dim) <= 0:
        raise ValueError("DCP requires nonempty dimensions")
    if output.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError(f"Unsupported DCP output dtype {output.dtype}")
    local_output = local_lse = None
    if current is not None:
        local_output, local_lse = current
        if context is not None and (
            local_output.shape != (tokens, local_heads, head_dim)
            or local_output.dtype != output.dtype
            or local_output.device != output.device
        ):
            raise ValueError("DCP current attention must match the local output shard")
        local_lse = _normalize_lse(local_output, local_lse)

    cores = get_vectorcore_num(output.device)
    block = triton.next_power_of_2(head_dim)
    packed = 1 if output.dtype == torch.float32 else 4
    shape = (size, local_heads, tokens, head_dim + packed)
    send = _buffer("DCP_PACKED_A2A_SEND", output, shape)
    if lse is None:
        send.fill_(-torch.inf if packed == 1 else 0)
    else:
        pack_count = tokens * heads
        grid = min(pack_count, cores) if cores > 0 else pack_count
        _pack_dcp_output_lse_kernel[(grid,)](
            output,
            lse,
            send,
            empty_shards,
            *output.stride(),
            *lse.stride(),
            *send.stride()[1:3],
            head_dim,
            heads,
            pack_count,
            LSE_PACK_DIM=packed,
            BLOCK_D=block,
        )
    recv = _buffer("DCP_PACKED_A2A_RECV", output, shape)
    dist.all_to_all_single(recv, send, group=group)
    result = _buffer("DCP_MERGE_OUT", output, (tokens, local_heads, head_dim))
    merge_count = tokens * local_heads
    grid = min(merge_count, cores) if cores > 0 else merge_count
    _fused_dcp_lse_combine_kernel[(grid,)](
        recv,
        result,
        local_output,
        local_lse,
        *recv.stride()[:3],
        *(local_output.stride() if local_output is not None else (0, 0, 0)),
        *(local_lse.stride() if local_lse is not None else (0, 0)),
        head_dim,
        local_heads,
        merge_count,
        DCP_SIZE=size,
        LSE_PACK_DIM=packed,
        BLOCK_D=block,
    )
    return result
