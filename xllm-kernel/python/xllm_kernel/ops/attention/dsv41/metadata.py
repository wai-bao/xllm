# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Shared length and tiling inputs for the V4.1 QLI and sparse MLA kernels."""

from __future__ import annotations

import torch

from xllm_kernel.ops.attention import mla
from xllm_kernel.ops.attention.dsv41.indexer import plan_indexer


def compressed_lengths(lengths: torch.Tensor, ratio: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    if ratio == 1:
        return lengths, None
    return torch.div(lengths, ratio, rounding_mode="floor"), lengths.remainder(ratio)


def prepare_compressed_decode_tiling(
    offsets: torch.Tensor,
    lengths: torch.Tensor,
    *,
    ratio: int,
    num_heads: int,
    swa_cache: torch.Tensor,
    index_heads: int,
    index_cache: torch.Tensor,
    topk: int,
    window: int,
    swa_table: torch.Tensor,
    index_table: torch.Tensor,
    committed_capacity: int,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Build both tilings for a target with one verification query per row."""
    committed, residual = compressed_lengths(lengths, ratio)
    index_tiling = plan_indexer(offsets, committed, residual, index_heads, index_cache, index_table, topk, 1, ratio)
    mla_tiling = mla.sparse_swa_mla_metadata(
        offsets,
        lengths,
        swa_cache,
        num_heads,
        1,
        swa_table.size(1) * swa_cache.size(1),
        window,
        seqused_cmp_kv=committed,
        cmp_residual_kv=residual,
        max_seqlen_cmp_kv=committed_capacity,
        cmp_topk=topk,
        cmp_ratio=ratio,
    )
    return committed, residual, index_tiling, mla_tiling
