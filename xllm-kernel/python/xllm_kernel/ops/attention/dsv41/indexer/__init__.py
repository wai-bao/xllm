# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Paged INT8 QLI with candidate-block selection and reuse on Ascend A3."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from xllm_kernel.ops.attention.dsv41 import _INDEXER_METADATA, _INDEXER_V3, _SPARSE_INDEXER_METADATA

if TYPE_CHECKING:
    import torch


def plan_indexer(
    query_offsets: torch.Tensor,
    committed_lengths: torch.Tensor,
    residual_lengths: torch.Tensor | None,
    query_heads: int,
    key: torch.Tensor,
    block_table: torch.Tensor,
    topk: int,
    max_query_len: int,
    compression_ratio: int,
    candidate_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    geometry = query_heads, key.size(-1), topk, max_query_len, block_table.size(1) * key.size(1), compression_ratio
    if candidate_lengths is None:
        return cast(
            "torch.Tensor",
            _INDEXER_METADATA.get_prepared().function(query_offsets, committed_lengths, residual_lengths, *geometry),
        )
    return _SPARSE_INDEXER_METADATA.get_prepared().function(
        query_offsets, committed_lengths, residual_lengths, candidate_lengths, *geometry
    )


def quant_lightning_indexer_v3(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    query_scale: torch.Tensor,
    key_scale: torch.Tensor,
    query_offsets: torch.Tensor,
    committed_lengths: torch.Tensor,
    residual_lengths: torch.Tensor | None,
    block_table: torch.Tensor,
    metadata: torch.Tensor,
    candidate_blocks: torch.Tensor | None,
    candidate_lengths: torch.Tensor | None,
    topk: int,
    max_query_len: int,
    compression_ratio: int,
    candidate_block_size: int,
    source_count: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return selected tokens, source candidate blocks and their device-resident counts."""
    return _INDEXER_V3.get_prepared().function(
        query,
        key,
        weights,
        query_scale,
        key_scale,
        query_offsets,
        committed_lengths,
        residual_lengths,
        block_table,
        metadata,
        candidate_blocks,
        candidate_lengths,
        topk,
        max_query_len,
        compression_ratio,
        2 if candidate_blocks is not None else 1 if source_count is not None else 3,
        candidate_blocks.size(-1) if candidate_blocks is not None else 2048 if source_count is None else source_count,
        candidate_block_size,
    )
