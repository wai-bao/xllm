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

"""Dense GQA decode-context-parallel attention for Ascend NPU."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.distributed import ProcessGroup
from xllm_kernel.ops.kv_cache import reshape_paged_cache

from xllm.python.attention.backend import (
    AttentionMetadata,
    LayerCache,
)
from xllm.python.attention.dense_dcp_execution import DenseDcpFia
from xllm.python.attention.dense_dcp_metadata import DenseDcpMetadata
from xllm.python.attention.npu_paged_attention import NpuPagedAttentionBackend
from xllm.python.distributed import finish_all_gather, start_all_gather
from xllm.python.kernels_npu.triton.dcp_packed_a2a import dcp_all_to_all
from xllm.python.model_executor.forward_context import get_execution_context

if TYPE_CHECKING:
    from xllm.python.layers.attention import Attention


class DenseDcpAttentionBackend(NpuPagedAttentionBackend):
    """FIA backend that shards replicated GQA KV cache across DCP ranks."""

    def __init__(
        self,
        layer: Attention,
        device: torch.device,
        dtype: torch.dtype,
        dcp_group: ProcessGroup,
    ) -> None:
        super().__init__(layer, device, dtype)
        self._dcp_group = dcp_group
        self._fia = DenseDcpFia(layer.num_heads * dcp_group.size(), layer.scale, dtype)

    @property
    def supports_device_kv_lengths(self) -> bool:
        # This backend replaces the paged decode path that consumes them.
        return False

    def bind_kv_caches(self, kv_caches: list[LayerCache]) -> None:
        super().bind_kv_caches(kv_caches)
        self._fia.bind_layer_caches(kv_caches)

    def prepare(
        self,
        metadata: AttentionMetadata,
        *,
        graph_mode: bool = False,
    ) -> None:
        self._fia.prepare(metadata, graph_mode=graph_mode)

    @property
    def prepares_graph_step(self) -> bool:
        # The DCP FIA keeps its own replay lengths, refreshed by its metadata builder.
        return False

    def execute(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: Attention,
    ) -> torch.Tensor:
        dcp_metadata = get_execution_context(DenseDcpMetadata)
        if dcp_metadata is None:
            raise RuntimeError("Dense DCP attention requires DenseDcpMetadata from its metadata builder")

        layer_cache = self._kv_caches[layer.layer_id]
        key_cache, value_cache = layer_cache.key, layer_cache.value
        if key_cache is None or value_cache is None:
            raise RuntimeError(f"KV cache is missing for layer {layer.layer_id}")

        num_tokens = int(q.shape[0])
        query = q.view(num_tokens, self.num_heads, self.head_dim).contiguous()
        key = k.view(num_tokens, self.num_kv_heads, self.head_dim).contiguous()
        value = v.view(num_tokens, self.num_kv_heads, self.head_dim).contiguous()

        gather = start_all_gather(query, dim=1, group=self._dcp_group) if dcp_metadata.local_kv_lengths else None
        reshape_paged_cache(dcp_metadata.local_slot_mapping, key, value, key_cache, value_cache)
        current = None
        if gather is None or dcp_metadata.merge_current_chunk:
            current = self._fused_attention(
                query,
                key,
                value,
                causal=True,
                q_cu_seq_lens=dcp_metadata.q_cu_seq_lens,
                scale=self.scale,
                softmax_lse_flag=gather is not None,
            )
            if gather is None:
                return current[0].flatten(1)

        gathered_query = finish_all_gather(gather)
        context = (
            self._fia.run(gathered_query, key_cache, value_cache, dcp_metadata) if dcp_metadata.run_local_fia else None
        )
        return dcp_all_to_all(context, self._dcp_group, current, dcp_metadata.empty_kv_shards).flatten(1)
