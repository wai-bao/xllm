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

"""CPU contract tests for dense Qwen DCP attention."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from itertools import accumulate
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

import pytest
import torch

pytest.importorskip("torch_npu", reason="Dense DCP backend tests import the NPU attention backend")

from xllm.python.attention.backend import LayerCache
from xllm.python.attention.dense_dcp_backend import DenseDcpAttentionBackend
from xllm.python.attention.dense_dcp_metadata import DenseDcpMetadata
from xllm.python.attention.dense_dcp_metadata_builder import DenseDcpMetadataBuilder
from xllm.python.distributed import AllGatherContext
from xllm.python.kernels_npu.triton import dcp_packed_a2a as dcp
from xllm.python.layers.attention import Attention
from xllm.python.model_executor.forward_context import (
    AclGraphCaptureContext,
    AclGraphExecutionState,
    ForwardContext,
    forward_context,
)
from xllm.python.model_executor.input_batch import InputBatch

layer = Attention(2, 1, 8, 0, 0, scale=0.25)


def _backend() -> DenseDcpAttentionBackend:
    backend = DenseDcpAttentionBackend(
        layer,
        device=torch.device("cpu"),
        dtype=torch.float16,
        dcp_group=MagicMock(size=lambda: 2, rank=lambda: 1),
    )
    backend.bind_kv_caches(
        [
            LayerCache(
                key=torch.empty(8, 4, 1, 8),
                value=torch.empty(8, 4, 1, 8),
            )
        ]
    )
    return backend


def _metadata(
    kv_lengths: list[int],
    *,
    local_slot_mapping: torch.Tensor,
    query_lengths: list[int] | None = None,
    is_prefill: bool = False,
    is_chunked_prefill: bool = False,
) -> SimpleNamespace:
    num_reqs = len(kv_lengths)
    if query_lengths is None:
        query_lengths = kv_lengths if is_prefill else [1] * num_reqs
    return SimpleNamespace(
        local_slot_mapping=local_slot_mapping,
        kv_split_size=2,
        kv_split_rank=1,
        has_kv_shard=True,
        block_table=torch.zeros((num_reqs, 2), dtype=torch.int32),
        kv_seq_lens_host_values=kv_lengths,
        q_cu_seq_lens_host_values=list(accumulate(query_lengths, initial=0)),
        is_prefill=is_prefill,
        is_chunked_prefill=is_chunked_prefill,
    )


def _context(
    backend: DenseDcpAttentionBackend,
    metadata: SimpleNamespace,
    execution_state: AclGraphExecutionState | None = None,
) -> ForwardContext:
    builder = DenseDcpMetadataBuilder(metadata.kv_split_size, metadata.kv_split_rank)
    builder.bind_layer_caches(backend._kv_caches)
    offsets = metadata.q_cu_seq_lens_host_values
    tokens = torch.zeros(offsets[-1], dtype=torch.int32)
    batch = InputBatch.from_runtime(
        tokens, tokens, [metadata.is_prefill or metadata.is_chunked_prefill] * (len(offsets) - 1), offsets
    )
    if execution_state is None:
        dcp_metadata = builder.build(batch, metadata)
    else:
        dcp_metadata = builder.allocate_persistent(batch, metadata)
        builder.update_persistent(dcp_metadata, batch, metadata)
    return ForwardContext(
        attention_backend=backend,
        device=torch.device("cpu"),
        metadata=metadata,
        layer_caches=backend._kv_caches,
        execution_state=execution_state,
        layer_shared_cache={DenseDcpMetadata: dcp_metadata},
    )


@contextmanager
def _mock_dcp_exchange(
    gathered: torch.Tensor, result: torch.Tensor | None = None
) -> Iterator[tuple[MagicMock, MagicMock, MagicMock]]:
    with (
        patch(
            "xllm.python.attention.dense_dcp_backend.start_all_gather",
            return_value=AllGatherContext(gathered, None, None),
        ),
        patch.object(dcp, "get_vectorcore_num", return_value=1),
        patch.object(dcp, "_pack_dcp_output_lse_kernel") as pack,
        patch.object(dcp, "_fused_dcp_lse_combine_kernel") as combine,
        patch("torch.distributed.all_to_all_single") as exchange,
    ):
        merge = combine.__getitem__.return_value
        if result is not None:
            merge.side_effect = lambda _recv, out, *_args, **_kwargs: out.copy_(result)
        yield pack.__getitem__.return_value, merge, exchange


def test_builder_computes_rank_local_kv_lengths_without_localizing_slots() -> None:
    backend = _backend()
    local_slots = torch.tensor([-1, -1, 0, 3, -1], dtype=torch.int32)
    metadata = _metadata(
        [1, 4, 5, 8, 9],
        local_slot_mapping=local_slots,
    )

    with patch("xllm.python.attention.kv_shard_layout.KVShardLayout.localize_slots") as localize_slots:
        context = _context(backend, metadata)

    assert cast(DenseDcpMetadata, context.layer_shared_cache[DenseDcpMetadata]).local_kv_lengths == [0, 0, 1, 4, 4]
    localize_slots.assert_not_called()


def test_execute_requires_builder_metadata_before_collectives() -> None:
    backend = _backend()
    metadata = _metadata([5], local_slot_mapping=torch.tensor([0], dtype=torch.int32))
    context = _context(backend, metadata)
    context.layer_shared_cache.clear()
    with (
        forward_context(context),
        patch("xllm.python.attention.dense_dcp_backend.start_all_gather") as gather,
        pytest.raises(RuntimeError, match="requires DenseDcpMetadata"),
    ):
        backend.execute(torch.empty(1, 16), torch.empty(1, 8), torch.empty(1, 8), layer)
    gather.assert_not_called()


@pytest.mark.parametrize(
    ("kv_lengths", "query_lengths", "slots", "local_lengths"),
    [
        pytest.param([1, 5], None, [-1, 0], [0, 1], id="decode"),
        pytest.param([2, 8], [2, 3], [-1, -1, 0, 1, 2], [0, 1], id="sharded-prefix"),
        pytest.param([6], [2], [-1, -1], [0], id="remote-prefix"),
    ],
)
def test_cached_attention_exchanges_only_prefix_heads(
    kv_lengths: list[int], query_lengths: list[int] | None, slots: list[int], local_lengths: list[int]
) -> None:
    backend = _backend()
    local_slots = torch.tensor(slots, dtype=torch.int32)
    metadata = _metadata(
        kv_lengths,
        local_slot_mapping=local_slots,
        query_lengths=query_lengths,
        is_chunked_prefill=query_lengths is not None,
    )
    context = _context(backend, metadata)
    metadata.local_slot_mapping = None
    tokens = len(slots)
    query = torch.arange(tokens * 16, dtype=torch.float16).view(tokens, -1)
    key = torch.ones(tokens, 8, dtype=torch.float16)
    gathered = torch.empty(tokens, 4, 8, dtype=query.dtype)
    current = query.view(tokens, 2, 8) + 1
    lse = torch.arange(tokens * 2, dtype=torch.float32).view(tokens, 2, 1)
    merged = torch.zeros_like(current)
    with (
        forward_context(context),
        patch("xllm.python.attention.dense_dcp_backend.reshape_paged_cache") as reshape_cache,
        patch.object(backend, "_fused_attention", return_value=(current, lse)) as chunk,
        patch.object(backend._fia, "run", return_value=(torch.ones_like(gathered), torch.zeros(tokens, 4))) as prefix,
        _mock_dcp_exchange(gathered, merged) as (pack, combine, exchange),
    ):
        output = backend.execute(query, key, key, layer)

    dcp_metadata = cast(DenseDcpMetadata, context.layer_shared_cache[DenseDcpMetadata])
    assert dcp_metadata.local_kv_lengths == local_lengths
    assert reshape_cache.call_args.args[0] is local_slots
    if query_lengths is None:
        chunk.assert_not_called()
    else:
        torch.testing.assert_close(chunk.call_args.args[0], query.view_as(current))
        assert chunk.call_args.kwargs["q_cu_seq_lens"] == metadata.q_cu_seq_lens_host_values
        torch.testing.assert_close(combine.call_args.args[2], current)
        torch.testing.assert_close(combine.call_args.args[3], lse[..., 0])
    if any(local_lengths):
        assert prefix.call_args.args[0] is gathered
        assert pack.call_args.args[3].tolist() == (
            [True, False] if query_lengths is None else [True, True, False, False, False]
        )
    else:
        prefix.assert_not_called()
        pack.assert_not_called()
        assert not exchange.call_args.args[1].count_nonzero()
    torch.testing.assert_close(output, merged.flatten(1))


def test_chunked_prefill_rejects_query_longer_than_kv_history() -> None:
    backend = _backend()
    metadata = _metadata(
        [1],
        local_slot_mapping=torch.tensor([-1, -1], dtype=torch.int32),
        query_lengths=[2],
        is_chunked_prefill=True,
    )

    with pytest.raises(RuntimeError, match="query length exceeds"):
        _context(backend, metadata)


def test_mixed_batch_uses_chunked_prefill_metadata_contract() -> None:
    backend = _backend()
    metadata = _metadata(
        [6, 9],
        local_slot_mapping=torch.tensor([-1, -1, 0], dtype=torch.int32),
        query_lengths=[1, 2],
        is_chunked_prefill=True,
    )

    dcp_metadata = _context(backend, metadata).layer_shared_cache[DenseDcpMetadata]
    assert isinstance(dcp_metadata, DenseDcpMetadata)
    assert dcp_metadata.q_cu_seq_lens == [0, 1, 3]
    assert dcp_metadata.local_kv_lengths == [1, 3]


def test_graph_prepare_reuses_buffers_and_queries_workspace_only_once() -> None:
    backend = _backend()
    metadata = _metadata([5, 9], local_slot_mapping=torch.tensor([0, 1], dtype=torch.int32))
    context = _context(backend, metadata, AclGraphExecutionState({}))
    with (
        forward_context(context),
        patch.object(backend._fia, "_fia") as fia,
    ):
        fia.workspace.return_value = torch.empty(16)
        backend.prepare(metadata, graph_mode=True)
        first = backend._fia._buffers
        with patch("torch.empty", wraps=torch.empty) as allocate:
            backend.prepare(metadata, graph_mode=True)
        allocate.assert_not_called()
        second = backend._fia._buffers
    fia.workspace.assert_called_once()
    assert first is not None and second is not None
    assert first.output.shape == (2, 4, 8)
    assert first.lse.shape == (2, 4, 1)
    assert first.lse.dtype == torch.float32
    assert first.output is second.output
    assert first.lse is second.lse
    assert first.workspace is second.workspace
    assert first.block_table is metadata.block_table
    assert fia.workspace.call_args.args[1].data_ptr() == backend._kv_caches[0].key.data_ptr()


@pytest.mark.parametrize(("second_bucket", "share_workspace"), [(1, False), (2, False), (2, True)])
def test_graph_tasks_keep_entry_resources_and_layer_operands_after_switching_buckets(
    second_bucket: int, share_workspace: bool
) -> None:
    backend = _backend()
    backend.bind_kv_caches([LayerCache(torch.empty(8, 4, 1, 8), torch.empty(8, 4, 1, 8)) for _ in range(2)])
    metadata_a = _metadata([5, 9], local_slot_mapping=torch.tensor([0, 1], dtype=torch.int32))
    metadata_b = _metadata([13] * second_bucket, local_slot_mapping=torch.zeros(second_bucket, dtype=torch.int32))
    workspace_pool = [] if share_workspace else None
    context_a = _context(backend, metadata_a, AclGraphExecutionState({}, serial_workspace_pool=workspace_pool))
    context_b = _context(backend, metadata_b, AclGraphExecutionState({}, serial_workspace_pool=workspace_pool))
    capture_a = AclGraphCaptureContext(object(), [])
    capture_b = AclGraphCaptureContext(object(), [])
    queries_a = [torch.empty(2, 4, 8) for _ in range(2)]
    query_b = torch.empty(second_bucket, 4, 8)
    calls = []

    def record_fia(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, **kwargs: object) -> None:
        calls.append((query, key, value, {**kwargs, "kv_seq_lens": cast("list[int]", kwargs["kv_seq_lens"]).copy()}))

    with (
        patch.object(backend._fia, "_fia") as fia,
        patch.object(torch.npu, "ExternalEvent", side_effect=lambda: MagicMock()),
        patch.object(torch.npu, "graph_task_group_begin"),
        patch.object(torch.npu, "graph_task_group_end", side_effect=lambda _: object()),
    ):
        fia.workspace.side_effect = lambda *args, **kwargs: torch.empty(16)
        fia.out.side_effect = record_fia
        with forward_context(replace(context_a, acl_graph=capture_a)):
            backend.prepare(metadata_a, graph_mode=True)
            module_a = context_a.layer_shared_cache[DenseDcpMetadata]
            outputs_a = [
                backend._fia.run(query, cache.key, cache.value, module_a)
                for query, cache in zip(queries_a, backend._kv_caches, strict=True)
            ]
        with forward_context(replace(context_b, acl_graph=capture_b)):
            backend.prepare(metadata_b, graph_mode=True)
            module_b = context_b.layer_shared_cache[DenseDcpMetadata]
            output_b, _ = backend._fia.run(query_b, backend._kv_caches[0].key, backend._kv_caches[0].value, module_b)
        # Replay callbacks run without A's ForwardContext, after B changed the
        # adapter's current selection. They must still bind A and its latest lengths.
        module_a.local_kv_lengths[:] = [4, 7]
        calls.clear()
        for task in capture_a.tasks:
            task.update()
        capture_b.tasks[0].update()

    assert len(capture_a.tasks) == 2
    assert capture_a.tasks[0].event is not capture_a.tasks[1].event
    assert capture_a.tasks[0].handle is not capture_a.tasks[1].handle
    assert outputs_a[0][0] is outputs_a[1][0]
    assert outputs_a[0][1] is outputs_a[1][1]
    assert output_b.data_ptr() != outputs_a[0][0].data_ptr()
    assert (calls[0][3]["workspace"].data_ptr() == calls[2][3]["workspace"].data_ptr()) is share_workspace
    for index, (query, key, value, kwargs) in enumerate(calls[:2]):
        assert query is queries_a[index]
        assert key.data_ptr() == backend._kv_caches[index].key.data_ptr()
        assert value.data_ptr() == backend._kv_caches[index].value.data_ptr()
        assert kwargs["kv_seq_lens"] == [4, 7]
        assert kwargs["out"][0] is outputs_a[0][0]
        assert kwargs["block_table"] is metadata_a.block_table
    assert calls[2][0] is query_b
    assert calls[2][3]["kv_seq_lens"] == [5] * second_bucket
    assert calls[2][3]["out"][0] is output_b


@pytest.mark.parametrize("chunked", [False, True])
def test_prefill_without_prefix_skips_query_gather(*, chunked: bool) -> None:
    backend = _backend()
    metadata = _metadata([6], is_prefill=True, local_slot_mapping=torch.tensor([-1, -1, -1, -1, 0, 1]))
    metadata.is_chunked_prefill = chunked
    query = torch.ones(6, 16)
    key = torch.ones(6, 8)
    value = torch.ones_like(key)
    expected = torch.ones(6, 2, 8)
    with (
        forward_context(_context(backend, metadata)),
        patch("xllm.python.attention.dense_dcp_backend.start_all_gather") as gather,
        patch("xllm.python.attention.dense_dcp_backend.reshape_paged_cache"),
        patch.object(backend, "_fused_attention", return_value=(expected, None)) as fia,
    ):
        result = backend.execute(query, key, value, layer)
    gather.assert_not_called()
    assert fia.call_args.args[1].data_ptr() == key.data_ptr()
    assert "block_table" not in fia.call_args.kwargs
    assert fia.call_args.kwargs["q_cu_seq_lens"] == [0, 6]
    torch.testing.assert_close(result, expected.reshape(6, 16))


def test_graph_capture_failure_closes_task_group_without_registering_a_task() -> None:
    backend = _backend()
    metadata = _metadata([5], local_slot_mapping=torch.tensor([0], dtype=torch.int32))
    context = _context(backend, metadata, AclGraphExecutionState({}))
    capture = AclGraphCaptureContext(object(), [])
    with (
        forward_context(replace(context, acl_graph=capture)),
        patch.object(backend._fia, "_fia") as fia,
        patch.object(torch.npu, "ExternalEvent"),
        patch.object(torch.npu, "graph_task_group_begin") as begin,
        patch.object(torch.npu, "graph_task_group_end") as end,
    ):
        fia.workspace.return_value = torch.empty(16)
        fia.out.side_effect = RuntimeError("FIA failed")
        backend.prepare(metadata, graph_mode=True)
        with pytest.raises(RuntimeError, match="FIA failed"):
            backend._fia.run(
                torch.empty(1, 4, 8),
                backend._kv_caches[0].key,
                backend._kv_caches[0].value,
                context.layer_shared_cache[DenseDcpMetadata],
            )
    begin.assert_called_once_with(capture.stream)
    end.assert_called_once_with(capture.stream)
    assert capture.tasks == []


def test_graph_prepare_rejects_replacing_an_entry_block_table() -> None:
    backend = _backend()
    metadata = _metadata([5], local_slot_mapping=torch.tensor([0], dtype=torch.int32))
    context = _context(backend, metadata, AclGraphExecutionState({}))
    with (
        forward_context(context),
        patch.object(backend._fia, "_fia") as fia,
    ):
        fia.workspace.return_value = torch.empty(16)
        backend.prepare(metadata, graph_mode=True)
        metadata.block_table = metadata.block_table.clone()
        with pytest.raises(RuntimeError, match="address changed"):
            backend.prepare(metadata, graph_mode=True)


def test_merge_scratch_is_shared_within_an_entry_but_not_between_entries() -> None:
    backend = _backend()
    metadata = _metadata([5], local_slot_mapping=torch.tensor([0], dtype=torch.int32))
    context_a = _context(backend, metadata, AclGraphExecutionState({}))
    context_b = _context(backend, metadata, AclGraphExecutionState({}))
    backend._fia = MagicMock()
    backend._fia.run.return_value = (
        torch.ones(1, 4, 8, dtype=torch.float16),
        torch.zeros(1, 4, dtype=torch.float32),
    )
    query = torch.zeros(1, 2 * 8, dtype=torch.float16)
    key = torch.zeros(1, 1, 8, dtype=torch.float16)
    value = torch.zeros_like(key)
    gathered_query = torch.empty(1, 4, 8, dtype=torch.float16)

    def run(context: ForwardContext) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with (
            forward_context(context),
            patch("xllm.python.attention.dense_dcp_backend.reshape_paged_cache"),
            _mock_dcp_exchange(gathered_query) as (pack, _, exchange),
        ):
            output = backend.execute(query, key, value, layer)
        return output, pack.call_args.args[2], exchange.call_args.args[0]

    for first, second, other in zip(run(context_a), run(context_a), run(context_b), strict=True):
        assert first.data_ptr() == second.data_ptr()
        assert first.data_ptr() != other.data_ptr()
