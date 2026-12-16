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

"""GLM-5.4 sharded attention and reduction precision on CPU."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


def test_sharded_verify_merges_only_live_bank_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch_npu", sys.modules.get("torch_npu", ModuleType("torch_npu")))
    from xllm.python.attention.backend import LayerCache
    from xllm.python.kernels_npu.sparse_attention import merge_mla_banks
    from xllm.python.models import glm5_4

    metadata = SimpleNamespace(
        block_table=torch.tensor([[3, 8], [3, 1], [0, 0]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([4, 5, 1]),
        slot_mapping=torch.tensor([15, 4, -1]),
    )
    layout = glm5_4.KVShardLayout(physical_block_size=2, dcp_size=2, dcp_rank=0)
    batch = glm5_4.ShardedKvBatch.build_graph(metadata, layout, preserve_local_kv=True)

    def gather(tensor: torch.Tensor, **_: object) -> torch.Tensor:
        return torch.cat((tensor, tensor + 10), dim=0)

    monkeypatch.setattr(glm5_4.distributed, "all_gather", gather, raising=False)
    bank = torch.arange(8).view(4, 2, 1, 1)
    latent = torch.tensor([[100], [200], [300]])
    key, rotary = batch.materialize(LayerCache(key=bank, value=bank + 50), (latent, latent + 50))
    torch.testing.assert_close(key[[3, 11, 12], 0], torch.tensor([100, 100, 200]))
    torch.testing.assert_close(rotary[[3, 11, 12], 0], torch.tensor([150, 150, 250]))

    prefix = key[[3, 11, 16]].to(torch.bfloat16)
    window = torch.tensor([[20.0], [float("nan")], [float("nan")]], dtype=prefix.dtype)
    prefix_lse = torch.tensor([[3.0], [1.0], [0.0]]).log()
    window_lse = torch.tensor([[0.0], [-torch.inf], [-torch.inf]])
    merged = merge_mla_banks((prefix, prefix_lse), (window, window_lse))
    torch.testing.assert_close(merged, torch.tensor([[80.0], [100.0], [0.0]], dtype=prefix.dtype))


def test_moe_rounds_after_tp_reduction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch_npu", sys.modules.get("torch_npu", ModuleType("torch_npu")))
    from xllm.python import kernels
    from xllm.python.models import glm5_4

    hidden = torch.zeros((1, 1), dtype=torch.bfloat16)

    def tp_all_reduce(value: torch.Tensor) -> None:
        assert value.dtype == torch.float32
        value.add_(2**-8)

    monkeypatch.setattr(glm5_4.distributed, "tp_all_reduce", tp_all_reduce)
    monkeypatch.setattr(glm5_4.distributed, "tp_all_gather", lambda x, **_: x)
    monkeypatch.setattr(kernels, "fused_add_rms_norm", lambda _partials, x, *_: (x, x))
    layer = SimpleNamespace(
        size=2,
        prefill_cp=False,
        projection_parts=1,
        attn=lambda x, *_: (x, None),
        input_norm=torch.nn.Identity(),
        mlp=lambda x: torch.full_like(x, 1 + 2**-8, dtype=torch.float32),
        post_norm=torch.nn.RMSNorm(1),
    )
    result, _ = glm5_4.Glm54DecoderLayer.forward(layer, hidden, SimpleNamespace(pcp=None), 0, [])
    torch.testing.assert_close(result, torch.full_like(hidden, 1 + 2**-7), rtol=0, atol=0)
