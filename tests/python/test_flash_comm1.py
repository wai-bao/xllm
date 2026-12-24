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

"""FlashComm1 admission, layout, and real TP collective equivalence.

Run device cases with two or four idle NPUs:
  torchrun --standalone --nproc_per_node=2 -m pytest -q tests/python/test_flash_comm1.py -k distributed
"""

from __future__ import annotations

import os
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from scripts.logger import logger
from tests.python.qwen3_5_test_utils import make_config
from xllm.python import distributed
from xllm.python.attention.backend import LayerCache
from xllm.python.layers.flash_comm1 import FlashComm1Context, FlashComm1MetadataBuilder, get_flash_comm1_context
from xllm.python.layers.linear import RowParallelLinear
from xllm.python.layers.npu.flash_comm1 import FlashComm1GatedMLP, FlashComm1RowParallelLinear
from xllm.python.layers.npu.qwen3_5.gated_delta_net import NpuQwen3_5GatedDeltaNet
from xllm.python.layers.npu.qwen3_5.gdn_metadata import GdnMetadata
from xllm.python.layers.npu.qwen3_5.gdn_metadata_builder import Qwen3_5GdnMetadataBuilder
from xllm.python.model_executor.forward_context import ForwardContext, forward_context
from xllm.python.model_executor.input_batch import InputBatch


def _flashcomm_inputs(
    *ends: int, device: torch.device | None = None, is_prefill: bool = True, **overrides: list[int] | bool
) -> tuple[InputBatch, SimpleNamespace]:
    tokens = torch.zeros(ends[-1], dtype=torch.long, device=device)
    batch = InputBatch.from_runtime(tokens, tokens, (is_prefill,) * len(ends), (0, *ends))
    metadata = SimpleNamespace(
        is_prefill=is_prefill, is_chunked_prefill=False, is_mixed=False, q_cu_seq_lens_host_values=batch.query_start_loc
    )
    vars(metadata).update(overrides)
    return batch, metadata


def _capture_partials(layer: RowParallelLinear, monkeypatch: pytest.MonkeyPatch) -> list[torch.Tensor]:
    partials: list[torch.Tensor] = []
    matmul = layer._forward_matmul

    def capture(x: torch.Tensor) -> torch.Tensor:
        output = matmul(x)
        # AllReduce mutates the projection output. Snapshot its actual input
        # before either collective, without substituting any computation.
        partials.append(output.detach().clone())
        return output

    monkeypatch.setattr(layer, "_forward_matmul", capture)
    return partials


def _sum_reference(
    partial: torch.Tensor, world_size: int, bias: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    values = distributed.tp_all_gather(partial, dim=0, world_size=world_size)
    values = values.reshape(world_size, *partial.shape).cpu().double()
    reference = values.sum(dim=0)
    magnitude = values.abs().sum(dim=0)
    additions = world_size - 1
    if bias is not None:
        bias = bias.detach().cpu().double()
        reference += bias
        magnitude += bias.abs()
        additions += 1
    # Bound any BF16 summation order by gamma_n * sum(abs(operands)),
    # including the replicated bias addition. A relative-only tolerance on
    # the final sum is invalid near cancellation. FP64 is the reference.
    unit_roundoff = torch.finfo(partial.dtype).eps / 2
    gamma = additions * unit_roundoff / (1 - additions * unit_roundoff)
    return reference, gamma * magnitude


def _assert_sum_roundoff(
    output: torch.Tensor, reference: torch.Tensor, bound: torch.Tensor, label: str, rank: int
) -> None:
    error = (output.detach().cpu().double() - reference).abs()
    logger.info(
        "rank=%s %s max_abs_error=%s max_roundoff_bound=%s", rank, label, error.max().item(), bound.max().item()
    )
    assert torch.all(error <= bound), f"{label} exceeds the BF16 summation error bound"


@pytest.mark.parametrize("num_tokens,active", [(0, False), (31, False), (32, True), (33, True)])
def test_prefill_threshold(num_tokens: int, active: bool) -> None:
    context = FlashComm1MetadataBuilder(2, 0, 32).build(*_flashcomm_inputs(num_tokens))
    assert (context is not None) == active
    if context is not None:
        assert context.local_num_tokens % 16 == 0
        assert context.local_num_tokens * context.tp_size >= num_tokens


@pytest.mark.parametrize("overrides", [{"is_mixed": True}, {"q_cu_seq_lens_host_values": [0]}])
def test_excluded_batches_keep_replicated_rows(overrides: dict[str, list[int] | bool]) -> None:
    assert FlashComm1MetadataBuilder(2, 0, 0).build(*_flashcomm_inputs(33, **overrides)) is None


def test_decode_stays_replicated_and_pure_chunked_prefill_can_shard() -> None:
    builder = FlashComm1MetadataBuilder(2, 0, 0)
    assert builder.build(*_flashcomm_inputs(33, is_prefill=False)) is None
    assert builder.build(*_flashcomm_inputs(33, is_prefill=False, is_chunked_prefill=True)) is not None


def test_negative_prefill_threshold_is_rejected() -> None:
    cfg = make_config(enable_flashcomm1=True, flashcomm1_min_prefill_tokens=-1)
    with pytest.raises(ValueError, match="nonnegative"):
        cfg.validate()


@pytest.mark.parametrize("mode", ["aiv", "ai_cpu", "none", ""])
def test_mmrs_options_follow_prefill_admission(mode: str) -> None:
    cfg = make_config(enable_flashcomm1=True, enable_mmrs_fusion=True, mmrs_comm_mode=mode)
    cfg.validate()
    builder = FlashComm1MetadataBuilder(2, 0, 32, enable_mmrs_fusion=True, mmrs_comm_mode=mode)
    context = builder.build(*_flashcomm_inputs(32))
    assert context is not None and context.enable_mmrs_fusion
    assert context.mmrs_comm_mode == mode


def test_invalid_mmrs_mode_is_rejected_only_when_enabled() -> None:
    cfg = make_config(enable_flashcomm1=True, enable_mmrs_fusion=True, mmrs_comm_mode="invalid")
    with pytest.raises(ValueError, match="mmrs_comm_mode"):
        cfg.validate()
    cfg.enable_mmrs_fusion = False
    cfg.validate()
    cfg.enable_mmrs_fusion = True
    cfg.enable_flashcomm1 = False
    cfg.validate()


def _reject_unfused_matmul(x: torch.Tensor) -> torch.Tensor:
    raise AssertionError("MMRS must not execute a separate matmul")


@pytest.mark.parametrize("transposed", [False, True])
def test_mmrs_pads_inputs_reuses_weight_storage_and_adds_bias_once(
    monkeypatch: pytest.MonkeyPatch, transposed: bool
) -> None:
    layer = FlashComm1RowParallelLinear(256, 32, 2, bias=True, dtype=torch.bfloat16, device="cpu")
    if transposed:
        layer.weight = torch.nn.Parameter(layer.weight.t().contiguous())
        layer._weight_is_transposed = True
    with torch.no_grad():
        layer.weight.fill_(1)
        layer.bias.fill_(0.125)
    monkeypatch.setattr(layer, "_forward_matmul", _reject_unfused_matmul)
    seen: list[torch.Tensor] = []

    def mmrs(x: torch.Tensor, weight: torch.Tensor, world: int, mode: str) -> torch.Tensor:
        assert x.shape == (64, 256) and world == 2 and mode == "aiv"
        assert torch.count_nonzero(x[33:]) == 0
        assert weight.shape == (256, 32) and weight.data_ptr() == layer.weight.data_ptr()
        seen.append(weight)
        return torch.ones(32, 32, dtype=x.dtype)

    monkeypatch.setattr(distributed, "matmul_reduce_scatter", mmrs)
    plan = FlashComm1Context(33, 32, 2, 0, enable_mmrs_fusion=True)
    context = ForwardContext(None, torch.device("cpu"), None, [], layer_shared_cache={FlashComm1Context: plan})
    with forward_context(context), torch.no_grad():
        actual = layer(torch.ones(33, 256, dtype=torch.bfloat16))
        layer.weight.fill_(2)
        layer(torch.ones(33, 256, dtype=torch.bfloat16))
    torch.testing.assert_close(actual, torch.full_like(actual, 1.125), rtol=0, atol=0)
    assert len(seen) == 2 and torch.all(seen[0] == 2)


def test_mmrs_execution_error_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    layer = FlashComm1RowParallelLinear(256, 32, 2, dtype=torch.bfloat16, device="cpu")
    monkeypatch.setattr(layer, "_forward_matmul", _reject_unfused_matmul)

    def fail(x: torch.Tensor, weight: torch.Tensor, world: int, mode: str) -> torch.Tensor:
        raise RuntimeError("MMRS execution failed")

    monkeypatch.setattr(distributed, "matmul_reduce_scatter", fail)
    plan = FlashComm1Context(32, 16, 2, 0, enable_mmrs_fusion=True)
    context = ForwardContext(None, torch.device("cpu"), None, [], layer_shared_cache={FlashComm1Context: plan})
    with forward_context(context), pytest.raises(RuntimeError, match="MMRS execution failed"):
        layer(torch.ones(32, 256, dtype=torch.bfloat16))


@pytest.mark.parametrize("width,dtype", [(128, torch.bfloat16), (256, torch.float32)])
def test_mmrs_unsupported_geometry_keeps_separate_reduction(
    monkeypatch: pytest.MonkeyPatch, width: int, dtype: torch.dtype
) -> None:
    layer = FlashComm1RowParallelLinear(width, 32, 2, dtype=dtype, device="cpu")
    with torch.no_grad():
        layer.weight.fill_(1)

    def reduce(x: torch.Tensor, world: int) -> torch.Tensor:
        return x.chunk(world)[0] * world

    def reject(x: torch.Tensor, weight: torch.Tensor, world: int, mode: str) -> torch.Tensor:
        raise AssertionError("unsupported MMRS must be excluded before execution")

    monkeypatch.setattr(distributed, "reduce_scatter", reduce)
    monkeypatch.setattr(distributed, "matmul_reduce_scatter", reject)
    plan = FlashComm1Context(32, 16, 2, 0, enable_mmrs_fusion=True)
    context = ForwardContext(None, torch.device("cpu"), None, [], layer_shared_cache={FlashComm1Context: plan})
    with forward_context(context), torch.no_grad():
        actual = layer(torch.ones(32, width, dtype=dtype))
    torch.testing.assert_close(actual, torch.full((16, 32), 2 * width, dtype=dtype), rtol=0, atol=0)


def test_context_is_scoped_to_one_forward() -> None:
    plan = FlashComm1Context(33, 32, 2, 0)
    context = ForwardContext(None, torch.device("cpu"), None, [], layer_shared_cache={FlashComm1Context: plan})
    with forward_context(context):
        assert get_flash_comm1_context() is plan
    assert get_flash_comm1_context() is None


@pytest.fixture(scope="module")
def npu_tp() -> tuple[torch.device, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size not in (2, 4) or "LOCAL_RANK" not in os.environ:
        pytest.skip("requires two or four idle NPUs and torchrun")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("npu", rank)
    torch.npu.set_device(device)
    group = distributed.init_process_group(
        "tp",
        os.environ["MASTER_ADDR"],
        int(os.environ["MASTER_PORT"]) + 7,
        rank,
        world_size,
        str(device),
        rank,
        world_size,
    )
    from xllm.python.distributed.npu.hccl import get_hccl_comm

    get_hccl_comm(group, device, initialize=True)
    return device, rank, world_size


@pytest.mark.parametrize("num_tokens", [1, 31, 32, 33, 97])
def test_distributed_projection_and_mlp_match_all_reduce(
    npu_tp: tuple[torch.device, int, int], num_tokens: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    device, rank, world_size = npu_tp
    torch.manual_seed(1234)
    hidden = torch.randn(num_tokens, 64, dtype=torch.bfloat16, device=device)
    plan = FlashComm1MetadataBuilder(world_size, rank, 0).build(*_flashcomm_inputs(num_tokens))
    assert plan is not None
    torch.testing.assert_close(plan.gather(plan.shard(hidden)), hidden, rtol=0, atol=0)

    torch.manual_seed(4321 + rank)
    local_hidden_size = 64 // world_size
    projection = FlashComm1RowParallelLinear(
        local_hidden_size, 64, world_size, bias=True, dtype=torch.bfloat16, device=device
    )
    mlp = FlashComm1GatedMLP(64, 128, world_size, torch.bfloat16, device)
    projection_partials = _capture_partials(projection, monkeypatch)
    mlp_partials = _capture_partials(mlp.down_proj, monkeypatch)
    with torch.no_grad():
        for parameter in (*projection.parameters(), *mlp.parameters()):
            parameter.normal_(std=0.02)
        projection.bias.fill_(0.125)
        local_input = hidden[:, rank * local_hidden_size : (rank + 1) * local_hidden_size].contiguous()
        expected_projection = projection(local_input)
        expected_mlp = mlp(hidden)
        context = ForwardContext(None, device, None, [], layer_shared_cache={FlashComm1Context: plan})
        with forward_context(context):
            actual_projection = plan.gather(projection(local_input))
            actual_mlp = plan.gather(mlp(plan.shard(hidden)))
    projection_ref, projection_bound = _sum_reference(projection_partials[0], world_size, projection.bias)
    mlp_ref, mlp_bound = _sum_reference(mlp_partials[0], world_size)
    torch.testing.assert_close(projection_partials[0], projection_partials[1], rtol=0, atol=0)
    torch.testing.assert_close(mlp_partials[0], mlp_partials[1], rtol=0, atol=0)
    for name, actual, expected, reference, bound in (
        ("projection", actual_projection, expected_projection, projection_ref, projection_bound),
        ("mlp", actual_mlp, expected_mlp, mlp_ref, mlp_bound),
    ):
        _assert_sum_roundoff(actual, reference, bound, f"{name}/reduce_scatter", rank)
        _assert_sum_roundoff(expected, reference, bound, f"{name}/all_reduce", rank)
        if world_size == 2:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _matmul_sum_reference(
    inputs: torch.Tensor, weight: torch.Tensor, world_size: int, bias: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP64 reference including matmul accumulation and low-precision reduction."""
    all_inputs = distributed.tp_all_gather(inputs.detach(), dim=0, world_size=world_size)
    all_weights = distributed.tp_all_gather(weight.detach(), dim=0, world_size=world_size)
    all_inputs = all_inputs.reshape(world_size, *inputs.shape).cpu().double()
    all_weights = all_weights.reshape(world_size, *weight.shape).cpu().double()
    partials = torch.bmm(all_inputs, all_weights.transpose(1, 2))
    reference = partials.sum(0)
    magnitude = partials.abs().sum(0)
    product_magnitude = torch.bmm(all_inputs.abs(), all_weights.transpose(1, 2).abs()).sum(0)
    fp32_roundoff = torch.finfo(torch.float32).eps / 2
    accumulation_error = inputs.shape[1] * fp32_roundoff / (1 - inputs.shape[1] * fp32_roundoff) * product_magnitude
    additions = world_size + 1  # Allow partial-result and final-output rounding.
    if bias is not None:
        bias = bias.detach().cpu().double()
        reference += bias
        magnitude += bias.abs()
        additions += 1
    roundoff = torch.finfo(inputs.dtype).eps / 2
    gamma = additions * roundoff / (1 - additions * roundoff)
    return reference, gamma * magnitude + (1 + gamma) * accumulation_error


@pytest.mark.parametrize(
    "tokens,transposed,bias",
    [(1, False, False), (31, False, False), (32, False, True), (33, False, True), (97, True, False)],
)
def test_distributed_mmrs_projection_matches_fp64(
    npu_tp: tuple[torch.device, int, int], monkeypatch: pytest.MonkeyPatch, tokens: int, transposed: bool, bias: bool
) -> None:
    device, rank, world_size = npu_tp
    torch.manual_seed(7213 + rank)
    layer = FlashComm1RowParallelLinear(256, 128, world_size, bias=bias, dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        layer.weight.normal_(std=0.03)
        if bias:
            layer.bias.fill_(0.125)
        if transposed:
            layer.weight = torch.nn.Parameter(layer.weight.t().contiguous())
            layer._weight_is_transposed = True
    inputs = torch.randn(tokens, 256, dtype=torch.bfloat16, device=device) * 0.03
    plan = FlashComm1MetadataBuilder(world_size, rank, 0).build(*_flashcomm_inputs(tokens))
    assert plan is not None
    outputs = []
    for enabled in (False, True):
        context = ForwardContext(
            None, device, None, [], layer_shared_cache={FlashComm1Context: replace(plan, enable_mmrs_fusion=enabled)}
        )
        with forward_context(context), torch.no_grad(), monkeypatch.context() as guard:
            if enabled:
                guard.setattr(layer, "_forward_matmul", _reject_unfused_matmul)
            outputs.append(plan.gather(layer(inputs)))
    checkpoint_weight = layer.weight.t() if transposed else layer.weight
    reference, bound = _matmul_sum_reference(inputs, checkpoint_weight, world_size, layer.bias)
    _assert_sum_roundoff(outputs[0], reference, bound, "mmrs_projection/separate", rank)
    _assert_sum_roundoff(outputs[1], reference, bound, "mmrs_projection/fused", rank)


@pytest.mark.parametrize("mmrs", [False, True], ids=["reduce_scatter", "mmrs"])
@torch.no_grad()
def test_distributed_gdn_preserves_prefill_and_decode_state(
    npu_tp: tuple[torch.device, int, int], monkeypatch: pytest.MonkeyPatch, *, mmrs: bool
) -> None:
    device, rank, world_size = npu_tp
    heads = world_size * (2 if mmrs else 1)
    cfg = make_config(
        hidden_size=256 if mmrs else 64,
        num_experts=0,
        tp_size=world_size,
        tp_rank=rank,
        world_size=world_size,
        moe_tp_size=world_size,
        linear_num_key_heads=heads,
        linear_num_value_heads=heads,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        layer_types=["linear_attention"],
    )
    torch.manual_seed((1297 if mmrs else 5234) + rank)
    layer = NpuQwen3_5GatedDeltaNet(cfg, 0, device)
    for parameter in layer.parameters():
        parameter.normal_(std=0.02)
    layer.norm_weight.fill_(1)
    if mmrs:
        projections: list[torch.Tensor] = []

        def capture_input(_module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
            projections.append(args[0].clone())

        layer.out_proj.register_forward_pre_hook(capture_input)
    else:
        projections = _capture_partials(layer.out_proj, monkeypatch)
    fused = Mock(wraps=distributed.matmul_reduce_scatter)
    monkeypatch.setattr(distributed, "matmul_reduce_scatter", fused)

    batch, prefill = _flashcomm_inputs(17, 37, device=device)
    next_batch, decode = _flashcomm_inputs(1, 2, device=device, is_prefill=False)
    decode.linear_state_indices = prefill.linear_state_indices = torch.tensor([1, 2], dtype=torch.int32, device=device)
    prefill.has_initial_state = torch.zeros(2, dtype=torch.bool, device=device)
    prefill.q_cu_seq_lens = torch.tensor(batch.query_start_loc, dtype=torch.int32, device=device)
    plan = FlashComm1MetadataBuilder(world_size, rank, 0).build(batch, prefill)
    assert plan is not None
    torch.manual_seed(1024 if mmrs else 8234)
    hidden = torch.randn(batch.num_tokens, cfg.hidden_size, dtype=cfg.dtype, device=device)
    decode_hidden = torch.randn(next_batch.num_tokens, cfg.hidden_size, dtype=cfg.dtype, device=device)
    outputs, states = [], []
    for context in (plan, replace(plan, enable_mmrs_fusion=True)) if mmrs else (None, plan):
        conv = torch.zeros(3, 3, layer.conv_dim, dtype=cfg.dtype, device=device)
        ssm = torch.zeros(3, layer.num_v_heads, 128, 128, dtype=torch.float32, device=device)
        caches = [LayerCache(key=None, value=None, conv=conv, ssm=ssm)]
        builder = Qwen3_5GdnMetadataBuilder(cfg)
        builder.bind_layer_caches(caches)
        shared: dict[object, object] = {GdnMetadata: builder.build(batch, prefill), FlashComm1Context: context}
        with forward_context(ForwardContext(Mock(), device, prefill, caches, layer_shared_cache=shared)):
            output = layer(hidden) if context is None else context.gather(layer(context.shard(hidden)))
        prefill_conv, prefill_ssm = conv.clone(), ssm.clone()
        with forward_context(
            ForwardContext(
                Mock(), device, decode, caches, layer_shared_cache={GdnMetadata: builder.build(next_batch, decode)}
            )
        ):
            outputs.append((output, layer(decode_hidden)))
        states.append((prefill_conv, prefill_ssm, conv, ssm))

    assert fused.call_count == int(mmrs)
    torch.testing.assert_close(states[0], states[1], rtol=0, atol=0)
    torch.testing.assert_close(projections[:2], projections[2:], rtol=0, atol=0)
    if not mmrs and world_size == 2:
        torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    for i, name in enumerate(("prefill", "decode")):
        reference, bound = (
            _matmul_sum_reference(projections[i], layer.out_proj.weight, world_size)
            if mmrs
            else _sum_reference(projections[i], world_size)
        )
        _assert_sum_roundoff(outputs[0][i], reference, bound, f"gdn_{name}/off", rank)
        _assert_sum_roundoff(outputs[1][i], reference, bound, f"gdn_{name}/on", rank)
