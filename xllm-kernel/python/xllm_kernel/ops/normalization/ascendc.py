# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Prepare the package-owned AscendC normalization implementations."""

import ctypes
from collections.abc import Callable
from functools import cache
from importlib.resources import files

import torch

from xllm_kernel import _ascendc_opp  # noqa: F401
from xllm_kernel.ops.normalization import (
    FUSED_ADD_GEMMA_RMS_NORM_CONTRACT,
    RMS_NORM_CAST_CONTRACT,
    RMS_NORM_DYNAMIC_QUANT_CONTRACT,
    RMS_NORM_GATED_CONTRACT,
)
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel

torch.ops.xllm_kernel.prepare_gamma_add_rms_norm()
torch.ops.xllm_kernel.prepare_ascendc_normalization()
HAS_RMS_NORM_CAST = torch.ops.xllm_kernel.supports_rms_norm_cast()
if HAS_RMS_NORM_CAST:
    register_kernel(
        name="npu.ascendc.rms_norm_cast",
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="A2/A3 nonempty FP16 or BF16 rows and a matching 1D norm weight.",
        solution="ascendc",
        binding="aclnn",
        contract=RMS_NORM_CAST_CONTRACT,
    )(torch.ops.xllm_kernel.rms_norm_cast.default)
register_kernel(
    name="npu.ascendc.fused_add_gemma_rms_norm",
    platform=PlatformEnum.NPU,
    execution_modes=("eager", "aclgraph"),
    input_domain="Nonempty NPU ND input and residual with matching shape and FP16, BF16 or FP32 dtype.",
    solution="ascendc",
    binding="aclnn",
    contract=FUSED_ADD_GEMMA_RMS_NORM_CONTRACT,
)(torch.ops.xllm_kernel.fused_add_gemma_rms_norm.default)
register_kernel(
    name="npu.ascendc.rms_norm_gated",
    platform=PlatformEnum.NPU,
    execution_modes=("eager", "aclgraph"),
    input_domain="Nonempty NPU FP16, BF16 or FP32 input with a matching gate and 1D weight.",
    solution="ascendc",
    binding="aclnn",
    contract=RMS_NORM_GATED_CONTRACT,
)(torch.ops.xllm_kernel.rms_norm_gated.default)
register_kernel(
    name="npu.ascendc.rms_norm_dynamic_quant",
    platform=PlatformEnum.NPU,
    execution_modes=("eager", "aclgraph"),
    input_domain="Nonempty NPU FP16 or BF16 input with a matching 1D weight.",
    solution="ascendc",
    binding="aclnn",
    contract=RMS_NORM_DYNAMIC_QUANT_CONTRACT,
)(torch.ops.xllm_kernel.rms_norm_dynamic_quant.default)


@cache
def _reduce_add_rms_launcher() -> Callable[..., None]:
    library = files("xllm_kernel") / "ascendc_opp/xllm_kernel/op_api/lib/libcust_opapi.so"
    launch = ctypes.CDLL(str(library)).xllmReduceAddRmsNorm
    launch.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_uint32] * 3 + [ctypes.c_float]
    launch.restype = None
    return launch


def reduce_add_rms_norm(
    partials: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    token_count, hidden_size = residual.shape
    if residual.device.type != "npu" or any(
        x.device != residual.device or x.dtype != torch.bfloat16 or not x.is_contiguous()
        for x in (partials, residual, weight)
    ):
        raise ValueError("Expected contiguous BF16 inputs on one NPU")
    if (
        not 128 <= hidden_size <= 8192
        or hidden_size % 64
        or weight.shape != (hidden_size,)
        or partials.shape[1:] != residual.shape
    ):
        raise ValueError("Invalid TP RMSNorm layout")
    if not partials.shape[0] or partials.numel() >= 2**32:
        raise ValueError("Expected complete rank-major partials")
    out, updated = torch.empty_like(residual), torch.empty_like(residual)
    if token_count:
        with torch.npu.device(residual.device):
            _reduce_add_rms_launcher()(
                torch.npu.current_stream().npu_stream,
                partials.data_ptr(),
                residual.data_ptr(),
                weight.data_ptr(),
                out.data_ptr(),
                updated.data_ptr(),
                token_count,
                hidden_size,
                partials.shape[0],
                eps,
            )
    return out, updated
