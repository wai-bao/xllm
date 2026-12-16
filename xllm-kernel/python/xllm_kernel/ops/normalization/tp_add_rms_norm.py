# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
import ctypes
from collections.abc import Callable
from functools import lru_cache
from importlib.resources import files

import torch


@lru_cache(maxsize=1)
def _launcher() -> Callable[..., None]:
    library = files("xllm_kernel") / "ascendc_opp/xllm_kernel/lib/libtp_add_rms_norm.so"
    launch = ctypes.CDLL(str(library)).launch
    launch.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_uint32] * 3 + [ctypes.c_float] * 1
    launch.restype = None
    return launch


def tp_add_rms_norm(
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
        or partials.ndim != 2
        or partials.shape[1] != hidden_size
    ):
        raise ValueError("Invalid TP RMSNorm layout")
    if token_count and (not partials.shape[0] or partials.shape[0] % token_count or partials.numel() >= 2**32):
        raise ValueError("Expected complete rank-major partials")
    out, updated = torch.empty_like(residual), torch.empty_like(residual)
    if token_count:
        with torch.npu.device(residual.device):
            _launcher()(
                torch.npu.current_stream().npu_stream,
                partials.data_ptr(),
                residual.data_ptr(),
                weight.data_ptr(),
                out.data_ptr(),
                updated.data_ptr(),
                token_count,
                hidden_size,
                partials.shape[0] // token_count,
                eps,
            )
    return out, updated
