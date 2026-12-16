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

import torch
import torch_npu

E8M0 = getattr(torch_npu, "float8_e8m0fnu", None)


def dynamic_mx_quant(
    value: torch.Tensor,
    *,
    scale_alg: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    quantized, scale = torch_npu.npu_dynamic_mx_quant(
        value, dst_type=torch.float8_e4m3fn, scale_alg=scale_alg, round_mode="rint"
    )
    return quantized, scale.view(torch.uint8)


def quant_matmul_mx(
    x_quant: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    x_scale: torch.Tensor,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    return torch_npu.npu_quant_matmul(
        x_quant,
        weight,
        scale,
        scale_dtype=E8M0,
        pertoken_scale=x_scale,
        pertoken_scale_dtype=E8M0,
        bias=None,
        output_dtype=output_dtype,
        group_sizes=[1, 1, 32],
    )
