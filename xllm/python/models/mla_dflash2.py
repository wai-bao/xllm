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

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from xllm.python.layers.rotary_embedding import gather_half_rope_cos_sin
from xllm.python.models.glm5_dspark import Glm5DSparkAttention, Glm5DSparkConfig, MLADraftContext
from xllm.python.models.qwen3_dflash2 import (
    DFlash2Qwen3Config,
    DFlash2Qwen3DecoderLayer,
    DFlash2Qwen3ForCausalLM,
    DFlash2Qwen3Model,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from xllm.python.models.qwen3 import DecoderAttention
    from xllm.python.models.qwen3_dflash import DFlashQwen3Config


@dataclass
class DFlash2MLAConfig(DFlash2Qwen3Config):
    mla: Glm5DSparkConfig = field(init=False)

    @classmethod
    def from_dict(cls, d: dict[str, Any], parallel_config: dict[str, Any]) -> DFlash2MLAConfig:
        cfg = super().from_dict(d, parallel_config)
        cfg.mla = Glm5DSparkConfig.from_dict(d, parallel_config)
        nested: dict[str, Any] = d.get("dflash_config") or {}
        cfg.mla.causal = nested.get("causal", d.get("causal", True))
        cfg.mla.validate_mla()
        cfg.head_dim = cfg.mla.qk_rope_head_dim
        return cfg


def build_mla_attention(cfg: DFlash2MLAConfig, layer_id: int, device: torch.device) -> Glm5DSparkAttention:
    attention = Glm5DSparkAttention(cfg.mla, layer_id, device)
    attention.sliding_window = cfg.sliding_window
    return attention


class DFlash2MLADecoderLayer(DFlash2Qwen3DecoderLayer):
    build_attention: ClassVar[Callable[..., DecoderAttention]] = staticmethod(build_mla_attention)

    def attend(
        self,
        positions: torch.Tensor,
        hidden: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        mrope_section: list[int] | None,
    ) -> torch.Tensor:
        return self.self_attn(hidden, cos, sin)


class DFlash2MLAModel(MLADraftContext, DFlash2Qwen3Model):
    decoder_layer_type: ClassVar[type[DFlash2Qwen3DecoderLayer]] = DFlash2MLADecoderLayer
    gather_rope = staticmethod(gather_half_rope_cos_sin)

    def _build_context_kv_buffers(self) -> None:
        pass

    def project_hidden(self, target_hidden: torch.Tensor) -> torch.Tensor:
        hidden: torch.Tensor = self.hidden_norm(self.fc(target_hidden))
        return hidden


class DFlash2MLAForCausalLM(DFlash2Qwen3ForCausalLM):
    config_cls: ClassVar[type[DFlashQwen3Config]] = DFlash2MLAConfig
    model_cls: ClassVar[type[DFlash2Qwen3Model]] = DFlash2MLAModel
