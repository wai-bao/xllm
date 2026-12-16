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

"""GLM-5.4 vision encoder and scheduled image/video embeddings."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from xllm.python.models.base import MultimodalEmbeddings
from xllm.python.models.glm5_next_vl import Glm5NextVisionConfig, Glm5NextVisionModel
from xllm.python.models.glm5_4 import Glm54ForCausalLM, _NamedStateDict


class Glm54VLModel(Glm54ForCausalLM):
    accepts_visual_masks = True

    def __init__(self, config: dict, parallel_config: dict, device: torch.device) -> None:
        root = json.loads((Path(config["model_path"]) / "config.json").read_text())
        vision, text = root["vision_config"], root["text_config"]
        if not text["rope_parameters"].get("mrope_section"):
            raise ValueError("GLM-5.4 vision requires mRoPE sections")
        if vision["out_hidden_size"] != text["hidden_size"]:
            raise ValueError("Vision projection must match the language model hidden size")
        super().__init__(config, parallel_config, device)
        cfg = Glm5NextVisionConfig.from_dict(vision, parallel_config)
        cfg.attention_bias = vision["attention_bias"]
        cfg.swiglu_limit = None
        self.vision_model = Glm5NextVisionModel(cfg)
        frequencies = self.vision_model.rotary_pos_emb.inv_freq
        self.vision_model.to(device=device, dtype=torch.bfloat16)
        self.vision_model.rotary_pos_emb.inv_freq = frequencies.to(device=device)

    def encode(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        return self.vision_model(pixel_values.to(dtype=torch.bfloat16), grid_thw)

    def get_input_embeddings(
        self,
        input_ids: torch.Tensor,
        image_embeds: torch.Tensor | None = None,
        video_embeds: torch.Tensor | None = None,
        *,
        image_mask: torch.Tensor | None = None,
        video_mask: torch.Tensor | None = None,
    ) -> MultimodalEmbeddings:
        hidden = self.model.embed_tokens(input_ids.flatten())
        if image_mask is not None and video_mask is not None:
            torch._assert_async(~(image_mask.flatten() & video_mask.flatten()).any(), "Overlapping visual masks")
        for rows, mask in ((image_embeds, image_mask), (video_embeds, video_mask)):
            if mask is None:
                if rows is not None:
                    raise ValueError("Visual embeddings require scheduled masks")
                continue
            mask = mask.flatten()
            if mask.numel() != hidden.shape[0] or mask.dtype != torch.bool:
                raise ValueError("Expected one boolean visual mask entry per token")
            count = rows.shape[0] if rows is not None else 0
            torch._assert_async(mask.sum() == count, "Visual embedding count does not match mask")
            if rows is not None:
                if rows.ndim != 2 or rows.shape[1] != hidden.shape[1]:
                    raise ValueError("Invalid visual embedding width")
                hidden.masked_scatter_(mask[:, None], rows.to(hidden))
        return MultimodalEmbeddings(hidden)

    @torch.no_grad()
    def load_weights(self, state_dicts: list[_NamedStateDict]) -> None:
        self.vision_model.load_weights(state_dicts)
        super().load_weights(state_dicts)
