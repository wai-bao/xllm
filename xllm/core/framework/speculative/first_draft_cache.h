/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/framework/model/mtp_topk_state.h"
#include "core/framework/speculative/eagle_draft_input.h"

namespace xllm {

class FirstDraftCache final {
 public:
  struct Proposal {
    EagleDraftInput input_;
    MtpTopkStatePtr topk_;
    torch::Tensor logits_;
  };

  void write(const std::vector<int32_t>& embedding_ids,
             const std::vector<std::string>& request_ids,
             Proposal draft,
             const torch::Tensor& logits_indices,
             std::span<const size_t> failed_sequence_indices);
  Proposal take(std::span<const int32_t> embedding_ids,
                std::span<const std::string> request_ids,
                const EagleDraftInput& transferred_input,
                std::span<const int32_t> transferred_indices,
                const torch::Device& device,
                bool keep_logits);

 private:
  struct CachedDraft {
    std::string request_id_;
    size_t batch_index_;
    std::shared_ptr<const Proposal> batch_;
  };

  void index_latest_batch();

  std::unordered_map<int32_t, CachedDraft> first_drafts_;
  Proposal latest_draft_;
  std::weak_ptr<const Proposal> indexed_draft_;
  std::vector<int32_t> latest_draft_ids_;
  std::vector<std::string> latest_request_ids_;
};

}  // namespace xllm
