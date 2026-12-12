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

#include "core/framework/speculative/first_draft_cache.h"

#include <glog/logging.h>

#include <algorithm>
#include <utility>

#include "core/util/tensor_helper.h"

namespace xllm {

void FirstDraftCache::index_latest_batch() {
  if (!latest_draft_.input_.defined()) {
    return;
  }
  auto batch = std::make_shared<Proposal>(std::exchange(latest_draft_, {}));
  indexed_draft_ = batch;
  for (size_t batch_index = 0; batch_index < latest_draft_ids_.size();
       ++batch_index) {
    const int32_t id = latest_draft_ids_[batch_index];
    if (id >= 0) {
      first_drafts_.insert_or_assign(
          id,
          CachedDraft{latest_request_ids_[batch_index], batch_index, batch});
    }
  }
}

void FirstDraftCache::write(const std::vector<int32_t>& embedding_ids,
                            const std::vector<std::string>& request_ids,
                            Proposal draft,
                            const torch::Tensor& logits_indices,
                            std::span<const size_t> failed_sequence_indices) {
  const size_t batch_size = embedding_ids.size();
  CHECK_EQ(draft.input_.draft_token_ids_.numel(), batch_size)
      << "MTP first draft must have one candidate per sampled sequence";
  draft.topk_ =
      MtpTopkState::select_sampled_sequences(draft.topk_, logits_indices);
  index_latest_batch();
  if (!first_drafts_.empty()) {
    for (const int32_t id : embedding_ids) {
      first_drafts_.erase(id);
    }
  }
  if (auto previous = indexed_draft_.lock()) {
    // A retained row must not pin an old batch's storage.
    for (size_t proposal_index = 0; proposal_index < latest_draft_ids_.size();
         ++proposal_index) {
      auto found = first_drafts_.find(latest_draft_ids_[proposal_index]);
      if (found == first_drafts_.end()) {
        continue;
      }
      auto draft_input = previous->input_.select(proposal_index);
      Proposal retained{{draft_input.draft_token_ids_.clone(),
                         draft_input.draft_hidden_states_.clone()},
                        nullptr,
                        {}};
      if (previous->topk_) {
        const auto index = async_h2d_tensor(
            std::vector<int64_t>{static_cast<int64_t>(proposal_index)},
            torch::dtype(/*dtype=*/torch::kLong)
                .device(previous->topk_->device()));
        retained.topk_ = previous->topk_->index_select_rows(index);
      }
      if (previous->logits_.defined()) {
        retained.logits_ =
            previous->logits_.narrow(/*dim=*/0, proposal_index, /*length=*/1)
                .clone();
      }
      found->second.batch_ = std::make_shared<Proposal>(std::move(retained));
      found->second.batch_index_ = 0;
    }
  }
  latest_draft_ = std::move(draft);
  latest_draft_ids_ = embedding_ids;
  latest_request_ids_ = request_ids;
  for (const size_t batch_index : failed_sequence_indices) {
    latest_draft_ids_[batch_index] = -1;
  }
}

FirstDraftCache::Proposal FirstDraftCache::take(
    std::span<const int32_t> embedding_ids,
    std::span<const std::string> request_ids,
    const EagleDraftInput& transferred_input,
    std::span<const int32_t> transferred_indices,
    const torch::Device& device,
    bool keep_logits) {
  if (transferred_indices.empty() && latest_draft_.input_.defined() &&
      std::ranges::equal(embedding_ids, latest_draft_ids_) &&
      std::ranges::equal(request_ids, latest_request_ids_)) {
    auto output = std::exchange(latest_draft_, {});
    output.input_.draft_token_ids_ =
        output.input_.draft_token_ids_.to(/*dtype=*/torch::kInt64);
    if (!keep_logits) {
      output.logits_.reset();
    }
    return output;
  }

  index_latest_batch();
  const size_t batch_size = embedding_ids.size();
  Proposal received;
  if (!transferred_indices.empty()) {
    received.input_ = {transferred_input.draft_token_ids_.to(
                           torch::dtype(/*dtype=*/torch::kInt64).device(device),
                           /*non_blocking=*/true),
                       safe_to(transferred_input.draft_hidden_states_,
                               device,
                               /*non_blocking=*/true)};
    if (transferred_indices.size() == batch_size) {
      for (const int32_t id : embedding_ids) {
        first_drafts_.erase(id);
      }
      return received;
    }
  }

  const Proposal* common_batch = nullptr;
  bool in_order = true;
  std::vector<std::pair<size_t, std::shared_ptr<const Proposal>>> proposals;
  proposals.reserve(batch_size);
  size_t transfer_index = 0;
  for (size_t batch_index = 0; batch_index < batch_size; ++batch_index) {
    const int32_t id = embedding_ids[batch_index];
    if (transfer_index < transferred_indices.size() &&
        static_cast<size_t>(transferred_indices[transfer_index]) ==
            batch_index) {
      proposals.push_back({transfer_index++, {}});
      first_drafts_.erase(id);
      common_batch = nullptr;
      continue;
    }
    auto node = first_drafts_.extract(id);
    CHECK(!node.empty() &&
          node.mapped().request_id_ == request_ids[batch_index])
        << "Missing Eagle draft input for " << request_ids[batch_index];
    auto& cached = node.mapped();
    if (proposals.empty()) {
      common_batch = cached.batch_.get();
    } else if (cached.batch_.get() != common_batch) {
      common_batch = nullptr;
    }
    in_order = in_order && cached.batch_index_ == batch_index;
    proposals.emplace_back(cached.batch_index_, std::move(cached.batch_));
  }

  if (common_batch != nullptr) {
    Proposal output = *common_batch;
    if (!keep_logits) {
      output.logits_.reset();
    }
    auto& draft_input = output.input_;
    if (!in_order || static_cast<int64_t>(batch_size) !=
                         draft_input.draft_token_ids_.size(/*dim=*/0)) {
      std::vector<int64_t> cached_indices;
      cached_indices.reserve(batch_size);
      for (const auto& proposal : proposals) {
        cached_indices.emplace_back(proposal.first);
      }
      const auto index = async_h2d_tensor(
          cached_indices, torch::dtype(/*dtype=*/torch::kInt64).device(device));
      draft_input.draft_token_ids_ =
          draft_input.draft_token_ids_.index_select(/*dim=*/0, index);
      draft_input.draft_hidden_states_ =
          draft_input.draft_hidden_states_.index_select(/*dim=*/0, index);
      if (keep_logits) {
        output.logits_ = output.logits_.index_select(/*dim=*/0, index);
      }
      if (output.topk_) {
        output.topk_ = output.topk_->index_select_rows(index);
      }
    }
    draft_input.draft_token_ids_ =
        draft_input.draft_token_ids_.to(/*dtype=*/torch::kInt64);
    return output;
  }

  std::vector<torch::Tensor> tokens, hidden, logits;
  tokens.reserve(batch_size);
  hidden.reserve(batch_size);
  if (keep_logits) {
    logits.reserve(batch_size);
  }
  for (const auto& [proposal_index, batch] : proposals) {
    const auto& source = batch ? *batch : received;
    auto draft_input = source.input_.select(proposal_index);
    tokens.emplace_back(std::move(draft_input.draft_token_ids_));
    hidden.emplace_back(std::move(draft_input.draft_hidden_states_));
    if (keep_logits) {
      logits.emplace_back(
          source.logits_.narrow(/*dim=*/0, proposal_index, /*length=*/1));
    }
  }
  return {{torch::cat(tokens).to(/*dtype=*/torch::kInt64), torch::cat(hidden)},
          nullptr,
          keep_logits ? torch::cat(logits) : torch::Tensor()};
}

}  // namespace xllm
