#include "src/models/ling32_air/ling_mtp_backend.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace gufo::models::ling32_air {

LingMtpDraftBackend::LingMtpDraftBackend(LingGpuModel* model,
                                         std::uint32_t max_draft_tokens,
                                         std::uint32_t session,
                                         bool allow_wide_lookup)
    : model_(model),
      max_draft_tokens_(max_draft_tokens),
      allow_wide_lookup_(allow_wide_lookup),
      neural_width_(1),
      session_(session),
      target_hidden_(model != nullptr ? model->config().hidden_size : 0, 0.0F) {
}

bool LingMtpDraftBackend::EmitMtpRowsKv(
    std::span<const sampling::TokenId> tokens,
    std::span<const float> hidden_rows, std::uint32_t start_pos) {
  if (tokens.empty()) {
    return true;
  }
  const std::size_t hidden = target_hidden_.size();
  if (hidden_rows.size() != tokens.size() * hidden) {
    last_error_ = "Ling MTP row batch hidden shape is invalid";
    return false;
  }
  try {
    const std::size_t chunk =
        std::max<std::uint32_t>(1, model_->MaxChunkRows());
    for (std::size_t offset = 0; offset < tokens.size(); offset += chunk) {
      const std::size_t rows = std::min(chunk, tokens.size() - offset);
      model_->MtpForwardRowsKv(
          tokens.subspan(offset, rows),
          hidden_rows.subspan(offset * hidden, rows * hidden),
          start_pos + static_cast<std::uint32_t>(offset), session_);
    }
    return true;
  } catch (const std::exception& ex) {
    last_error_ = ex.what();
    return false;
  }
}

bool LingMtpDraftBackend::FlushPending() {
  if (pending_tokens_.empty()) {
    return true;
  }
  if (!EmitMtpRowsKv(pending_tokens_, pending_hidden_rows_,
                     mtp_valid_position_)) {
    return false;
  }
  mtp_valid_position_ += static_cast<std::uint32_t>(pending_tokens_.size());
  pending_tokens_.clear();
  pending_hidden_rows_.clear();
  return true;
}

bool LingMtpDraftBackend::PrimeTargetContext(
    const speculative::DraftTargetContext& context) {
  Reset();
  if (model_ == nullptr || context.prompt_tokens.empty() ||
      context.hidden_size != target_hidden_.size() ||
      context.prompt_hidden_states.size() !=
          context.prompt_tokens.size() * context.hidden_size) {
    last_error_ = "Ling MTP prompt hidden-state shape is invalid";
    return false;
  }
  const std::size_t hidden = target_hidden_.size();
  try {
    const std::size_t count = context.prompt_tokens.size();
    std::vector<float> hidden_rows(count * hidden, 0.0F);
    if (count > 1) {
      std::memcpy(hidden_rows.data() + hidden,
                  context.prompt_hidden_states.data(),
                  (count - 1) * hidden * sizeof(float));
    }
    if (!EmitMtpRowsKv(context.prompt_tokens, hidden_rows, 0)) {
      throw std::runtime_error(last_error_);
    }
    const float* last =
        context.prompt_hidden_states.data() + (count - 1) * hidden;
    std::copy_n(last, hidden, target_hidden_.begin());
    next_position_ = static_cast<std::uint32_t>(count);
    mtp_valid_position_ = next_position_;
    primed_ = true;
    return true;
  } catch (const std::exception& ex) {
    last_error_ = ex.what();
    Reset();
    return false;
  }
}

bool LingMtpDraftBackend::AppendTargetContext(
    const speculative::DraftTargetContext& context, std::uint32_t position) {
  if (!primed_ || proposal_active_ || position != next_position_ ||
      context.hidden_size != target_hidden_.size() ||
      context.prompt_hidden_states.size() !=
          context.prompt_tokens.size() * context.hidden_size) {
    last_error_ = "Ling MTP append context is invalid";
    return false;
  }
  const std::size_t hidden = target_hidden_.size();
  const bool lazy = neural_backoff_ != 0 || !pending_tokens_.empty();
  const std::size_t chunk =
      std::max<std::uint32_t>(1, model_ ? model_->MaxChunkRows() : 1);
  try {
    const float* previous = target_hidden_.data();
    for (std::size_t row = 0; row < context.prompt_tokens.size(); ++row) {
      const float* next_hidden =
          context.prompt_hidden_states.data() + row * hidden;
      const std::uint32_t pos = position + static_cast<std::uint32_t>(row);
      if (lazy) {
        pending_tokens_.push_back(context.prompt_tokens[row]);
        pending_hidden_rows_.insert(pending_hidden_rows_.end(), previous,
                                    previous + hidden);
        if (pending_tokens_.size() >= chunk && !FlushPending()) {
          return false;
        }
      } else {
        model_->MtpForward(context.prompt_tokens[row],
                           std::span<const float>(previous, hidden), pos,
                           nullptr, nullptr, session_);
      }
      std::copy_n(next_hidden, hidden, target_hidden_.begin());
      previous = next_hidden;
      ++next_position_;
      if (!lazy) {
        mtp_valid_position_ = next_position_;
      }
    }
    return true;
  } catch (const std::exception& ex) {
    last_error_ = ex.what();
    return false;
  }
}

speculative::DraftProposal LingMtpDraftBackend::Propose(
    std::span<const sampling::TokenId> prompt_tokens, std::uint32_t current_pos,
    std::uint32_t max_tokens) {
  if (!primed_ || prompt_tokens.empty() || proposal_active_) {
    throw std::logic_error("Ling MTP draft backend is not ready");
  }
  if (current_pos != next_position_) {
    throw std::logic_error("Ling MTP draft position is inconsistent");
  }
  lookup_proposal_ = false;
  speculative::DraftProposal proposal;
  proposal.start_pos = current_pos;
  if (allow_wide_lookup_ &&
      prompt_tokens.size() == static_cast<std::size_t>(current_pos) + 1) {
    proposal.tokens =
        lookup_.Propose(prompt_tokens, max_tokens, model_->config().vocab_size);
    if (!proposal.tokens.empty()) {
      proposal.from_lookup = true;
      proposed_tokens_ = proposal.tokens;
      proposal_checkpoint_ = current_pos;
      proposal_input_ = prompt_tokens.back();
      proposal_target_hidden_ = target_hidden_;
      committed_target_hidden_.clear();
      lookup_proposal_ = true;
      proposal_active_ = true;
      return proposal;
    }
  }
  // Adaptive neural backoff. Lookup already ran above and stays eligible;
  // when recent neural proposals accept too few tokens, emit an empty
  // proposal so the verifier takes its existing target-only step. A periodic
  // probe re-enables drafting if acceptance improves.
  if (neural_backoff_ != 0) {
    --neural_backoff_;
    if (neural_backoff_ == 0) {
      neural_window_accepted_ = 0;
      neural_window_drafted_ = 0;
      neural_window_steps_ = 0;
      neural_probe_ = true;
    }
    return proposal;
  }
  std::uint32_t count = std::min<std::uint32_t>(max_tokens, neural_width_);
  if (neural_probe_) {
    count = std::min<std::uint32_t>(count, 1U);
  }
  if (count == 0) {
    return proposal;
  }
  if (!pending_tokens_.empty() && !FlushPending()) {
    throw std::runtime_error("Ling MTP lazy catch-up failed: " + last_error_);
  }
  proposal_checkpoint_ = current_pos;
  proposal_input_ = prompt_tokens.back();
  proposal_target_hidden_ = target_hidden_;
  committed_target_hidden_.clear();
  proposed_tokens_.resize(count);
  model_->MtpGreedy(proposal_input_, target_hidden_, proposal_checkpoint_,
                    proposed_tokens_, session_);
  proposal.tokens = proposed_tokens_;
  proposal_active_ = true;
  return proposal;
}

void LingMtpDraftBackend::UpdateTargetHidden(std::span<const float> hidden) {
  if (hidden.size() != target_hidden_.size()) {
    throw std::invalid_argument("Ling MTP target hidden shape is invalid");
  }
  if (proposal_active_) {
    committed_target_hidden_.insert(committed_target_hidden_.end(),
                                    hidden.begin(), hidden.end());
  }
  std::copy(hidden.begin(), hidden.end(), target_hidden_.begin());
}

void LingMtpDraftBackend::BeginRequest() noexcept {
  lookup_.Reset();
  lookup_proposal_ = false;
  neural_window_accepted_ = 0;
  neural_window_drafted_ = 0;
  neural_window_steps_ = 0;
  neural_backoff_ = 0;
  neural_backoff_span_ = kNeuralBackoffBase;
  neural_width_ = 1;
  neural_good_windows_ = 0;
  neural_probe_ = false;
}

void LingMtpDraftBackend::AcceptFeedback(
    std::span<const sampling::TokenId> accepted,
    sampling::TokenId correction_token) {
  (void)correction_token;
  if (!proposal_active_ || accepted.size() > proposed_tokens_.size()) {
    throw std::logic_error("Ling MTP feedback is invalid");
  }
  const std::size_t hidden = target_hidden_.size();
  if (committed_target_hidden_.size() != (accepted.size() + 1) * hidden) {
    throw std::logic_error("Ling MTP feedback requires committed target rows");
  }
  if (lookup_proposal_) {
    lookup_.Observe(proposed_tokens_.size(), accepted.size());
  } else {
    // Track neural MTP acceptance over a short window without any GPU sync.
    neural_window_accepted_ += static_cast<std::uint32_t>(accepted.size());
    neural_window_drafted_ +=
        static_cast<std::uint32_t>(proposed_tokens_.size());
    const std::uint32_t steps_needed = neural_probe_ ? 1U : kNeuralWindowSteps;
    if (++neural_window_steps_ >= steps_needed) {
      const float rate = neural_window_drafted_ == 0
                             ? 0.0F
                             : static_cast<float>(neural_window_accepted_) /
                                   static_cast<float>(neural_window_drafted_);
      const bool very_deep = proposal_checkpoint_ >= 16384;
      const bool deep = proposal_checkpoint_ >= 8192;
      const std::uint32_t base = very_deep ? 8 * kNeuralBackoffBase
                                 : deep    ? 4 * kNeuralBackoffBase
                                           : 2 * kNeuralBackoffBase;
      const std::uint32_t max_span = 4 * base;
      if (neural_probe_) {
        neural_probe_ = false;
        neural_width_ = 1;
        neural_good_windows_ = 0;
        if (rate < kNeuralKeepAcceptance) {
          const std::uint32_t span = std::max(neural_backoff_span_, base);
          neural_backoff_ = span;
          neural_backoff_span_ = std::min(2 * span, max_span);
        } else {
          neural_backoff_span_ = base;
        }
      } else if (rate < kNeuralLowAcceptance) {
        const std::uint32_t span = std::max(neural_backoff_span_, base);
        neural_backoff_ = span;
        neural_backoff_span_ = std::min(2 * span, max_span);
        neural_width_ = 1;
        neural_good_windows_ = 0;
      } else if (rate >= kNeuralKeepAcceptance) {
        neural_backoff_span_ = base;
        ++neural_good_windows_;
        if (neural_width_ < max_draft_tokens_ && neural_good_windows_ >= 4) {
          neural_width_ =
              std::min<std::uint32_t>(2 * neural_width_, max_draft_tokens_);
          neural_good_windows_ = 0;
        }
      }
      neural_window_accepted_ = 0;
      neural_window_drafted_ = 0;
      neural_window_steps_ = 0;
    }
  }
  // Repair / catch up the MTP KV rows overwritten by the tentative chain.
  // Any lazy rows buffered during neural backoff are contiguous with the
  // anchor and accepted rows, so one batched pass catches all of them up.
  const auto pending_rows = pending_tokens_.size();
  const auto total_rows = pending_rows + 1 + accepted.size();
  pending_tokens_.reserve(total_rows);
  pending_hidden_rows_.reserve(total_rows * hidden);
  pending_tokens_.push_back(proposal_input_);
  pending_tokens_.insert(pending_tokens_.end(), accepted.begin(),
                         accepted.end());
  // Pair each accepted token with the preceding target hidden. The last
  // committed hidden belongs to the next input, not this repair batch.
  pending_hidden_rows_.insert(pending_hidden_rows_.end(),
                              proposal_target_hidden_.begin(),
                              proposal_target_hidden_.end());
  pending_hidden_rows_.insert(pending_hidden_rows_.end(),
                              committed_target_hidden_.begin(),
                              committed_target_hidden_.end() - hidden);
  if (!FlushPending()) {
    pending_tokens_.resize(pending_rows);
    pending_hidden_rows_.resize(pending_rows * hidden);
    throw std::runtime_error("Ling MTP catch-up failed: " + last_error_);
  }
  next_position_ = mtp_valid_position_;
  proposal_active_ = false;
  lookup_proposal_ = false;
  proposed_tokens_.clear();
  proposal_target_hidden_.clear();
  committed_target_hidden_.clear();
}

std::span<const float> LingMtpDraftBackend::Frontier(
    std::uint32_t position) const {
  if (!primed_ || proposal_active_ || position != next_position_) {
    throw std::logic_error("Ling draft frontier is not committed");
  }
  return target_hidden_;
}

void LingMtpDraftBackend::RestoreFrontier(std::uint32_t position,
                                          std::span<const float> hidden) {
  if (position == 0 || hidden.size() != target_hidden_.size()) {
    throw std::invalid_argument("invalid Ling draft frontier");
  }
  // Reset() would erase the KV rows that the adapter just installed.
  proposal_target_hidden_.clear();
  committed_target_hidden_.clear();
  proposed_tokens_.clear();
  proposal_active_ = false;
  last_error_.clear();
  BeginRequest();
  pending_tokens_.clear();
  pending_hidden_rows_.clear();
  std::copy(hidden.begin(), hidden.end(), target_hidden_.begin());
  next_position_ = position;
  mtp_valid_position_ = position;
  primed_ = true;
}

void LingMtpDraftBackend::Reset() noexcept {
  if (model_ != nullptr) {
    model_->ResetMtp(session_);
  }
  BeginRequest();
  std::fill(target_hidden_.begin(), target_hidden_.end(), 0.0F);
  proposal_target_hidden_.clear();
  committed_target_hidden_.clear();
  proposed_tokens_.clear();
  pending_tokens_.clear();
  pending_hidden_rows_.clear();
  proposal_input_ = 0;
  proposal_checkpoint_ = 0;
  next_position_ = 0;
  mtp_valid_position_ = 0;
  primed_ = false;
  proposal_active_ = false;
  last_error_.clear();
}

}  // namespace gufo::models::ling32_air
