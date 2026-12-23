#pragma once

#include <cstdint>
#include <gufo/ext/draft_backend.hpp>
#include <span>
#include <string_view>
#include <vector>

#include "src/models/ling32_air/ling_gpu.hpp"
#include "src/models/ling32_air/ling_prompt_lookup.hpp"

namespace gufo::models::ling32_air {

/// MTP draft backend over the Ling GPU model (`blk.42` MLA+MoE layer with the
/// shared lm_head). The backend owns the MTP cache commit/repair bookkeeping:
/// prompt priming pairs token p with target hidden p-1; accepted draft rows
/// are repaired from the target hidden rows supplied by the verifier.
class LingMtpDraftBackend final : public speculative::IDraftBackend {
public:
  /// `model` must outlive the backend; its MTP KV slot is owned by the backend.
  /// `session` selects the model's independent recurrent/KV state slot.
  explicit LingMtpDraftBackend(LingGpuModel* model,
                               std::uint32_t max_draft_tokens = 4,
                               std::uint32_t session = 0,
                               bool allow_wide_lookup = true);

  [[nodiscard]] std::string_view Name() const noexcept override {
    return "LingMtpGpuDraftBackend";
  }
  [[nodiscard]] bool RequiresTargetHiddenStates() const noexcept override {
    return true;
  }
  [[nodiscard]] bool PrimeTargetContext(
      const speculative::DraftTargetContext& context) override;
  [[nodiscard]] bool AppendTargetContext(
      const speculative::DraftTargetContext& context,
      std::uint32_t position) override;
  [[nodiscard]] speculative::DraftProposal Propose(
      std::span<const sampling::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens) override;
  void UpdateTargetHidden(std::span<const float> hidden) override;
  void BeginRequest() noexcept override;
  void AcceptFeedback(std::span<const sampling::TokenId> accepted,
                      sampling::TokenId correction_token) override;
  void Reset() noexcept override;
  /// The matching draft KV range is transferred by the component adapter.
  std::span<const float> Frontier(std::uint32_t position) const;
  void RestoreFrontier(std::uint32_t position, std::span<const float> hidden);
  /// Catches up MTP KV rows buffered while lazy backoff skipped them.
  [[nodiscard]] bool FlushPending();

  [[nodiscard]] const std::string& LastError() const noexcept {
    return last_error_;
  }
  [[nodiscard]] bool Primed() const noexcept { return primed_; }

private:
  [[nodiscard]] bool EmitMtpRowsKv(std::span<const sampling::TokenId> tokens,
                                   std::span<const float> hidden_rows,
                                   std::uint32_t start_pos);

  LingGpuModel* model_;
  std::uint32_t max_draft_tokens_;
  bool allow_wide_lookup_{true};
  LingPromptLookup lookup_;
  // Adaptive neural MTP backoff: keep lookup copies always eligible while
  // skipping neural drafting when recent proposals accept too few tokens.
  std::uint32_t neural_window_accepted_{0};
  std::uint32_t neural_window_drafted_{0};
  std::uint32_t neural_window_steps_{0};
  std::uint32_t neural_backoff_{0};
  std::uint32_t neural_backoff_span_{kNeuralBackoffBase};
  std::uint32_t neural_width_{4};
  std::uint32_t neural_good_windows_{0};
  bool neural_probe_{false};
  bool lookup_proposal_{false};
  static constexpr std::uint32_t kNeuralWindowSteps = 2;
  static constexpr std::uint32_t kNeuralBackoffBase = 32;
  static constexpr std::uint32_t kNeuralBackoffMax = 128;
  static constexpr float kNeuralLowAcceptance = 0.90F;
  static constexpr float kNeuralKeepAcceptance = 0.95F;
  std::uint32_t session_{0};
  std::vector<float> target_hidden_;
  std::vector<float> proposal_target_hidden_;
  std::vector<float> committed_target_hidden_;
  std::vector<sampling::TokenId> proposed_tokens_;
  sampling::TokenId proposal_input_{0};
  std::uint32_t proposal_checkpoint_{0};
  std::uint32_t next_position_{0};
  std::uint32_t mtp_valid_position_{0};
  std::vector<sampling::TokenId> pending_tokens_;
  std::vector<float> pending_hidden_rows_;
  bool primed_{false};
  bool proposal_active_{false};
  std::string last_error_;
};

}  // namespace gufo::models::ling32_air
