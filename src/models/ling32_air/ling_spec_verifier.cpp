#include "src/models/ling32_air/ling_spec_verifier.hpp"

#if defined(ENGINE_ENABLE_HIP)

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::ling32_air {
namespace {

using speculative::DraftTargetContext;
using speculative::ISpeculativeTargetExecutor;
using speculative::SampledVerificationResult;
using speculative::TargetVerificationBatch;
using speculative::TargetVerificationItem;
using speculative::VerificationChunkResult;

constexpr sampling::TokenId kEosToken = 156892;
constexpr sampling::TokenId kEosTokenAlt = 156895;

std::uint32_t Argmax(std::span<const float> logits) {
  if (logits.empty()) {
    throw std::runtime_error("Ling speculative target produced empty logits");
  }
  std::uint32_t best = 0;
  for (std::uint32_t i = 1; i < logits.size(); ++i) {
    if (logits[i] > logits[best]) {
      best = i;
    }
  }
  return best;
}

/// `ISpeculativeTargetExecutor` over the Ling GPU model. Prompt prefill and
/// verification chunks are forwarded in a single batched pass through
/// `LingGpuModel::ForwardRows`, while `SaveState`/`RestoreState` provide the
/// transactional rollback the verifier needs for a batched chunk (KDA
/// snapshot + MLA KV suffix truncation).
class LingSpeculativeTarget final : public ISpeculativeTargetExecutor {
public:
  explicit LingSpeculativeTarget(LingGpuModel& model, std::uint32_t session = 0)
      : model_(model), session_(session) {}

  void Reset() noexcept override {
    ClearVerification();
    last_logits_.clear();
    last_hidden_.clear();
    prompt_hidden_states_.clear();
    try {
      model_.Reset(session_);
      model_.ResetMtp(session_);
    } catch (...) {
    }
  }

  sampling::TokenId ForwardPromptBatch(
      std::span<const sampling::TokenId> prompt_tokens) override {
    if (prompt_tokens.empty()) {
      throw std::invalid_argument("empty Ling speculative prompt");
    }
    ClearVerification();
    // One batched pass over the whole prompt: last-row logits for the
    // frontier, flattened hidden rows so the final hidden can be retained.
    model_.ForwardRows(prompt_tokens, next_prompt_pos_, &last_logits_,
                       &rows_hidden_, /*all_logits=*/false, session_,
                       /*record=*/false, /*argmax=*/nullptr,
                       LingForwardPhase::kPrefill);
    next_prompt_pos_ = 0;
    UpdateLastHidden(rows_hidden_, prompt_tokens.size());
    return Argmax(last_logits_);
  }

  sampling::TokenId ForwardPromptSuffix(
      std::span<const sampling::TokenId> tokens, std::uint32_t position,
      bool compute_logits) override {
    if (tokens.empty() && position != 0) {
      throw std::invalid_argument("empty Ling prompt suffix");
    }
    ClearVerification();
    // Each suffix call publishes only its own rows: Prime/ExtendPrompt read
    // GetPromptHiddenStates() for exactly the tokens they just forwarded.
    prompt_hidden_states_.clear();
    if (!tokens.empty()) {
      std::vector<float>* hidden_out =
          capture_prompt_hidden_ ? &prompt_hidden_states_ : &rows_hidden_;
      model_.ForwardRows(tokens, position,
                         compute_logits ? &last_logits_ : nullptr, hidden_out,
                         /*all_logits=*/false, session_, /*record=*/false,
                         /*argmax=*/nullptr, LingForwardPhase::kPrefill);
      UpdateLastHidden(*hidden_out, tokens.size());
    }
    if (!compute_logits) {
      last_logits_.clear();
      return 0;
    }
    return Argmax(last_logits_);
  }

  sampling::TokenId ForwardToken(sampling::TokenId token_id, std::uint32_t pos,
                                 bool compute_logits) override {
    ClearVerification();
    if (compute_logits) {
      model_.ForwardTokenWithHidden(token_id, pos, &last_logits_, &last_hidden_,
                                    session_);
      return Argmax(last_logits_);
    }
    last_logits_.clear();
    model_.ForwardTokenWithHidden(token_id, pos, nullptr, &last_hidden_,
                                  session_);
    return 0;
  }

  void SaveState(std::uint32_t valid_context) override {
    model_.SaveState(valid_context, session_);
  }

  void RestoreState() override { model_.RestoreState(session_, true); }

  void SetPromptHiddenCapture(
      bool enabled, std::span<const std::uint32_t> target_layer_ids) override {
    (void)target_layer_ids;  // Ling publishes the final layer only.
    capture_prompt_hidden_ = enabled;
  }

  std::span<const float> GetPromptHiddenStates() const noexcept override {
    return prompt_hidden_states_;
  }

  std::span<const float> CopyLastHidden() override { return last_hidden_; }

  std::span<const float> CopyLastLogits() override {
    // A retained row lookup can change the download cache, not the frontier.
    if (device_rows_ != 0) {
      DownloadVerificationRow(device_rows_ - 1);
    }
    return last_logits_;
  }

  std::span<const float> CopyVerificationLogits(std::size_t row) override {
    if (verification_logits_.empty()) {
      DownloadVerificationRow(row);
      return last_logits_;
    }
    const std::size_t vocab = model_.config().vocab_size;
    if (!vocab || row >= verification_logits_.size() / vocab) {
      throw std::out_of_range("Ling verification logit row out of range");
    }
    return std::span<const float>(verification_logits_)
        .subspan(row * vocab, vocab);
  }

  VerificationChunkResult ForwardVerificationChunk(
      std::span<const sampling::TokenId> candidate_tokens,
      std::uint32_t start_pos, bool capture_hidden,
      bool capture_logits) override {
    ClearVerification();
    VerificationChunkResult result;
    if (candidate_tokens.empty()) {
      return result;
    }
    const std::size_t rows = candidate_tokens.size();
    const std::size_t vocab_size = model_.config().vocab_size;
    if (!capture_logits && rows <= model_.MaxChunkRows()) {
      // Strictly greedy verification needs only the per-row argmax: keep the
      // logits on device and avoid copying rows * vocabulary floats to host.
      model_.ForwardRows(candidate_tokens, start_pos, nullptr,
                         capture_hidden ? &verification_hidden_ : nullptr,
                         /*all_logits=*/false, session_,
                         /*record=*/capture_hidden, &result.predictions);
      if (result.predictions.size() != rows) {
        throw std::runtime_error("Ling verification argmax rows are malformed");
      }
      device_rows_ = rows;
      // A mismatch guarantees rollback: row i predicts input i+1. Don't
      // download the rejected tail's vocabulary. The core selects the actual
      // frontier (including early stops) before MTP reuses the device slot.
      if (std::equal(candidate_tokens.begin() + 1, candidate_tokens.end(),
                     result.predictions.begin())) {
        DownloadVerificationRow(rows - 1);
      }
    } else {
      // Every row's argmax is required, so request the flattened logits and
      // derive predictions on the host. Multi-chunk rollback also needs them.
      auto* logits_out = &verification_logits_;
      model_.ForwardRows(candidate_tokens, start_pos, logits_out,
                         capture_hidden ? &verification_hidden_ : nullptr,
                         /*all_logits=*/true, session_,
                         /*record=*/capture_hidden);
      const std::size_t vocab = logits_out->size() / rows;
      if (vocab == 0 || logits_out->size() != rows * vocab ||
          vocab != vocab_size) {
        throw std::runtime_error("Ling verification logit rows are malformed");
      }
      result.predictions.reserve(rows);
      for (std::size_t row = 0; row < rows; ++row) {
        result.predictions.push_back(Argmax(
            std::span<const float>(logits_out->data() + row * vocab, vocab)));
      }
      // The chunk's final row remains the "last logits" frontier.
      last_logits_.assign(logits_out->end() - vocab, logits_out->end());
      if (capture_logits) {
        result.vocab_size = vocab;
        result.logits = verification_logits_;
      }
    }
    if (capture_hidden) {
      const std::size_t width = model_.config().hidden_size;
      if (verification_hidden_.size() != rows * width) {
        throw std::runtime_error(
            "Ling verification hidden-state rows are malformed");
      }
      result.hidden_width = width;
      result.hidden_states = verification_hidden_;
      last_hidden_.assign(verification_hidden_.end() - width,
                          verification_hidden_.end());
    } else {
      last_hidden_.clear();
    }
    return result;
  }

  void CommitVerificationChunk(
      std::span<const sampling::TokenId> committed_tokens,
      std::uint32_t start_pos) override {
    if (committed_tokens.empty()) {
      return;
    }
    if (model_.CommitRecordedPrefix(committed_tokens, start_pos, session_)) {
      const auto row = committed_tokens.size() - 1;
      const auto width = model_.config().hidden_size;
      if (verification_logits_.empty()) {
        DownloadVerificationRow(row);
      } else {
        const auto logits = CopyVerificationLogits(row);
        last_logits_.assign(logits.begin(), logits.end());
      }
      // Only chunks with captured hidden states are recorded for replay.
      if (verification_hidden_.size() < (row + 1) * width) {
        throw std::runtime_error("Ling verification hidden rows are truncated");
      }
      last_hidden_.assign(verification_hidden_.data() + row * width,
                          verification_hidden_.data() + (row + 1) * width);
    } else {
      model_.ForwardRows(committed_tokens, start_pos, &last_logits_,
                         &rows_hidden_, /*all_logits=*/false, session_);
      UpdateLastHidden(rows_hidden_, committed_tokens.size());
    }
    ClearVerification();
  }

  void FinishVerification() override {}

  sampling::TokenId GetEosTokenId() const noexcept override {
    return kEosToken;
  }

  bool IsStopToken(sampling::TokenId token) const noexcept override {
    return token == kEosToken || token == kEosTokenAlt;
  }

  std::size_t VocabularySize() const noexcept override {
    return model_.config().vocab_size;
  }

  std::string_view DecodeToken(
      sampling::TokenId token_id) const noexcept override {
    (void)token_id;
    return {};
  }

private:
  LingGpuModel& model_;
  std::uint32_t session_{0};
  std::vector<float> last_logits_;
  std::vector<float> last_hidden_;
  std::vector<float> prompt_hidden_states_;
  std::vector<float> verification_logits_;
  std::vector<float> verification_hidden_;
  std::vector<float> rows_hidden_;
  std::size_t device_rows_{0};
  std::optional<std::size_t> downloaded_row_;
  bool capture_prompt_hidden_{false};
  std::uint32_t next_prompt_pos_{0};

  void ClearVerification() noexcept {
    verification_logits_.clear();
    verification_hidden_.clear();
    device_rows_ = 0;
    downloaded_row_.reset();
  }

  // Retained frontier requests and rollback can ask for the same greedy row.
  void DownloadVerificationRow(std::size_t row) {
    if (row >= device_rows_) {
      throw std::out_of_range("Ling verification logit row out of range");
    }
    if (downloaded_row_ != row) {
      model_.CopyVerificationLogitsRow(static_cast<std::uint32_t>(row),
                                       &last_logits_, session_);
      downloaded_row_ = row;
    }
  }

  /// Copies the final hidden row of a flattened `rows`-row batch into
  /// `last_hidden_`, preserving the single-token forward contract that
  /// `CopyLastHidden` exposes.
  void UpdateLastHidden(std::span<const float> rows_hidden, std::size_t rows) {
    if (rows == 0) {
      return;
    }
    const std::size_t width = model_.config().hidden_size;
    if (rows_hidden.size() != rows * width) {
      throw std::runtime_error("Ling batch hidden-state rows are malformed");
    }
    last_hidden_.assign(rows_hidden.end() - width, rows_hidden.end());
  }
};

}  // namespace

std::unique_ptr<speculative::SpeculativeVerifier> CreateLingSpeculativeVerifier(
    LingGpuModel& target, std::unique_ptr<speculative::IDraftBackend> draft,
    speculative::SpeculativeOptions options, std::uint32_t session) {
  return std::make_unique<speculative::SpeculativeVerifier>(
      std::make_unique<LingSpeculativeTarget>(target, session),
      std::move(draft), options);
}

std::unique_ptr<speculative::SpeculativeVerifier> CreateLingSpeculativeVerifier(
    LingGpuModel& target, speculative::IDraftBackend& draft,
    speculative::SpeculativeOptions options, std::uint32_t session) {
  return std::make_unique<speculative::SpeculativeVerifier>(
      std::make_unique<LingSpeculativeTarget>(target, session), draft, options);
}

}  // namespace gufo::models::ling32_air

#endif  // defined(ENGINE_ENABLE_HIP)
