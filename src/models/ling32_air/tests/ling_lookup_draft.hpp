#pragma once

#include <cstddef>
#include <cstdint>
#include <gufo/ext/draft_backend.hpp>
#include <span>
#include <stdexcept>
#include <string_view>

#include "src/models/ling32_air/ling_prompt_lookup.hpp"

namespace gufo::models::ling32_air::test {

// Target-only experiment. The request's token sequence is the sole source
// of candidates; there is no MTP frontier or model-owned draft KV to restore.
class LingLookupDraft final : public speculative::IDraftBackend {
public:
  explicit LingLookupDraft(std::uint32_t vocab) : vocab_(vocab) {}

  std::string_view Name() const noexcept override { return "LingLookupDraft"; }
  bool SupportsSampledProposals() const noexcept override { return true; }

  speculative::DraftProposal Propose(std::span<const sampling::TokenId> tokens,
                                     std::uint32_t position,
                                     std::uint32_t limit) override {
    if (pending_ || tokens.size() != std::size_t{position} + 1)
      throw std::logic_error("invalid Ling lookup frontier");
    speculative::DraftProposal p;
    p.start_pos = position;
    p.tokens = lookup_.Propose(tokens, limit, vocab_);
    pending_ = p.tokens.size();
    p.from_lookup = pending_ != 0;
    return p;
  }

  speculative::DraftProposal ProposeSampled(
      std::span<const sampling::TokenId> tokens, std::uint32_t position,
      std::uint32_t limit, float, std::uint64_t*) override {
    // Lookup is deterministic conditional on the preceding tokens. Report
    // its point mass, not the target probability. Only the verifier draws
    // from the target and the residual distribution.
    auto p = Propose(tokens, position, limit);
    if (pending_) {
      p.candidates_per_token = 1;
      p.candidate_ids = p.tokens;
      p.candidate_probabilities.assign(pending_, 1.0F);
    }
    return p;
  }

  void AcceptFeedback(std::span<const sampling::TokenId> accepted,
                      sampling::TokenId) override {
    if (accepted.size() > pending_)
      throw std::logic_error("invalid Ling lookup feedback");
    if (pending_)
      lookup_.Observe(pending_, accepted.size());
    pending_ = 0;
  }

  void Reset() noexcept override {
    pending_ = 0;
    lookup_.Reset();
  }
  void BeginRequest() noexcept override { Reset(); }

private:
  LingPromptLookup lookup_;
  std::uint32_t vocab_;
  std::size_t pending_{0};
};

}  // namespace gufo::models::ling32_air::test
