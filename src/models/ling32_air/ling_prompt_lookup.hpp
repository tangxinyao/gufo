#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/prompt_lookup.hpp>
#include <span>
#include <vector>

namespace gufo::models::ling32_air {

// Greedy-only policy. All copies, including overlapping repeats, still go
// through target verification. An empty copy leaves the neural path eligible.
class LingPromptLookup {
public:
  void Reset() noexcept {
    index_.Clear();
    rows_ = kBaseRows;
    streak_ = 0;
    failures_ = 0;
    skip_ = 0;
    strict_until_ = 0;
  }

  // history includes the current anchor but the index never does.
  [[nodiscard]] std::vector<std::uint32_t> Propose(
      std::span<const std::uint32_t> history, std::size_t limit,
      std::uint32_t vocab) {
    if (history.empty() || !index_.Step(history.size() - 1) || limit == 0)
      return {};
    if (skip_ != 0) {
      --skip_;
      return {};
    }
    // Short answers cannot reach even the first copy gate. Avoid indexing
    // a potentially long prompt until there is a suffix worth looking up.
    const auto request_start = index_.Save().request_start;
    if (history.size() <= request_start)
      return {};
    const auto generated = history.size() - request_start;
    const bool probe_repeat = generated >= 8 && generated <= kStrictMatch &&
                              request_start >= 2 * (8 + kConsensusRows - 1) &&
                              index_.Save().resume == Lookup::kNoState &&
                              strict_until_ == 0;
    if (!probe_repeat && generated < Lookup::kMinMatch)
      return {};
    const auto committed = history.first(history.size() - 1);
    index_.Extend(committed);
    const auto valid = [&](std::size_t i) {
      const auto token = history[i];
      return token < vocab && token != kLingStop && token != kLingStopAlt;
    };
    // A short suffix alone is not enough to start a copy. For a repeated
    // passage require two disjoint prompt occurrences agreeing on the entire
    // proposed continuation. Both searches have the index's candidate bound.
    const auto consensus = [&]() -> std::vector<std::uint32_t> {
      constexpr auto count = kConsensusRows - 1;
      // Framing and the first word can tokenize differently. Compare the
      // suffix, not the entire response since the first generated token.
      constexpr std::size_t needed = 8;
      // Find visits the newest occurrences first. Start with the oldest
      // usable one: the newest can run into the assistant framing even when
      // the remaining prompt contains many complete, identical copies.
      std::size_t source = 0;
      (void)index_.Find(committed, history.last(1), needed,
                        [&](std::size_t end) {
                          if (end + count <= request_start)
                            source = end;
                          return false;
                        });
      if (!source)
        return {};
      for (std::size_t i = 0; i < count; ++i)
        if (!valid(source + i))
          return {};
      const auto confirmation =
          index_.Find(committed, history.last(1), needed, [&](std::size_t end) {
            return source + count + needed <= end &&
                   end + count <= request_start &&
                   std::ranges::equal(history.subspan(end, count),
                                      history.subspan(source, count));
          });
      if (confirmation.length < needed)
        return {};
      start_ = source;
      output_end_ = history.size();
      rows_ = kConsensusRows;
      strong_ = true;
      const auto copy = history.subspan(start_, std::min(count, limit));
      return {copy.begin(), copy.end()};
    };
    if (probe_repeat) {
      auto copy = consensus();
      if (!copy.empty())
        return copy;
    }
    if (generated < Lookup::kMinMatch)
      return {};
    // Common syntax can push the source file out of the index's last 16
    // candidates. After a verified copy, also check where that source would
    // continue, allowing a small insertion/deletion. Prefer the closest
    // alignment on equal suffixes. Keep a full-length verified alignment
    // even if a newer repetition in the generated output matches for longer.
    const auto resume = index_.Save().resume;
    const auto max_match =
        std::min(Lookup::kMaxMatch, history.size() - request_start);
    Lookup::Match match;
    if (resume != Lookup::kNoState && history.size() >= output_end_ &&
        history.size() - output_end_ <= kEditWindow) {
      const auto expected = resume + (history.size() - output_end_);
      const auto consider = [&](std::size_t end) {
        if (end >= committed.size() || !valid(end))
          return;
        std::size_t length = 0;
        while (length < max_match && length < end &&
               history[end - 1 - length] ==
                   history[history.size() - 1 - length])
          ++length;
        if (length >= Lookup::kResumeMinMatch && length > match.length)
          match = {end, length};
      };
      consider(expected);
      for (std::size_t d = 1;
           d <= Lookup::kResumeBack && match.length < max_match; ++d) {
        if (d <= expected)
          consider(expected - d);
        consider(expected + d);
      }
    }
    bool aligned = match.length != 0;
    if (match.length < std::min(max_match, Lookup::kMinMatch)) {
      // A rejected first token raises the gate locally, not for the rest of
      // the request. A different edited block can establish a fresh copy.
      const auto minimum =
          history.size() < strict_until_ ? kStrictMatch : Lookup::kMinMatch;
      const auto other =
          index_.Find(committed, history.last(1), minimum, valid);
      if (other.length > match.length) {
        match = other;
        aligned = false;
      }
    }
    if (match.length == 0)
      return {};

    // Don't transfer a wide streak to an unrelated block or a short rejoin.
    if (!aligned || match.length < Lookup::kMinMatch) {
      rows_ = kBaseRows;
      streak_ = 0;
    }
    strong_ = aligned && match.length >= kStrictMatch;
    start_ = match.start;
    output_end_ = history.size();
    const auto cap = std::min({limit, rows_ - 1, committed.size()});
    std::vector<std::uint32_t> tokens;
    tokens.reserve(cap);
    for (auto i = start_; tokens.size() < cap && valid(i);) {
      tokens.push_back(history[i]);
      if (++i == history.size())
        i = start_;  // overlap repeats the same period, including the anchor
    }
    return tokens;
  }

  void Observe(std::size_t proposed, std::size_t accepted) noexcept {
    index_.Observe(start_, proposed, accepted);
    output_end_ += accepted;
    if (accepted < proposed) {
      rows_ = kBaseRows;
      streak_ = 0;
    } else if (proposed + 1 == rows_ &&
               (++streak_ >= 2 || (strong_ && rows_ > kBaseRows))) {
      // Keep two small probes. A long, aligned copy can then double after
      // each full-width verification, never after a budget-truncated copy.
      rows_ = std::min(2 * rows_, kMaxRows);
      streak_ = 0;
    }
    if (accepted == 0) {
      strict_until_ = output_end_ + kStrictMatch;
      if (++failures_ >= kMaxFailures) {
        failures_ = 0;
        skip_ = kSkipSteps;
      }
    } else {
      failures_ = 0;
      strict_until_ = 0;
    }
  }

private:
  using Lookup = speculative::PromptLookup<std::uint32_t>;
  static constexpr std::uint32_t kLingStop = 156892;
  static constexpr std::uint32_t kLingStopAlt = 156895;
  static constexpr std::size_t kBaseRows = 4;
  static constexpr std::size_t kConsensusRows = 32;
  static constexpr std::size_t kMaxRows = 64;
  static constexpr std::size_t kStrictMatch = 24;
  static constexpr std::size_t kEditWindow = 32;
  static constexpr std::size_t kMaxFailures = 3;
  static constexpr std::size_t kSkipSteps = 8;
  Lookup index_;
  std::size_t rows_{kBaseRows};
  std::size_t streak_{0};
  std::size_t start_{0};
  std::size_t output_end_{0};
  std::size_t strict_until_{0};
  std::size_t failures_{0};
  std::size_t skip_{0};
  bool strong_{false};
};

}  // namespace gufo::models::ling32_air
