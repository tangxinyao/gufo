// Ling-3.2-air wide verification, rollback, GPU argmax and prompt-lookup
// correctness test. Usage: ling32_lookup_test --model GGUF | --cpu-only

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/speculative_verifier.hpp>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/ling32_air/kernels/ling_batch.hpp"
#include "src/models/ling32_air/ling_gpu.hpp"
#include "src/models/ling32_air/ling_mtp_backend.hpp"
#include "src/models/ling32_air/ling_prompt_lookup.hpp"
#include "src/models/ling32_air/ling_spec_verifier.hpp"
#include "src/models/ling32_air/ling_weights.hpp"
#include "src/models/ling32_air/tests/ling_lookup_draft.hpp"

namespace {

using namespace gufo::models::ling32_air;

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
  }
}

int g_failures = 0;

void TestLookupPolicy() {
  using Tokens = std::vector<std::uint32_t>;
  constexpr std::uint32_t vocab = 157184;
  const auto expect = [](bool ok, const char* what) {
    if (!ok) {
      std::fprintf(stderr, "lookup policy: %s\n", what);
      ++g_failures;
    }
  };
  LingPromptLookup lookup;
  const auto propose = [&](const Tokens& history, std::size_t limit = 63) {
    return lookup.Propose(history, limit, vocab);
  };
  // Only independent prompt copies with identical continuations can
  // establish an early wide draft. Every proposal still respects budget.
  Tokens passage;
  for (unsigned i = 0; i < 48; ++i)
    passage.push_back(200 + i);
  for (const bool disagree : {false, true}) {
    Tokens text = passage;
    if (disagree)
      ++text[38];
    text.insert(text.end(), passage.begin(), passage.end());
    text.push_back(200);
    lookup.Reset();
    expect(propose(text).empty(), "first anchor drafted");
    text.insert(text.end(), passage.begin() + 1, passage.begin() + 8);
    expect(propose(text) ==
               (disagree ? Tokens{}
                         : Tokens(passage.begin() + 8, passage.begin() + 39)),
           "early consensus draft");
  }
  // A pure lookup must not need MTP features or advance the sampler RNG.
  test::LingLookupDraft draft(vocab);
  expect(
      !draft.RequiresTargetHiddenStates() && draft.SupportsSampledProposals(),
      "lookup backend capabilities");
  std::uint64_t rng = 109;
  for (unsigned pass = 0; pass < 3; ++pass) {
    draft.BeginRequest();
    Tokens history = passage;
    history.insert(history.end(), passage.begin(), passage.end());
    history.push_back(passage.front());
    const auto sampled = [&] {
      return draft.ProposeSampled(history, history.size() - 1, 9, 1.0F, &rng);
    };
    expect(sampled().tokens.empty(), "request inherited an earlier match");
    history.insert(history.end(), passage.begin() + 1, passage.begin() + 8);
    const auto p = sampled();
    expect(p.from_lookup && p.start_pos == history.size() - 1 &&
               p.tokens == Tokens(passage.begin() + 8, passage.begin() + 17) &&
               p.candidates_per_token == 1 && p.candidate_ids == p.tokens &&
               p.candidate_probabilities == std::vector<float>(9, 1.0F) &&
               rng == 109,
           "sampled lookup must report its actual point mass");
    if (pass)  // The first pass cancels with a proposal still in flight.
      draft.AcceptFeedback(std::span(p.tokens).first(pass == 1 ? 0 : 3), 42);
  }
  lookup.Reset();
  // A leading space can change the first word's ID. Prefer an earlier
  // source over the tail of a message; otherwise the next copy hits a stop.
  Tokens repeated;
  for (unsigned i = 0; i < 500; ++i)
    repeated.push_back(30 + i % 10);
  repeated.insert(repeated.end(),
                  {156895, 92, 95, 98, 99, 101, 112, 107, 109, 555});
  expect(propose(repeated).empty(), "unexpected first word proposal");
  for (unsigned i = 1; i <= 8; ++i)
    repeated.push_back(30 + i);
  expect(propose(repeated).size() == 31, "changed initial word blocked copy");
  lookup.Observe(31, 31);
  for (unsigned i = 9; i <= 41; ++i)
    repeated.push_back(30 + i % 10);
  expect(propose(repeated).size() == 63, "repeat ran into message boundary");
  lookup.Reset();
  // A short period must copy through the anchor and overlap its own draft.
  Tokens repeat{11, 12, 11, 12};
  const auto extend = [&](std::size_t count) {
    while (count-- != 0)
      repeat.push_back(repeat.size() % 2 == 0 ? 11 : 12);
  };
  for (int i = 1; i < 12; ++i) {
    extend(1);
    expect(propose(repeat).empty(), "early copy");
  }
  extend(1);
  for (const auto width : {3U, 3U, 7U, 7U, 15U, 31U, 63U}) {
    const auto draft = propose(repeat);
    expect(draft.size() == width, "aligned copy width");
    const auto start = repeat.size();
    extend(width + 2);  // accepted tokens, correction and next anchor
    expect(std::equal(draft.begin(), draft.end(), repeat.begin() + start,
                      repeat.begin() + start + width),
           "overlap changed the repeated period");
    lookup.Observe(width, width);
  }
  expect(propose(repeat, 2).size() == 2, "budget cap");
  lookup.Observe(2, 1);
  extend(3);
  expect(propose(repeat).size() == 3, "partial acceptance did not narrow");
  lookup.Reset();
  expect(propose(repeat).empty(), "new request inherited a copy");
  // Force three first-token rejections despite otherwise strong matches.
  extend(24);
  for (int i = 0; i < 3; ++i) {
    expect(propose(repeat).size() == 3, "missing rejection probe");
    lookup.Observe(3, 0);
    extend(2);
  }
  for (int i = 0; i < 8; ++i) {
    expect(propose(repeat).empty(), "rejection backoff ended too early");
    extend(2);
  }
  expect(propose(repeat).size() == 3, "lookup did not recover after backoff");

  // A file followed by many identical five-token code suffixes. A two-token
  // insertion shifts the original source, now outside the last 16 candidates.
  Tokens file;
  for (std::uint32_t token = 100; token < 130; ++token)
    file.push_back(token);
  Tokens history = file;
  for (int i = 0; i < 20; ++i)
    history.insert(history.end(), {115, 116, 117, 118, 119, 999});
  lookup.Reset();
  history.push_back(100);
  expect(propose(history).empty(), "first step copied the prompt");
  history.insert(history.end(), file.begin() + 1, file.begin() + 12);
  expect(propose(history) == Tokens({112, 113, 114}), "file copy");
  lookup.Observe(3, 3);
  history.insert(history.end(), {112, 113, 114, 900, 901, 115, 116, 117, 118});
  expect(propose(history).empty(), "four tokens resumed a copy");
  history.push_back(119);
  expect(propose(history) == Tokens({120, 121, 122}), "wrong edit rejoin");
  lookup.Observe(3, 0);
  history.insert(history.end(), file.begin(), file.begin() + 12);
  expect(propose(history).empty(), "rejection did not raise the match gate");
  history.insert(history.end(), file.begin(), file.begin() + 12);
  expect(!propose(history).empty(), "rejection permanently raised the gate");

  // The latest occurrence cannot continue, but an earlier one can. Neither
  // a Ling stop nor an out-of-vocabulary token may enter a draft.
  for (const auto boundary : {156892U, 156895U, vocab}) {
    lookup.Reset();
    Tokens prompt(file.begin(), file.begin() + 14);
    prompt.push_back(boundary);
    prompt.insert(prompt.end(), file.begin(), file.begin() + 12);
    prompt.push_back(boundary);
    prompt.push_back(100);
    expect(propose(prompt).empty(), "boundary first step");
    prompt.insert(prompt.end(), file.begin() + 1, file.begin() + 12);
    expect(propose(prompt) == Tokens({112, 113}), "boundary filtering");
    lookup.Reset();
    prompt[12] = boundary;
    expect(propose(Tokens(prompt.begin(), prompt.end() - 11)).empty(),
           "fallback first step");
    expect(propose(prompt).empty(), "no valid source must fall back");
  }
  std::printf("CPU prompt lookup policy: %s\n", g_failures ? "FAIL" : "PASS");
}

bool Exact(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         (a.empty() ||
          std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

std::uint32_t HostArgmax(std::span<const float> v) {
  std::uint32_t best = 0;
  for (std::uint32_t i = 1; i < v.size(); ++i) {
    if (v[i] > v[best])
      best = i;
  }
  return best;
}

void TestArgmax() {
  constexpr std::uint32_t rows = 4;
  constexpr std::uint32_t vocab = 310;
  std::vector<float> host(rows * vocab, -1.0F);
  // 0: tie at 5 and 17, lowest wins.
  for (auto& v : host)
    v = -2.0F;
  host[5] = 3.0F;
  host[17] = 3.0F;
  // 1: all -inf.
  for (std::uint32_t i = 0; i < vocab; ++i)
    host[vocab + i] = -INFINITY;
  // 2: NaN first logit keeps 0.
  for (std::uint32_t i = 0; i < vocab; ++i)
    host[2 * vocab + i] = static_cast<float>(i % 17);
  host[2 * vocab] = NAN;
  // 3: +inf ties at 7 and 9, lowest wins; NaN elsewhere ignored.
  host[3 * vocab + 7] = INFINITY;
  host[3 * vocab + 9] = INFINITY;
  host[3 * vocab + 100] = NAN;
  float* dev = nullptr;
  std::uint32_t* out = nullptr;
  Check(hipMalloc(&dev, host.size() * sizeof(float)), "argmax in");
  Check(hipMalloc(&out, rows * sizeof(std::uint32_t)), "argmax out");
  Check(hipMemcpy(dev, host.data(), host.size() * sizeof(float),
                  hipMemcpyHostToDevice),
        "argmax copy");
  hip::LaunchLingArgmax(dev, rows, vocab, out);
  std::vector<std::uint32_t> got(rows);
  Check(hipMemcpy(got.data(), out, rows * sizeof(std::uint32_t),
                  hipMemcpyDeviceToHost),
        "argmax out copy");
  for (std::uint32_t r = 0; r < rows; ++r) {
    const auto want =
        HostArgmax(std::span<const float>(host).subspan(r * vocab, vocab));
    if (got[r] != want) {
      std::fprintf(stderr, "argmax row %u got %u want %u\n", r, got[r], want);
      ++g_failures;
    }
  }
  Check(hipFree(dev), "free");
  Check(hipFree(out), "free");
  std::printf("GPU argmax synthetic: %s\n", g_failures == 0 ? "PASS" : "FAIL");
}

// Wide record / rollback / GPU argmax differential against scalar forwards.
void TestWideRollback(LingGpuModel& gpu, const std::vector<std::uint32_t>& seq,
                      const std::vector<std::vector<float>>& ref_logits,
                      const std::vector<std::vector<float>>& ref_hidden) {
  const std::uint32_t snap = 8;
  const std::vector<std::uint32_t> widths = {1, 2, 4, 5, 8, 16, 32, 64};
  bool ok = true;
  for (const auto w : widths) {
    std::vector<std::uint32_t> keeps = {1, w};
    if (w > 2)
      keeps.push_back(w / 2);
    if (w > 2)
      keeps.push_back(w - 1);
    if (w >= 16)
      keeps.push_back(w / 2 + 1);
    std::sort(keeps.begin(), keeps.end());
    keeps.erase(std::unique(keeps.begin(), keeps.end()), keeps.end());
    for (const auto keep : keeps) {
      gpu.Reset();
      gpu.ForwardRows(std::span<const std::uint32_t>(seq).first(snap), 0,
                      nullptr, nullptr, false, 0);
      gpu.SaveState(snap);
      std::vector<std::uint32_t> ids;
      std::vector<float> hidden;
      gpu.ForwardRows(std::span<const std::uint32_t>(seq).subspan(snap, w),
                      snap, nullptr, &hidden, false, 0, true, &ids);
      if (ids.size() != w) {
        std::fprintf(stderr, "width %u: argmax rows %zu\n", w, ids.size());
        ok = false;
      } else {
        for (std::uint32_t i = 0; i < w; ++i) {
          const auto want = HostArgmax(ref_logits[snap + i]);
          if (ids[i] != want) {
            std::fprintf(stderr, "width %u row %u argmax %u want %u\n", w, i,
                         ids[i], want);
            ok = false;
          }
        }
      }
      // Device verification logits match the scalar reference bit for bit.
      for (const std::uint32_t row : {0u, w / 2, w - 1}) {
        std::vector<float> row_logits;
        gpu.CopyVerificationLogitsRow(row, &row_logits, 0);
        if (!Exact(row_logits, ref_logits[snap + row])) {
          std::fprintf(stderr, "width %u row %u logits not bit-exact\n", w,
                       row);
          ok = false;
        }
      }
      const std::size_t width_hidden = gpu.config().hidden_size;
      for (const std::uint32_t row : {0u, w - 1}) {
        std::vector<float> got_hidden(
            hidden.begin() + static_cast<std::ptrdiff_t>(row * width_hidden),
            hidden.begin() +
                static_cast<std::ptrdiff_t>((row + 1) * width_hidden));
        if (!Exact(got_hidden, ref_hidden[snap + row])) {
          std::fprintf(stderr, "width %u row %u hidden not bit-exact\n", w,
                       row);
          ok = false;
        }
      }
      // Restore and commit a prefix; the next scalar token must match.
      gpu.RestoreState(0, true);
      const auto committed =
          std::span<const std::uint32_t>(seq).subspan(snap, keep);
      if (!gpu.CommitRecordedPrefix(committed, snap, 0)) {
        std::fprintf(stderr, "width %u keep %u commit failed\n", w, keep);
        ok = false;
        continue;
      }
      std::vector<float> logits, hid;
      gpu.ForwardTokenWithHidden(seq[snap + keep], snap + keep, &logits, &hid);
      if (!Exact(logits, ref_logits[snap + keep]) ||
          !Exact(hid, ref_hidden[snap + keep])) {
        std::fprintf(stderr, "width %u keep %u continuation not bit-exact\n", w,
                     keep);
        ok = false;
      }
    }
  }
  if (!ok)
    ++g_failures;
  std::printf("wide record/rollback 1..64 + GPU argmax: %s\n",
              ok ? "PASS" : "FAIL");
}

// Direct LingMtpDraftBackend lookup proposal and MTP catch-up check.
void TestBackendLookup(LingGpuModel& gpu) {
  const std::uint32_t hidden = gpu.config().hidden_size;
  std::vector<std::uint32_t> padding = {10, 20, 30, 40, 50, 60, 70, 80};
  std::vector<std::uint32_t> source(12);
  for (std::uint32_t i = 0; i < source.size(); ++i)
    source[i] = 100 + i * 7;
  std::vector<std::uint32_t> tail(16);
  for (std::uint32_t i = 0; i < tail.size(); ++i)
    tail[i] = 300 + i * 3;
  std::vector<std::uint32_t> prompt = padding;
  prompt.insert(prompt.end(), source.begin(), source.end());
  prompt.insert(prompt.end(), tail.begin(), tail.end());
  const std::uint32_t L = static_cast<std::uint32_t>(prompt.size());
  std::vector<float> prompt_hidden(prompt.size() * hidden, 0.1F);
  LingMtpDraftBackend backend(&gpu, 4, 0, /*allow_wide_lookup=*/true);
  gufo::speculative::DraftTargetContext ctx{
      .prompt_tokens = prompt,
      .prompt_hidden_states = prompt_hidden,
      .hidden_size = hidden,
      .first_token = source[0]};
  if (backend.SupportsSampledProposals()) {
    std::fprintf(stderr, "lookup must not enable sampled drafting\n");
    ++g_failures;
  }
  bool ok = backend.PrimeTargetContext(ctx);
  if (!ok) {
    std::fprintf(stderr, "backend lookup prime failed: %s\n",
                 backend.LastError().c_str());
    ++g_failures;
    return;
  }
  // Simulate twelve ordinary steps; prompt_tokens includes the anchor.
  std::vector<std::uint32_t> sequence = prompt;
  std::vector<float> zero_hidden(hidden, 0.0F);
  for (std::uint32_t t = 0; t < 12 && ok; ++t) {
    sequence.push_back(source[t]);
    const auto proposal = backend.Propose(sequence, L + t, 63);
    if (t < 11) {
      if (proposal.from_lookup) {
        std::fprintf(stderr, "unexpected early lookup at step %u\n", t);
        ok = false;
      }
      if (proposal.tokens.empty()) {
        // Adaptive neural backoff: the verifier takes a target-only step and
        // advances the draft frontier from the target hidden row.
        gufo::speculative::DraftTargetContext step_ctx{
            .prompt_tokens =
                std::span<const std::uint32_t>(&sequence.back(), 1),
            .prompt_hidden_states = zero_hidden,
            .hidden_size = hidden,
            .first_token = sequence.back()};
        if (!backend.AppendTargetContext(step_ctx, L + t)) {
          std::fprintf(stderr, "target-only append failed at step %u\n", t);
          ok = false;
          break;
        }
      } else {
        backend.UpdateTargetHidden(zero_hidden);
        backend.AcceptFeedback({}, sequence.back());
      }
    } else {
      if (!proposal.from_lookup ||
          proposal.tokens.size() != std::min<std::size_t>(3, tail.size())) {
        std::fprintf(stderr,
                     "lookup not triggered at step %u (from_lookup=%d, %zu)\n",
                     t, proposal.from_lookup ? 1 : 0, proposal.tokens.size());
        ok = false;
        break;
      }
      for (std::size_t i = 0; i < proposal.tokens.size(); ++i) {
        if (proposal.tokens[i] != tail[i]) {
          std::fprintf(stderr, "lookup token %zu got %u want %u\n", i,
                       proposal.tokens[i], tail[i]);
          ok = false;
        }
      }
      // Full acceptance with committed target hidden rows exercises the
      // batched MTP catch-up path.
      for (std::size_t i = 0; i < proposal.tokens.size() + 1; ++i) {
        backend.UpdateTargetHidden(zero_hidden);
      }
      const std::vector<std::uint32_t> accepted = proposal.tokens;
      backend.AcceptFeedback(accepted, tail[accepted.size()]);
      sequence.insert(sequence.end(), accepted.begin(), accepted.end());
      const std::uint32_t correction = tail[accepted.size()];
      sequence.push_back(correction);
      // The runner forwards the correction token through the target, which
      // appends it to the draft frontier before the next proposal step.
      const std::uint32_t correction_pos =
          L + 11 + 1 + static_cast<std::uint32_t>(accepted.size());
      gufo::speculative::DraftTargetContext correction_ctx{
          .prompt_tokens = std::span<const std::uint32_t>(&correction, 1),
          .prompt_hidden_states = zero_hidden,
          .hidden_size = hidden,
          .first_token = tail[accepted.size() + 1]};
      if (!backend.AppendTargetContext(correction_ctx, correction_pos)) {
        std::fprintf(stderr, "backend append correction failed\n");
        ok = false;
      }
      const std::uint32_t anchor = tail[accepted.size() + 1];
      sequence.push_back(anchor);
      const auto next = backend.Propose(sequence, correction_pos + 1, 63);
      if (!next.from_lookup) {
        std::fprintf(stderr, "lookup did not resume after catch-up\n");
        ok = false;
      }
      backend.UpdateTargetHidden(zero_hidden);
      backend.AcceptFeedback({}, sequence.back());
    }
  }
  if (!ok)
    ++g_failures;
  std::printf("Ling backend prompt lookup + MTP catch-up: %s\n",
              ok ? "PASS" : "FAIL");
}

class ProbeLookupBackend final : public gufo::speculative::IDraftBackend {
public:
  ProbeLookupBackend(std::vector<std::uint32_t> reference, std::uint32_t width,
                     int mismatch)
      : ref_(std::move(reference)), width_(width), mismatch_(mismatch) {}

  std::string_view Name() const noexcept override { return "ProbeLookup"; }
  bool RequiresTargetHiddenStates() const noexcept override { return true; }
  bool PrimeTargetContext(
      const gufo::speculative::DraftTargetContext&) override {
    return true;
  }
  void UpdateTargetHidden(std::span<const float>) override {}
  void AcceptFeedback(std::span<const gufo::sampling::TokenId>,
                      gufo::sampling::TokenId) override {}
  void Reset() noexcept override { first_ = true; }
  void BeginRequest() noexcept override { first_ = true; }
  gufo::speculative::DraftProposal Propose(
      std::span<const gufo::sampling::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens) override {
    gufo::speculative::DraftProposal p;
    p.start_pos = current_pos;
    p.from_lookup = true;
    const std::uint32_t count =
        std::min({width_, max_tokens,
                  static_cast<std::uint32_t>(
                      ref_.size() -
                      std::min<std::size_t>(ref_.size(), current_pos + 1))});
    for (std::uint32_t i = 0; i < count; ++i) {
      auto token = ref_[current_pos + 1 + i];
      if (first_ && mismatch_ >= 0 &&
          static_cast<std::uint32_t>(mismatch_) == i) {
        token = token == 1 ? 2 : 1;
        // Ensure it differs from the true continuation.
        if (token == ref_[current_pos + 1 + i])
          token = 3;
      }
      p.tokens.push_back(token);
    }
    (void)prompt_tokens;
    first_ = false;
    return p;
  }

private:
  std::vector<std::uint32_t> ref_;
  std::uint32_t width_;
  int mismatch_;
  bool first_{true};
};

void TestWideVerifier(LingGpuModel& gpu,
                      const std::vector<std::uint32_t>& prompt,
                      const std::vector<std::uint32_t>& ar_ref) {
  const std::uint32_t prompt_len = static_cast<std::uint32_t>(prompt.size());
  bool ok = true;
  const std::vector<std::uint32_t> drafts = {1, 2, 4, 5, 8, 16, 32, 63};
  for (const auto d : drafts) {
    std::vector<int> mismatches = {-1, 0, static_cast<int>(d) / 2,
                                   static_cast<int>(d) - 1};
    std::sort(mismatches.begin(), mismatches.end());
    mismatches.erase(std::unique(mismatches.begin(), mismatches.end()),
                     mismatches.end());
    for (const int mismatch : mismatches) {
      if (mismatch < 0 && d == 63) {
        // keep all-accept at the largest width too (1 step)
      }
      gpu.Reset();
      gpu.ResetMtp();
      auto backend = std::make_unique<ProbeLookupBackend>(ar_ref, d, mismatch);
      gufo::speculative::SpeculativeOptions opts;
      opts.max_draft_tokens = 63;
      opts.min_draft_tokens = 1;
      opts.initial_draft_tokens = 63;
      opts.enable_adaptive_draft_length = false;
      opts.use_batched_verification = true;
      auto verifier =
          CreateLingSpeculativeVerifier(gpu, std::move(backend), opts);
      gufo::speculative::GenerationOptions gen;
      const std::uint32_t max_new = std::min<std::uint32_t>(
          static_cast<std::uint32_t>(ar_ref.size()) - prompt_len, d + 16);
      gen.max_new_tokens = max_new;
      auto got = verifier->Generate(prompt, gen, nullptr);
      if (got.size() != max_new) {
        std::fprintf(stderr, "verifier d=%u mismatch=%d size %zu want %u\n", d,
                     mismatch, got.size(), max_new);
        ok = false;
      } else {
        for (std::size_t i = 0; i < got.size(); ++i) {
          if (got[i] != ar_ref[prompt_len + i]) {
            std::fprintf(stderr,
                         "verifier d=%u mismatch=%d token %zu got %u want %u\n",
                         d, mismatch, i, got[i], ar_ref[prompt_len + i]);
            ok = false;
            break;
          }
        }
      }
      const auto& stats = verifier->GetStats();
      if (d > 1 && stats.total_draft_tokens == 0) {
        std::fprintf(stderr, "verifier d=%u produced no drafts\n", d);
        ok = false;
      }
    }
  }
  // max_emitted_tokens boundary: a wide proposal must not emit past budget.
  {
    gpu.Reset();
    gpu.ResetMtp();
    auto backend = std::make_unique<ProbeLookupBackend>(ar_ref, 63, -1);
    gufo::speculative::SpeculativeOptions opts;
    opts.max_draft_tokens = 63;
    opts.min_draft_tokens = 1;
    opts.initial_draft_tokens = 63;
    opts.enable_adaptive_draft_length = false;
    opts.use_batched_verification = true;
    auto verifier =
        CreateLingSpeculativeVerifier(gpu, std::move(backend), opts);
    gufo::speculative::GenerationOptions gen;
    gen.max_new_tokens = 7;
    auto got = verifier->Generate(prompt, gen, nullptr);
    if (got.size() != 7) {
      std::fprintf(stderr, "max_new boundary size %zu want 7\n", got.size());
      ok = false;
    } else {
      for (std::size_t i = 0; i < got.size(); ++i) {
        if (got[i] != ar_ref[prompt_len + i]) {
          std::fprintf(stderr, "max_new boundary token %zu mismatch\n", i);
          ok = false;
          break;
        }
      }
    }
  }
  if (!ok)
    ++g_failures;
  std::printf("wide verifier lookup 1..64 accept/reject/max_tokens: %s\n",
              ok ? "PASS" : "FAIL");
}

}  // namespace

int main(int argc, char** argv) {
  TestLookupPolicy();
  if (argc == 2 && std::string(argv[1]) == "--cpu-only")
    return g_failures == 0 ? 0 : 1;
  std::string model_path;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--model" && i + 1 < argc) {
      model_path = argv[++i];
    }
  }
  if (model_path.empty()) {
    if (const char* env = std::getenv("GUFO_LING32_GGUF")) {
      model_path = env;
    }
  }
  if (model_path.empty()) {
    std::fprintf(stderr, "ling32_lookup_test: --model required\n");
    return argc == 1 ? 77 : 2;
  }
  TestArgmax();
  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(model_path, &error);
  if (!reader) {
    std::fprintf(stderr, "open failed: %s\n", error.c_str());
    return 1;
  }
  const auto weights = LingWeights::Bind(*reader, &error);
  if (!weights.has_value()) {
    std::fprintf(stderr, "bind failed: %s\n", error.c_str());
    return 1;
  }
  auto gpu = LingGpuModel::Load(*reader, *weights, 256, &error);
  if (!gpu) {
    std::fprintf(stderr, "gpu load failed: %s\n", error.c_str());
    return 1;
  }
  // Deterministic token sequence long enough for wide rollback tests.
  const std::uint32_t len = 8 + 64 + 4;
  std::vector<std::uint32_t> seq(len);
  const std::uint32_t pool[] = {678,   7706, 300, 11406, 341,   198,   1640,
                                90827, 268,  13,  3901,  13187, 46998, 40977};
  for (std::uint32_t i = 0; i < len; ++i)
    seq[i] = pool[i % 14];
  // Scalar reference hidden/logits for every position (prefill via scalar
  // tokens so the test is independent of the batched path).
  std::vector<std::vector<float>> ref_logits(len), ref_hidden(len);
  gpu->Reset();
  for (std::uint32_t i = 0; i < len; ++i) {
    gpu->ForwardTokenWithHidden(seq[i], i, &ref_logits[i], &ref_hidden[i]);
  }
  TestWideRollback(*gpu, seq, ref_logits, ref_hidden);
  TestBackendLookup(*gpu);
  // Short prompt AR continuation for the probe verifier tests.
  std::vector<std::uint32_t> prompt = {678, 7706, 300, 11406, 341, 198};
  std::vector<std::uint32_t> ar_ref = prompt;
  gpu->Reset();
  std::vector<float> logits, hidden;
  for (std::size_t i = 0; i < prompt.size(); ++i) {
    gpu->ForwardTokenWithHidden(prompt[i], static_cast<std::uint32_t>(i),
                                &logits, &hidden);
  }
  while (ar_ref.size() < prompt.size() + 160) {
    const auto next = HostArgmax(logits);
    ar_ref.push_back(next);
    gpu->ForwardTokenWithHidden(
        next, static_cast<std::uint32_t>(ar_ref.size() - 1), &logits, &hidden);
  }
  TestWideVerifier(*gpu, prompt, ar_ref);
  if (g_failures != 0) {
    std::fprintf(stderr, "%d lookup test(s) failed\n", g_failures);
    return 1;
  }
  std::printf("ALL LOOKUP TESTS PASS\n");
  return 0;
}
