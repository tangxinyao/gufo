// Speculative verifier integration for Ling-3.2-air:
//   1. KDA/MLA state snapshot + rollback correctness (SaveState/RestoreState).
//   2. Greedy MTP speculation through the core SpeculativeVerifier, in both
//      sequential and batched verification modes, compared token-for-token
//      against ordinary autoregressive decode.
//   3. Differential scalar ForwardToken* vs batched ForwardRows, bit-exact
//      over ragged tail widths, nullable outputs and snapshot rollback.
// Usage: ling32_spec_verify --model FILE --tokens 1,2,3 [--max-new N]
//        [--draft K] [--max-context N]
// Benchmark only: ling32_spec_verify --model FILE --bench-rows [--split-kv
// [N|adaptive]]
//        [--tokens-bin HISTORY.u32le | --tokens 1,2,3] [--max-context N]

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/speculative_verifier.hpp>
#include <limits>
#include <memory>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/ling32_air/ling_gpu.hpp"
#include "src/models/ling32_air/ling_mtp_backend.hpp"
#include "src/models/ling32_air/ling_spec_verifier.hpp"
#include "src/models/ling32_air/ling_weights.hpp"

namespace {

std::vector<std::uint32_t> ParseTokens(const std::string& text) {
  std::vector<std::uint32_t> tokens;
  std::size_t pos = 0;
  while (pos < text.size()) {
    const std::size_t comma = text.find(',', pos);
    const auto piece = text.substr(
        pos, comma == std::string::npos ? std::string::npos : comma - pos);
    if (!piece.empty()) {
      tokens.push_back(static_cast<std::uint32_t>(std::stoul(piece)));
    }
    if (comma == std::string::npos) {
      break;
    }
    pos = comma + 1;
  }
  return tokens;
}

std::uint32_t Argmax(const std::vector<float>& v) {
  std::uint32_t best = 0;
  for (std::uint32_t i = 1; i < v.size(); ++i) {
    if (v[i] > v[best]) {
      best = i;
    }
  }
  return best;
}

float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    return INFINITY;
  }
  float worst = 0.0F;
  for (std::size_t i = 0; i < a.size(); ++i) {
    worst = std::max(worst, std::fabs(a[i] - b[i]));
  }
  return worst;
}

bool SequencesEqual(const std::vector<std::uint32_t>& a,
                    const std::vector<std::uint32_t>& b) {
  if (a.size() != b.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) {
      return false;
    }
  }
  return true;
}

constexpr std::uint32_t kBenchWidths[] = {1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64};
constexpr std::uint32_t kBenchMax = 64;
using gufo::models::ling32_air::LingGpuModel;

bool ReadHistory(const std::string& path, std::vector<std::uint32_t>* tokens) {
  std::ifstream input(path, std::ios::binary);
  unsigned char b[4];
  while (input.read(reinterpret_cast<char*>(b), sizeof(b))) {
    tokens->push_back(b[0] | (b[1] << 8) | (b[2] << 16) |
                      (static_cast<std::uint32_t>(b[3]) << 24));
  }
  return input.eof() && !input.bad() && input.gcount() == 0 && !tokens->empty();
}

bool Exact(std::span<const float> got, std::span<const float> ref) {
  return got.size() == ref.size() &&
         std::memcmp(got.data(), ref.data(), ref.size_bytes()) == 0 &&
         std::ranges::all_of(got, [](float x) { return std::isfinite(x); });
}

// The route hook only captures the first chunk at position zero. Replay the
// same causal history outside timing and count (layer, expert) pairs, not
// global expert IDs. Never substitute a shorter history for a long prompt.
bool ReportOverlap(LingGpuModel& gpu, std::span<const std::uint32_t> history,
                   std::span<const std::uint32_t> candidates,
                   std::span<const float> reference) {
  if (history.size() + candidates.size() > gpu.MaxChunkRows()) {
    std::printf("expert_overlap=unavailable max_history=%zu\n",
                gpu.MaxChunkRows() - candidates.size());
    return true;
  }
  std::vector<std::uint32_t> replay(history.begin(), history.end());
  replay.insert(replay.end(), candidates.begin(), candidates.end());
  gpu.Reset();
  gpu.SetRouteCapture(true);
  std::vector<float> hidden;
  gpu.ForwardRows(replay, 0, nullptr, &hidden, false);
  auto routes = gpu.TakeRouteSamples();
  gpu.SetRouteCapture(false);
  const auto k = gpu.config().n_expert_used;
  if (routes.empty() || !k ||
      hidden.size() != replay.size() * gpu.config().hidden_size ||
      !Exact(std::span<const float>(hidden).last(reference.size()),
             reference)) {
    std::fprintf(stderr, "route replay missing or not bit-exact\n");
    return false;
  }
  for (const auto width : kBenchWidths) {
    std::size_t unique = 0;
    for (const auto& layer : routes) {
      if (layer.rows != replay.size() ||
          layer.experts.size() != replay.size() * k) {
        std::fprintf(stderr, "incomplete route capture at layer %u\n",
                     layer.layer);
        return false;
      }
      const auto first = layer.experts.data() + history.size() * k;
      unique += std::set<std::uint32_t>(first, first + width * k).size();
    }
    const auto total = routes.size() * width * k;
    std::printf(
        "overlap rows=%u layers=%zu routes=%zu unique_layer_experts=%zu "
        "reuse_fraction=%.6f\n",
        width, routes.size(), total, unique,
        1.0 - static_cast<double>(unique) / total);
  }
  return true;
}

bool BenchmarkRows(LingGpuModel& gpu, std::span<const std::uint32_t> history) {
  using Clock = std::chrono::steady_clock;
  const auto ms = [](auto elapsed) {
    return std::chrono::duration<double, std::milli>(elapsed).count();
  };
  if (gpu.MaxChunkRows() < kBenchMax) {
    std::fprintf(stderr,
                 "device argmax needs a single chunk of at least %u rows\n",
                 kBenchMax);
    return false;
  }
  const auto pos = static_cast<std::uint32_t>(history.size());
  const auto hidden_size = gpu.config().hidden_size;
  gpu.Reset();
  std::vector<float> frontier;
  // Match the arithmetic of ReportOverlap's one-pass replay. Reset the
  // counters afterwards so only the continuation selects measured splits.
  gpu.ForwardRows(history, 0, &frontier, nullptr, false);
  gpu.ResetDispatchStats();
  gpu.SaveState(pos);

  // One greedy trajectory shared by every width, plus a continuation probe.
  std::vector<std::uint32_t> tokens{Argmax(frontier)};
  std::vector<std::vector<float>> logits(kBenchMax + 1);
  std::vector<float> reference, hidden;
  reference.reserve(logits.size() * hidden_size);
  const auto ar_start = Clock::now();
  for (unsigned i = 0; i <= kBenchMax; ++i) {
    gpu.ForwardTokenWithHidden(tokens.back(), pos + i, &logits[i], &hidden);
    if (logits[i].size() != gpu.config().vocab_size ||
        hidden.size() != hidden_size) {
      std::fprintf(stderr, "invalid AR reference row %u\n", i);
      return false;
    }
    tokens.push_back(Argmax(logits[i]));
    reference.insert(reference.end(), hidden.begin(), hidden.end());
  }
  std::printf("history=%u chunk=%u ar_ms_per_row=%.6f\n", pos,
              gpu.MaxChunkRows(), ms(Clock::now() - ar_start) / logits.size());
  const auto ref = std::span<const float>(reference);
  std::vector<std::uint32_t> predictions;
  for (const auto width : kBenchWidths) {
    const auto rows = std::span<const std::uint32_t>(tokens).first(width);
    // Full acceptance needs no replay. Also force rejection of the entire
    // draft (retain just the pending token) on the same inputs for comparison.
    for (const bool rollback : {false, true}) {
      if (rollback && width == 1)
        continue;
      const unsigned keep = rollback ? 1 : width;
      for (unsigned sample = 0; sample <= 3; ++sample) {
        gpu.RestoreState();  // benchmark reset, not part of a verification step
        const auto start = Clock::now();
        gpu.SaveState(pos);
        const auto saved = Clock::now();
        gpu.ForwardRows(rows, pos, nullptr, &hidden, false, 0, true,
                        &predictions);
        const auto forwarded = Clock::now();
        if (rollback) {
          gpu.RestoreState(0, true);
          if (!gpu.CommitRecordedPrefix(rows.first(keep), pos, 0)) {
            std::fprintf(stderr, "recorded commit failed rows=%u\n", width);
            return false;
          }
        }
        // Like the greedy verifier, fetch just the committed frontier. This
        // blocking copy also drains asynchronous frontier copies/KDA replay.
        gpu.CopyVerificationLogitsRow(keep - 1, &frontier);
        const auto done = Clock::now();
        if (predictions.size() != width ||
            !std::equal(predictions.begin(), predictions.end(),
                        tokens.begin() + 1) ||
            !Exact(hidden, ref.first(width * hidden_size)) ||
            !Exact(frontier, logits[keep - 1])) {
          std::fprintf(stderr, "AR mismatch rows=%u keep=%u sample=%u\n", width,
                       keep, sample);
          return false;
        }
        // Check all retained vocabulary rows on the warmup, not in timings.
        if (sample == 0) {
          for (unsigned row = 0; row < width; ++row) {
            gpu.CopyVerificationLogitsRow(row, &frontier);
            if (!Exact(frontier, logits[row])) {
              std::fprintf(stderr, "AR logits mismatch rows=%u row=%u\n", width,
                           row);
              return false;
            }
          }
        }
        gpu.ForwardTokenWithHidden(tokens[keep], pos + keep, &frontier,
                                   &hidden);
        if (!Exact(frontier, logits[keep]) ||
            !Exact(hidden, ref.subspan(keep * hidden_size, hidden_size))) {
          std::fprintf(stderr, "AR continuation mismatch rows=%u keep=%u\n",
                       width, keep);
          return false;
        }
        if (sample != 0) {
          std::printf(
              "verify rows=%u keep=%u sample=%u save_ms=%.6f forward_ms=%.6f "
              "rollback_commit_frontier_ms=%.6f total_ms=%.6f\n",
              width, keep, sample, ms(saved - start), ms(forwarded - saved),
              ms(done - forwarded), ms(done - start));
        }
      }
    }
  }
  return ReportOverlap(gpu, history,
                       std::span<const std::uint32_t>(tokens).first(kBenchMax),
                       ref.first(kBenchMax * hidden_size));
}

// Force recorded rollback independently of the neural draft's acceptance.
class WrongDraft final : public gufo::speculative::IDraftBackend {
public:
  explicit WrongDraft(std::uint32_t token) : token_(token) {}
  std::string_view Name() const noexcept override { return "WrongDraft"; }
  bool RequiresTargetHiddenStates() const noexcept override { return true; }
  std::vector<float> committed_hidden;
  void UpdateTargetHidden(std::span<const float> hidden) override {
    committed_hidden.insert(committed_hidden.end(), hidden.begin(),
                            hidden.end());
  }
  bool SupportsSampledProposals() const noexcept override { return true; }
  gufo::speculative::DraftProposal ProposeSampled(
      std::span<const std::uint32_t>, std::uint32_t position, std::uint32_t,
      float, std::uint64_t*) override {
    return {.tokens = {token_},
            .candidate_ids = {token_},
            .candidate_probabilities = {1.0F},
            .candidates_per_token = 1,
            .start_pos = position};
  }
  gufo::speculative::DraftProposal Propose(std::span<const std::uint32_t>,
                                           std::uint32_t position,
                                           std::uint32_t) override {
    return {.tokens = {token_}, .start_pos = position};
  }

private:
  std::uint32_t token_;
};

// Differential ForwardRows section: sequence length, the ragged tail widths
// exercised against the scalar per-token path, the nullable-output probe
// length, and the rollback frontier.
constexpr std::uint32_t kRowsLen = 257;
constexpr std::uint32_t kRowsTailLens[] = {1,   2,   3,   4,   5,   7,  8,  15,
                                           16,  17,  31,  32,  33,  63, 64, 65,
                                           127, 128, 129, 255, 256, 257};
constexpr std::uint32_t kRowsNullLen = 9;
constexpr std::uint32_t kRowsSnap = 16;

}  // namespace

int main(int argc, char** argv) {
  std::string model_path;
  std::string token_text;
  const char* tokens_bin = nullptr;
  bool bench_rows = false;
  using Trials = gufo::models::ling32_air::LingPrecisionTrials;
  unsigned split_kv = 0;
  bool adaptive = false;
  std::uint32_t max_new = 8;
  std::uint32_t draft_len = 4;
  std::uint32_t max_context = 0;
  std::string quant_mode = "exact";
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc) {
      model_path = argv[++i];
    } else if (arg == "--tokens" && i + 1 < argc) {
      token_text = argv[++i];
    } else if (arg == "--bench-rows") {
      bench_rows = true;
    } else if (arg == "--split-kv") {
      split_kv = Trials::kShortSplits;
      adaptive = false;
      if (i + 1 < argc && !std::string_view(argv[i + 1]).starts_with("--")) {
        const std::string_view value = argv[++i];
        if (value == "adaptive") {
          adaptive = true;
          split_kv = Trials::kLongSplits;
          continue;
        }
        const auto end = value.data() + value.size();
        const auto parsed = std::from_chars(value.data(), end, split_kv);
        constexpr auto limit = Trials::kMaxSplits;
        if (parsed.ec != std::errc{} || parsed.ptr != end || !split_kv ||
            split_kv > limit) {
          std::fprintf(stderr, "--split-kv requires 1..%u splits\n", limit);
          return 2;
        }
      }
    } else if (arg == "--tokens-bin" && i + 1 < argc) {
      tokens_bin = argv[++i];
    } else if (arg == "--max-new" && i + 1 < argc) {
      max_new = static_cast<std::uint32_t>(std::stoul(argv[++i]));
    } else if (arg == "--draft" && i + 1 < argc) {
      draft_len = static_cast<std::uint32_t>(std::stoul(argv[++i]));
    } else if (arg == "--max-context" && i + 1 < argc) {
      max_context = static_cast<std::uint32_t>(std::stoul(argv[++i]));
    } else if (arg == "--quant-experiment" && i + 1 < argc) {
      quant_mode = argv[++i];
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
      return 2;
    }
  }
  auto prompt = ParseTokens(token_text);
  if (model_path.empty()) {
    if (const char* env = std::getenv("GUFO_LING32_GGUF")) {
      model_path = env;
    }
  }
  if (model_path.empty() && argc == 1) {
    std::fprintf(stderr, "ling32_spec_verify: GUFO_LING32_GGUF unset\n");
    return 77;
  }
  if (model_path.empty() || draft_len == 0 || (split_kv && !bench_rows)) {
    std::fprintf(stderr, "invalid arguments\n");
    return 2;
  }
  if (tokens_bin && (!bench_rows || !token_text.empty() ||
                     !ReadHistory(tokens_bin, &prompt))) {
    std::fprintf(stderr,
                 "--tokens-bin requires --bench-rows, no --tokens, and "
                 "nonempty u32le data\n");
    return 2;
  }
  if (prompt.empty()) {
    // Default prompt when the test runs through ctest without --tokens.
    prompt = ParseTokens("678,7706,300,11406,341");
  }
  if (bench_rows) {
    if (prompt.size() >
            std::numeric_limits<std::uint32_t>::max() - kBenchMax - 1 ||
        (max_context && max_context < prompt.size() + kBenchMax + 1)) {
      std::fprintf(stderr, "benchmark requires history plus 65 context rows\n");
      return 2;
    }
    if (!max_context)
      max_context = static_cast<std::uint32_t>(prompt.size()) + kBenchMax + 1;
  }
  // Ensure enough KV/recurrent context for the differential ForwardRows
  // section (positions up to kRowsLen - 1) regardless of the prompt size.
  const std::uint32_t context = std::max<std::uint32_t>(
      max_context != 0
          ? max_context
          : static_cast<std::uint32_t>(prompt.size() + max_new + draft_len + 4),
      kRowsLen);
  std::string error;
  const auto reader = gufo::core::GgufReader::OpenFile(model_path, &error);
  if (!reader) {
    std::fprintf(stderr, "open failed: %s\n", error.c_str());
    return 1;
  }
  const auto weights =
      gufo::models::ling32_air::LingWeights::Bind(*reader, &error);
  if (!weights.has_value()) {
    std::fprintf(stderr, "bind failed: %s\n", error.c_str());
    return 1;
  }
  if (bench_rows && std::ranges::any_of(prompt, [&](auto id) {
        return id >= weights->config.vocab_size;
      })) {
    std::fprintf(stderr, "benchmark token outside vocabulary\n");
    return 2;
  }
  gufo::models::ling32_air::LingQuantExperiment quant_experiment =
      gufo::models::ling32_air::LingQuantExperiment::kExact;
  if (quant_mode == "wmma")
    quant_experiment =
        gufo::models::ling32_air::LingQuantExperiment::kWmmaBatched;
  else if (quant_mode == "unified")
    quant_experiment =
        gufo::models::ling32_air::LingQuantExperiment::kUnifiedQ8;
  // A single untimed replay must cover history and all 64 candidates to
  // capture their routes. Do not increase production or normal test scratch.
  const auto replay_chunk =
      bench_rows && prompt.size() <= 4096 - kBenchMax
          ? static_cast<std::uint32_t>(prompt.size() + kBenchMax)
          : 0U;
  auto gpu = gufo::models::ling32_air::LingGpuModel::Load(
      *reader, *weights, context, &error, false, true, 1, quant_experiment,
      replay_chunk, {}, false,
      {.mla_decode_splits = split_kv, .mla_adaptive_decode = adaptive});
  if (!gpu) {
    std::fprintf(stderr, "gpu load failed: %s\n", error.c_str());
    return 1;
  }
  const auto& c = weights->config;
  std::printf("loaded %.2f GiB\n",
              static_cast<double>(gpu->UploadedBytes()) / (1ULL << 30));

  if (bench_rows) {
    bool ok = BenchmarkRows(*gpu, prompt);
    const auto stats = gpu->GetDispatchStats();
    const auto calls = stats.trial_mla_decode_calls;
    const auto short_calls = stats.trial_mla_decode_32_calls;
    const auto long_calls = stats.trial_mla_decode_40_calls;
    std::printf("split_calls=%llu split32_calls=%llu split40_calls=%llu\n",
                static_cast<unsigned long long>(calls),
                static_cast<unsigned long long>(short_calls),
                static_cast<unsigned long long>(long_calls));
    if (adaptive) {
      // The scalar control covers [history, history + kBenchMax].
      ok = ok && calls == short_calls + long_calls &&
           (short_calls != 0) == (prompt.size() < Trials::kLongDepth) &&
           (long_calls != 0) ==
               (prompt.size() + kBenchMax >= Trials::kLongDepth);
    } else {
      ok = ok && ((split_kv != 0) == (calls != 0)) &&
           short_calls == (split_kv == 32 ? calls : 0) &&
           long_calls == (split_kv == 40 ? calls : 0) &&
           stats.trial_mla_decode_64_calls == (split_kv == 64 ? calls : 0);
    }
    std::printf("verification rows vs AR (bit-exact): %s\n",
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
  }

  // ---- 1. Autoregressive greedy baseline ---------------------------------
  gpu->Reset();
  std::vector<float> logits;
  std::vector<std::uint32_t> ar;
  for (std::size_t i = 0; i < prompt.size(); ++i) {
    gpu->ForwardToken(prompt[i], static_cast<std::uint32_t>(i), &logits);
  }
  const auto prefill_end = std::chrono::steady_clock::now();
  while (ar.size() < max_new) {
    const auto next = Argmax(logits);
    ar.push_back(next);
    if (ar.size() >= max_new) {
      break;
    }
    gpu->ForwardToken(next,
                      static_cast<std::uint32_t>(prompt.size() + ar.size() - 1),
                      &logits);
  }
  const auto ar_end = std::chrono::steady_clock::now();
  const double ar_s =
      std::chrono::duration<double>(ar_end - prefill_end).count();
  std::printf("AR: %u tokens %.3f s = %.2f tok/s\n", max_new, ar_s,
              max_new / std::max(1e-9, ar_s));

  // ---- 2. KDA/MLA snapshot + rollback correctness --------------------------
  gpu->Reset();
  gpu->ResetMtp();
  std::vector<float> h;
  for (std::size_t i = 0; i < prompt.size(); ++i) {
    gpu->ForwardTokenWithHidden(prompt[i], static_cast<std::uint32_t>(i),
                                nullptr, &h);
  }
  const std::uint32_t snapshot_pos = static_cast<std::uint32_t>(prompt.size());
  gpu->SaveState(snapshot_pos);
  // Tentative suffix from the AR continuation (positions >= snapshot_pos).
  std::vector<std::vector<float>> tentative_hidden;
  std::uint32_t tentative_pos = snapshot_pos;
  const std::size_t tentative_count = std::min<std::size_t>(ar.size(), 4);
  for (std::size_t i = 0; i < tentative_count; ++i) {
    std::vector<float> hh;
    gpu->ForwardTokenWithHidden(ar[i], tentative_pos++, nullptr, &hh);
    tentative_hidden.push_back(std::move(hh));
  }
  gpu->RestoreState();
  bool rollback_ok = true;
  float rollback_worst = 0.0F;
  std::uint32_t replay_pos = snapshot_pos;
  for (std::size_t i = 0; i < tentative_count; ++i) {
    std::vector<float> hh;
    gpu->ForwardTokenWithHidden(ar[i], replay_pos++, nullptr, &hh);
    const float d = MaxAbsDiff(hh, tentative_hidden[i]);
    rollback_worst = std::max(rollback_worst, d);
    if (!std::isfinite(d) || d != 0.0F) {
      rollback_ok = false;
    }
  }
  std::printf(
      "rollback: %zu suffix tokens replay bit-exact (max|d| %.3g): %s\n",
      tentative_count, rollback_worst, rollback_ok ? "OK" : "FAIL");

  // ---- 3. Greedy MTP speculation through the core verifier ----------------
  const auto run_spec = [&](bool batched) {
    gpu->Reset();
    gpu->ResetMtp();
    auto draft =
        std::make_unique<gufo::models::ling32_air::LingMtpDraftBackend>(
            gpu.get(), draft_len);
    gufo::speculative::SpeculativeOptions opts;
    opts.max_draft_tokens = draft_len;
    opts.min_draft_tokens = 1;
    opts.initial_draft_tokens = draft_len;
    opts.enable_adaptive_draft_length = false;
    opts.use_batched_verification = batched;
    auto verifier = gufo::models::ling32_air::CreateLingSpeculativeVerifier(
        *gpu, std::move(draft), opts);
    gufo::speculative::GenerationOptions gen;
    gen.max_new_tokens = max_new;
    const auto start = std::chrono::steady_clock::now();
    auto out = verifier->Generate(prompt, gen, nullptr);
    const double s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    const auto& stats = verifier->GetStats();
    std::printf(
        "%s: %zu tokens %.3f s = %.2f tok/s, drafts %zu accepted %zu "
        "(%.3f)\n",
        batched ? "BATCH" : "SEQ  ", out.size(), s,
        out.size() / std::max(1e-9, s), stats.total_draft_tokens,
        stats.total_accepted_tokens,
        stats.total_draft_tokens == 0
            ? 0.0
            : static_cast<double>(stats.total_accepted_tokens) /
                  static_cast<double>(stats.total_draft_tokens));
    return out;
  };
  const auto spec_seq = run_spec(false);
  const auto spec_batch = run_spec(true);
  const bool seq_eq = SequencesEqual(ar, spec_seq);
  const bool batch_eq = SequencesEqual(ar, spec_batch);
  std::printf("greedy speculative (sequential) == AR: %s\n",
              seq_eq ? "PASS" : "FAIL");
  std::printf("greedy speculative (batched)    == AR: %s\n",
              batch_eq ? "PASS" : "FAIL");

  // ---- 4. Differential: scalar ForwardToken* vs batched ForwardRows --------
  // Reuse the loaded model. ForwardRows overwrites its output vectors: logits
  // hold only the last row unless `all_logits`, in which case they hold one
  // flattened vocab row per token; `hidden`, when requested, always holds the
  // flattened per-token post-output-norm state. Compare bit-exact against
  // scalar per-token forwards over ragged tail widths, nullable outputs, and
  // a snapshot rollback with a nonzero start position.
  const std::uint32_t vocab = c.vocab_size;
  const std::uint32_t hidden_n = c.hidden_size;
  bool rows_ok = true;
  float rows_worst = 0.0F;
  const auto check_exact = [&](const std::vector<float>& got, const float* want,
                               std::size_t want_n, const char* what) {
    if (got.size() != want_n) {
      rows_worst = INFINITY;
      rows_ok = false;
      std::printf("  %s: size mismatch got %zu want %zu\n", what, got.size(),
                  want_n);
      return;
    }
    float worst = 0.0F;
    for (std::size_t i = 0; i < want_n; ++i) {
      if (!std::isfinite(got[i]) || !std::isfinite(want[i])) {
        worst = INFINITY;
        break;
      }
      worst = std::max(worst, std::fabs(got[i] - want[i]));
    }
    rows_worst = std::max(rows_worst, worst);
    if (!std::isfinite(worst) ||
        std::memcmp(got.data(), want, want_n * sizeof(float)) != 0) {
      rows_ok = false;
      std::printf("  %s: max|d| %.3g\n", what, worst);
    }
  };

  // Deterministic token sequence cycled from the prompt + AR continuation so
  // every value is a valid vocabulary id.
  std::vector<std::uint32_t> pool = prompt;
  pool.insert(pool.end(), ar.begin(), ar.end());
  std::vector<std::uint32_t> seq(kRowsLen);
  for (std::uint32_t i = 0; i < kRowsLen; ++i) {
    seq[i] = pool[i % pool.size()];
  }

  // Scalar reference: one ForwardTokenWithHidden per position.
  std::vector<std::vector<float>> scalar_logits(kRowsLen);
  std::vector<std::vector<float>> scalar_hidden(kRowsLen);
  gpu->Reset();
  for (std::uint32_t i = 0; i < kRowsLen; ++i) {
    gpu->ForwardTokenWithHidden(seq[i], i, &scalar_logits[i],
                                &scalar_hidden[i]);
  }
  std::vector<float> ref_logits;
  std::vector<float> ref_hidden;
  ref_logits.reserve(static_cast<std::size_t>(kRowsLen) * vocab);
  ref_hidden.reserve(static_cast<std::size_t>(kRowsLen) * hidden_n);
  for (std::uint32_t i = 0; i < kRowsLen; ++i) {
    ref_logits.insert(ref_logits.end(), scalar_logits[i].begin(),
                      scalar_logits[i].end());
    ref_hidden.insert(ref_hidden.end(), scalar_hidden[i].begin(),
                      scalar_hidden[i].end());
  }

  // Ragged tail widths: the first `len` rows of a fresh batch must match the
  // scalar prefix bit-exactly, exercising every partial-tile tail.
  for (const std::uint32_t len : kRowsTailLens) {
    gpu->Reset();
    std::vector<float> batch_logits;
    std::vector<float> batch_hidden;
    gpu->ForwardRows(std::span<const std::uint32_t>(seq.data(), len), 0,
                     &batch_logits, &batch_hidden, /*all_logits=*/true, 0);
    check_exact(batch_logits, ref_logits.data(),
                static_cast<std::size_t>(len) * vocab, "tail logits");
    check_exact(batch_hidden, ref_hidden.data(),
                static_cast<std::size_t>(len) * hidden_n, "tail hidden");
  }

  // Last-row logits mode (all_logits=false) still returns the full flattened
  // hidden state.
  {
    gpu->Reset();
    std::vector<float> last_logits;
    std::vector<float> last_hidden;
    gpu->ForwardRows(seq, 0, &last_logits, &last_hidden,
                     /*all_logits=*/false, 0);
    check_exact(last_logits, scalar_logits.back().data(),
                scalar_logits.back().size(), "last-row logits");
    check_exact(last_hidden, ref_hidden.data(), ref_hidden.size(),
                "last-row hidden (all rows)");
  }

  // Nullable outputs: nullptr logits/hidden must still advance the state.
  {
    gpu->Reset();
    std::vector<float> batch_logits;
    gpu->ForwardRows(std::span<const std::uint32_t>(seq.data(), kRowsNullLen),
                     0, &batch_logits, nullptr, /*all_logits=*/true, 0);
    check_exact(batch_logits, ref_logits.data(),
                static_cast<std::size_t>(kRowsNullLen) * vocab,
                "nullable hidden (logits all rows)");
  }
  {
    gpu->Reset();
    std::vector<float> batch_hidden;
    gpu->ForwardRows(std::span<const std::uint32_t>(seq.data(), kRowsNullLen),
                     0, nullptr, &batch_hidden, /*all_logits=*/true, 0);
    check_exact(batch_hidden, ref_hidden.data(),
                static_cast<std::size_t>(kRowsNullLen) * hidden_n,
                "nullable logits with hidden");
  }
  {
    // Both outputs null: the call must not crash and must advance the
    // recurrent/KV state so the next scalar step matches the reference.
    gpu->Reset();
    gpu->ForwardRows(std::span<const std::uint32_t>(seq.data(), kRowsNullLen),
                     0, nullptr, nullptr, /*all_logits=*/false, 0);
    std::vector<float> next_logits;
    std::vector<float> next_hidden;
    gpu->ForwardTokenWithHidden(seq[kRowsNullLen], kRowsNullLen, &next_logits,
                                &next_hidden);
    check_exact(next_logits, scalar_logits[kRowsNullLen].data(),
                scalar_logits[kRowsNullLen].size(),
                "nullable outputs logits continuation");
    check_exact(next_hidden, scalar_hidden[kRowsNullLen].data(),
                scalar_hidden[kRowsNullLen].size(),
                "nullable outputs hidden continuation");
  }

  const auto input = std::span<const std::uint32_t>(seq);
  // A scheduler can split a prompt before a decode-ready frontier exists.
  {
    gpu->Reset();
    gpu->ResetMtp();
    auto draft =
        std::make_unique<gufo::models::ling32_air::LingMtpDraftBackend>(
            gpu.get(), draft_len);
    auto verifier = gufo::models::ling32_air::CreateLingSpeculativeVerifier(
        *gpu, std::move(draft), {});
    (void)verifier->Prime(input.first(2), false);
    (void)verifier->ExtendPrompt(input.subspan(2, 3), 2, false);
    if (!verifier->CopyLastTargetLogits().empty()) {
      std::fprintf(stderr, "unexpected intermediate prompt logits\n");
      return 1;
    }
    (void)verifier->ExtendPrompt(input.subspan(5, 2), 5, true);
    const auto row = verifier->CopyLastTargetLogits();
    check_exact(std::vector<float>(row.begin(), row.end()),
                scalar_logits[6].data(), vocab, "split prompt logits");
  }

  // Retention requests the correction before KDA replay. Exercise both
  // device argmax and sampled verification with host logits.
  enum class Rejection { kGreedy, kRetained, kSampled };
  for (const auto mode :
       {Rejection::kGreedy, Rejection::kRetained, Rejection::kSampled}) {
    const bool retain = mode != Rejection::kGreedy;
    const auto expected = Argmax(scalar_logits[1]);
    WrongDraft draft((expected + 1) % vocab);
    gufo::speculative::SpeculativeOptions opts;
    opts.use_batched_verification = true;
    opts.retain_frontier_logits = retain;
    auto verifier = gufo::models::ling32_air::CreateLingSpeculativeVerifier(
        *gpu, draft, opts);
    (void)verifier->Prime(input.first(1));
    std::vector<std::uint32_t> history{seq[0], seq[1]};
    gufo::sampling::SamplingConfig sampling;
    if (mode == Rejection::kSampled) {
      // Sample a singleton target distribution without taking the top-k=1
      // greedy shortcut. The wrong draft has zero target probability.
      sampling.temperature = 1.0F;
      sampling.top_k = 2;
      sampling.top_p = 0.1F;
      sampling.seed = 1;
    }
    gufo::sampling::SamplerState sampler(sampling, history);
    const auto step =
        verifier->VerifyStep(history, 1, seq[1], 156892, 2, sampler);
    if (step.draft_count != 1 || step.accepted_count != 0 ||
        step.next_token != expected) {
      std::fprintf(stderr, "failed to force draft rejection\n");
      return 1;
    }
    const auto row = verifier->CopyLastTargetLogits();
    check_exact(std::vector<float>(row.begin(), row.end()),
                scalar_logits[1].data(), vocab, "rejected draft frontier");
    check_exact(draft.committed_hidden, scalar_hidden[1].data(), hidden_n,
                "committed draft hidden");
    if (retain) {
      check_exact(step.next_token_logits, scalar_logits[1].data(), vocab,
                  "retained correction logits");
    }
    (void)verifier->AdvanceCommittedToken(seq[2], 2);
    const auto next = verifier->CopyLastTargetLogits();
    check_exact(std::vector<float>(next.begin(), next.end()),
                scalar_logits[2].data(), vocab, "post-rejection continuation");
  }

  // Reject after each possible accepted prefix. Overwrite the rejected row
  // with a different token and compare the next state against scalar history.
  for (unsigned keep = 1; keep < 5; ++keep) {
    gpu->Reset();
    gpu->ForwardPrompt(input.first(kRowsSnap), 0, nullptr);
    gpu->SaveState(kRowsSnap);
    auto tentative = std::vector<std::uint32_t>(input.begin() + kRowsSnap,
                                                input.begin() + kRowsSnap + 5);
    tentative[keep] = (tentative[keep] + 1) % vocab;
    std::vector<float> logits, hidden;
    gpu->ForwardRows(tentative, kRowsSnap, &logits, &hidden, true, 0, true);
    gpu->RestoreState(0, true);
    if (!gpu->CommitRecordedPrefix(input.subspan(kRowsSnap, keep), kRowsSnap,
                                   0)) {
      std::fprintf(stderr, "did not commit recorded rows\n");
      return 1;
    }
    const auto next = kRowsSnap + keep;
    gpu->ForwardTokenWithHidden(seq[next], next, &logits, &hidden);
    check_exact(logits, scalar_logits[next].data(), vocab,
                "partial commit logits");
    check_exact(hidden, scalar_hidden[next].data(), hidden_n,
                "partial commit hidden");
  }
  try {
    gpu->ForwardRows(input.first(2), context - 1, nullptr, nullptr, false);
    std::fprintf(stderr, "accepted context overflow\n");
    return 1;
  } catch (const std::out_of_range&) {
  }

  // Snapshot rollback with a nonzero start position: a tentative ForwardRows
  // suffix, restore, and replay must all be bit-exact against the scalar
  // continuation.
  {
    gpu->Reset();
    for (std::uint32_t i = 0; i < kRowsSnap; ++i) {
      gpu->ForwardToken(seq[i], i, nullptr);
    }
    gpu->SaveState(kRowsSnap);
    const auto suffix = std::span<const std::uint32_t>(seq.data() + kRowsSnap,
                                                       kRowsLen - kRowsSnap);
    std::vector<float> tent_logits;
    std::vector<float> tent_hidden;
    gpu->ForwardRows(suffix, kRowsSnap, &tent_logits, &tent_hidden,
                     /*all_logits=*/true, 0);
    gpu->RestoreState();
    std::vector<float> replay_logits;
    std::vector<float> replay_hidden;
    gpu->ForwardRows(suffix, kRowsSnap, &replay_logits, &replay_hidden,
                     /*all_logits=*/true, 0);
    check_exact(tent_logits, ref_logits.data() + kRowsSnap * vocab,
                static_cast<std::size_t>(kRowsLen - kRowsSnap) * vocab,
                "rollback tentative logits");
    check_exact(tent_hidden, ref_hidden.data() + kRowsSnap * hidden_n,
                static_cast<std::size_t>(kRowsLen - kRowsSnap) * hidden_n,
                "rollback tentative hidden");
    check_exact(replay_logits, tent_logits.data(), tent_logits.size(),
                "rollback replay logits");
    check_exact(replay_hidden, tent_hidden.data(), tent_hidden.size(),
                "rollback replay hidden");
  }

  std::printf(
      "differential scalar vs ForwardRows (bit-exact, max|d| %.3g): %s\n",
      rows_worst, rows_ok ? "PASS" : "FAIL");

  const bool ok = rollback_ok && seq_eq && batch_eq && rows_ok;
  std::printf("%s\n", ok ? "ALL PASS" : "FAIL");
  return ok ? 0 : 1;
}
