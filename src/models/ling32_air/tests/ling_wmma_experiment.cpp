// Isolated real-model WMMA / unified-Q8_1 experiment runner.
// Modes: exact (production FP32 activation path), wmma (Q8_1 + INT8 WMMA for
// batched rows, exact scalar decode), unified (Q8_1 + INT8 WMMA batched and
// scalar INT8 dot decode). Writes logits dumps and JSON timing records.
//
// Usage: ling_wmma_experiment --model GGUF --mode exact|wmma|unified \
//          --cases FILE --out DIR [--max-new N] [--dump-all] [--dump-last]

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/speculative_verifier.hpp>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "src/models/ling32_air/kernels/ling_q8_experiment.hpp"
#include "src/models/ling32_air/ling_gpu.hpp"
#include "src/models/ling32_air/ling_mtp_backend.hpp"
#include "src/models/ling32_air/ling_spec_verifier.hpp"
#include "src/models/ling32_air/ling_tokenizer.hpp"
#include "src/models/ling32_air/ling_weights.hpp"

namespace {

using namespace gufo::models::ling32_air;
namespace hip = gufo::models::ling32_air::hip;

std::uint32_t Argmax(std::span<const float> v) {
  std::uint32_t best = 0;
  for (std::uint32_t i = 1; i < v.size(); ++i)
    if (v[i] > v[best])
      best = i;
  return best;
}

double NowMs() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

struct Case {
  std::string name;
  std::vector<std::uint32_t> tokens;
};

struct ProbeLookupBackend final : gufo::speculative::IDraftBackend {
  explicit ProbeLookupBackend(std::vector<std::uint32_t> ref)
      : ref_(std::move(ref)) {}
  std::string_view Name() const noexcept override { return "ProbeLookup"; }
  bool RequiresTargetHiddenStates() const noexcept override { return true; }
  bool PrimeTargetContext(
      const gufo::speculative::DraftTargetContext&) override {
    return true;
  }
  void UpdateTargetHidden(std::span<const float>) override {}
  void AcceptFeedback(std::span<const gufo::sampling::TokenId>,
                      gufo::sampling::TokenId) override {}
  void Reset() noexcept override {}
  gufo::speculative::DraftProposal Propose(
      std::span<const gufo::sampling::TokenId>, std::uint32_t current_pos,
      std::uint32_t max_tokens) override {
    gufo::speculative::DraftProposal p;
    p.start_pos = current_pos;
    p.from_lookup = true;
    const std::uint32_t count = std::min<std::uint32_t>(
        {63, max_tokens,
         static_cast<std::uint32_t>(ref_.size() > current_pos + 1
                                        ? ref_.size() - current_pos - 1
                                        : 0)});
    for (std::uint32_t i = 0; i < count; ++i)
      p.tokens.push_back(ref_[current_pos + 1 + i]);
    return p;
  }

private:
  std::vector<std::uint32_t> ref_;
};

std::vector<Case> ReadCases(const std::string& path) {
  std::vector<Case> cases;
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error("cannot open cases file " + path);
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    const auto tab = line.find('\t');
    if (tab == std::string::npos)
      continue;
    Case c;
    c.name = line.substr(0, tab);
    std::stringstream ss(line.substr(tab + 1));
    std::string item;
    while (std::getline(ss, item, ','))
      if (!item.empty())
        c.tokens.push_back(static_cast<std::uint32_t>(std::stoul(item)));
    if (!c.tokens.empty())
      cases.push_back(std::move(c));
  }
  return cases;
}

std::vector<std::pair<std::string, std::vector<std::uint32_t>>> ReadTextCases(
    const std::string& path, const std::string& tokenizer_path) {
  std::vector<std::pair<std::string, std::vector<std::uint32_t>>> cases;
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error("cannot open text cases " + path);
  std::string error;
  auto tokenizer =
      LingTokenizer::CreateFromTokenizerJsonFile(tokenizer_path, &error);
  if (!tokenizer)
    throw std::runtime_error("tokenizer: " + error);
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    const auto tab = line.find('\t');
    if (tab == std::string::npos)
      continue;
    std::string text = line.substr(tab + 1);
    std::string unescaped;
    for (std::size_t i = 0; i < text.size(); ++i) {
      if (text[i] == '\\' && i + 1 < text.size()) {
        if (text[i + 1] == 'n') {
          unescaped.push_back('\n');
          ++i;
          continue;
        }
        if (text[i + 1] == 't') {
          unescaped.push_back('\t');
          ++i;
          continue;
        }
      }
      unescaped.push_back(text[i]);
    }
    auto ids = tokenizer->Encode(unescaped);
    if (!ids.empty())
      cases.emplace_back(line.substr(0, tab), std::move(ids));
  }
  return cases;
}

void WriteLogits(const std::string& dir, const Case& c,
                 std::uint32_t max_context, LingGpuModel& gpu, bool all_rows) {
  gpu.Reset();
  std::vector<float> logits;
  gpu.ForwardRows(c.tokens, 0, &logits, nullptr, all_rows, 0, false, nullptr,
                  LingForwardPhase::kPrefill);
  const std::string base = dir + "/" + c.name;
  {
    std::ofstream out(base + ".logits.f32", std::ios::binary);
    if (!all_rows) {
      out.write(reinterpret_cast<const char*>(logits.data()),
                static_cast<std::streamsize>(logits.size() * sizeof(float)));
    } else {
      out.write(reinterpret_cast<const char*>(logits.data()),
                static_cast<std::streamsize>(logits.size() * sizeof(float)));
    }
  }
  {
    std::ofstream out(base + ".tokens.txt");
    for (std::size_t i = 0; i < c.tokens.size(); ++i)
      out << (i ? "," : "") << c.tokens[i];
    out << "\n";
  }
  (void)max_context;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, mode_name = "exact", cases_path, out_dir = ".";
  std::uint32_t max_new = 16;
  std::uint32_t max_context = 512;
  std::uint32_t chunk_rows = 0;
  bool dump_all = false, dump_last = false;
  bool ar_only = false, profile = false;
  std::string forced_path;
  std::vector<std::uint32_t> forced_tokens;
  std::string route_text_path, route_out_path, tokenizer_path;
  std::string precision_name = "exact";
  bool have_dense = false, have_down = false;
  LingPrecisionChoice dense_choice = LingPrecisionChoice::kExact;
  LingPrecisionChoice down_choice = LingPrecisionChoice::kExact;
  bool profile_dispatch = false;
  bool have_exact_classes = false, have_exact_layers = false;
  bool force_expert_selective_fp16 = false;
  bool have_expert_exact_layers = false;
  std::uint32_t exact_class_mask = 0;
  LingLayerSelector exact_layers;
  LingLayerSelector expert_exact_layers;
  std::uint32_t selective_min_rows = 64;
  std::uint32_t expert_min_rows = 64;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--model")
      model_path = next();
    else if (a == "--mode")
      mode_name = next();
    else if (a == "--cases")
      cases_path = next();
    else if (a == "--out")
      out_dir = next();
    else if (a == "--max-new")
      max_new = static_cast<std::uint32_t>(std::stoul(next()));
    else if (a == "--max-context")
      max_context = static_cast<std::uint32_t>(std::stoul(next()));
    else if (a == "--chunk")
      chunk_rows = static_cast<std::uint32_t>(std::stoul(next()));
    else if (a == "--dump-all")
      dump_all = true;
    else if (a == "--dump-last")
      dump_last = true;
    else if (a == "--ar-only")
      ar_only = true;
    else if (a == "--profile")
      profile = true;
    else if (a == "--forced-tokens")
      forced_path = next();
    else if (a == "--route-text")
      route_text_path = next();
    else if (a == "--route-out")
      route_out_path = next();
    else if (a == "--tokenizer")
      tokenizer_path = next();
    else if (a == "--precision")
      precision_name = next();
    else if (a == "--ling-dense-prefill") {
      have_dense = true;
      const std::string value = next();
      if (value == "exact")
        dense_choice = LingPrecisionChoice::kExact;
      else if (value == "wmma-int8")
        dense_choice = LingPrecisionChoice::kWmmaInt8;
      else if (value == "wmma-fp16")
        dense_choice = LingPrecisionChoice::kWmmaFp16;
      else if (value == "selective")
        dense_choice = LingPrecisionChoice::kSelective;
      else {
        std::fprintf(stderr, "unknown --ling-dense-prefill %s\n",
                     value.c_str());
        return 2;
      }
    } else if (a == "--ling-expert-down") {
      have_down = true;
      const std::string value = next();
      if (value == "exact")
        down_choice = LingPrecisionChoice::kExact;
      else if (value == "wmma-int8")
        down_choice = LingPrecisionChoice::kWmmaInt8;
      else if (value == "wmma-fp16")
        down_choice = LingPrecisionChoice::kWmmaFp16;
      else if (value == "selective")
        down_choice = LingPrecisionChoice::kSelective;
      else if (value == "selective-fp16") {
        down_choice = LingPrecisionChoice::kSelective;
        force_expert_selective_fp16 = true;
      } else {
        std::fprintf(stderr, "unknown --ling-expert-down %s\n", value.c_str());
        return 2;
      }
    } else if (a == "--ling-expert-down-selective-fp16") {
      force_expert_selective_fp16 = true;
    } else if (a == "--ling-exact-classes") {
      have_exact_classes = true;
      std::string why;
      if (!ParseLingExactClasses(next(), &exact_class_mask, &why)) {
        std::fprintf(stderr, "%s\n", why.c_str());
        return 2;
      }
    } else if (a == "--ling-exact-layers") {
      have_exact_layers = true;
      std::string why;
      if (!ParseLingLayerSelector(next(), &exact_layers, &why)) {
        std::fprintf(stderr, "%s\n", why.c_str());
        return 2;
      }
    } else if (a == "--ling-expert-exact-layers") {
      have_expert_exact_layers = true;
      std::string why;
      if (!ParseLingLayerSelector(next(), &expert_exact_layers, &why)) {
        std::fprintf(stderr, "%s\n", why.c_str());
        return 2;
      }
    } else if (a == "--ling-selective-min-rows") {
      selective_min_rows = static_cast<std::uint32_t>(std::stoul(next()));
    } else if (a == "--ling-expert-min-rows") {
      expert_min_rows = static_cast<std::uint32_t>(std::stoul(next()));
    } else if (a == "--profile-dispatch")
      profile_dispatch = true;
  }
  if (model_path.empty() || cases_path.empty()) {
    std::fprintf(
        stderr,
        "usage: ling_wmma_experiment --model GGUF --mode "
        "exact|wmma|unified|phase --cases FILE --out DIR [--max-new N]\n");
    return 2;
  }
  if (!forced_path.empty()) {
    std::ifstream in(forced_path);
    std::string text((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
    for (char& ch : text)
      if (ch == ',' || ch == '\n' || ch == ' ' || ch == '\r')
        ch = ' ';
    std::stringstream ss(text);
    std::uint32_t id = 0;
    while (ss >> id)
      forced_tokens.push_back(id);
    if (forced_tokens.empty()) {
      std::fprintf(stderr, "empty forced token file %s\n", forced_path.c_str());
      return 2;
    }
  }
  LingQuantExperiment mode = LingQuantExperiment::kExact;
  if (mode_name == "wmma")
    mode = LingQuantExperiment::kWmmaBatched;
  else if (mode_name == "unified")
    mode = LingQuantExperiment::kUnifiedQ8;
  else if (mode_name == "phase")
    mode = LingQuantExperiment::kPhasePrecision;
  else if (mode_name != "exact") {
    std::fprintf(stderr, "unknown mode %s\n", mode_name.c_str());
    return 2;
  }
  std::string error;
  LingPrecisionPolicy policy;
  {
    auto parsed = ParseLingPrecisionPolicy(precision_name, &error);
    if (!parsed) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 2;
    }
    policy = *parsed;
  }
  if (have_dense)
    policy.dense_projections = dense_choice;
  if (have_down)
    policy.expert_down = down_choice;
  if (precision_name != "exact")
    mode_name = precision_name;
  else if (have_dense || have_down)
    mode_name = "custom";
  if (have_exact_classes)
    policy.dense_exact_class_mask = exact_class_mask;
  if (have_exact_layers)
    policy.dense_exact_layers = exact_layers;
  if (have_expert_exact_layers)
    policy.expert_exact_layers = expert_exact_layers;
  policy.selective_min_rows = selective_min_rows;
  policy.expert_selective_min_rows = expert_min_rows;
  if (force_expert_selective_fp16)
    policy.expert_down_selective_fp16 = true;
  auto reader = gufo::core::GgufReader::OpenFile(model_path, &error);
  if (!reader) {
    std::fprintf(stderr, "open: %s\n", error.c_str());
    return 1;
  }
  const auto weights = LingWeights::Bind(*reader, &error);
  if (!weights.has_value()) {
    std::fprintf(stderr, "bind: %s\n", error.c_str());
    return 1;
  }
  auto gpu =
      LingGpuModel::Load(*reader, *weights, max_context, &error, false, true, 1,
                         mode, chunk_rows, policy, profile_dispatch);
  if (!gpu) {
    std::fprintf(stderr, "load: %s\n", error.c_str());
    return 1;
  }
  if (!route_text_path.empty()) {
    if (route_out_path.empty())
      route_out_path = out_dir + "/routes.tsv";
    if (tokenizer_path.empty()) {
      if (const char* env = std::getenv("GUFO_LING32_TOKENIZER"))
        tokenizer_path = env;
    }
    if (tokenizer_path.empty()) {
      std::fprintf(stderr,
                   "--route-text needs --tokenizer or GUFO_LING32_TOKENIZER\n");
      return 2;
    }
    std::ofstream route_out(route_out_path);
    for (const auto& [name, tokens] :
         ReadTextCases(route_text_path, tokenizer_path)) {
      gpu->Reset();
      gpu->SetRouteCapture(true);
      gpu->ForwardRows(tokens, 0, nullptr, nullptr, false, 0, false, nullptr,
                       LingForwardPhase::kPrefill);
      for (const auto& sample : gpu->TakeRouteSamples()) {
        route_out << name << '\t' << sample.layer << '\t' << sample.rows
                  << '\t';
        for (std::size_t i = 0; i < sample.experts.size(); ++i)
          route_out << (i ? "," : "") << sample.experts[i];
        route_out << '\n';
      }
      std::printf("route case %s tokens=%zu\n", name.c_str(), tokens.size());
    }
    return 0;
  }
  auto cases = ReadCases(cases_path);
  std::ofstream json(out_dir + "/" + mode_name + ".jsonl");
  for (const auto& c : cases) {
    if (c.tokens.size() + max_new + 4 > max_context) {
      std::fprintf(stderr, "case %s exceeds max_context\n", c.name.c_str());
      continue;
    }
    // Prefill timing (last-row logits only).
    gpu->Reset();
    if (profile)
      hip::LaunchLingProfileMarker(1);
    std::vector<float> frontier;
    const double t0 = NowMs();
    gpu->ForwardRows(c.tokens, 0, &frontier, nullptr, false, 0, false, nullptr,
                     LingForwardPhase::kPrefill);
    const double prefill_ms = NowMs() - t0;
    if (profile)
      hip::LaunchLingProfileMarker(2);
    // AR greedy decode timing and tokens, or a fixed teacher-forced sequence
    // when --forced-tokens is supplied so every mode evaluates identical
    // routing histories.
    std::vector<std::uint32_t> ar_tokens = c.tokens;
    std::vector<float> logits = frontier;
    const double d0 = NowMs();
    std::vector<std::uint32_t> generated;
    if (!forced_tokens.empty()) {
      const std::uint32_t count =
          std::min<std::uint32_t>(max_new, forced_tokens.size());
      for (std::uint32_t i = 0; i < count; ++i) {
        generated.push_back(forced_tokens[i]);
        ar_tokens.push_back(forced_tokens[i]);
        if (i + 1 < count) {
          gpu->ForwardTokenWithHidden(
              forced_tokens[i], static_cast<std::uint32_t>(c.tokens.size() + i),
              &logits, nullptr, 0);
        }
      }
    } else {
      for (std::uint32_t i = 0; i < max_new; ++i) {
        const auto token = Argmax(logits);
        generated.push_back(token);
        ar_tokens.push_back(token);
        if (i + 1 < max_new) {
          gpu->ForwardTokenWithHidden(
              token, static_cast<std::uint32_t>(c.tokens.size() + i), &logits,
              nullptr, 0);
        }
      }
    }
    if (profile)
      hip::LaunchLingProfileMarker(3);
    const double ar_ms = NowMs() - d0;
    if (ar_only) {
      json << "{\"case\":\"" << c.name << "\",\"mode\":\"" << mode_name
           << "\",\"prompt_tokens\":" << c.tokens.size()
           << ",\"max_new\":" << max_new << ",\"prefill_ms\":" << prefill_ms
           << ",\"prefill_tps\":"
           << (prefill_ms > 0 ? c.tokens.size() * 1000.0 / prefill_ms : 0)
           << ",\"ar_decode_ms\":" << ar_ms << ",\"ar_decode_tps\":"
           << (ar_ms > 0 ? (max_new - 1) * 1000.0 / ar_ms : 0)
           << ",\"ar_tokens\":[";
      for (std::size_t i = 0; i < generated.size(); ++i)
        json << (i ? "," : "") << generated[i];
      json << "]}\n";
      json.flush();
      std::printf("%s %s prefill %.1f tok/s ar %.1f\n", mode_name.c_str(),
                  c.name.c_str(),
                  c.tokens.size() * 1000.0 / std::max(1e-6, prefill_ms),
                  (max_new - 1) * 1000.0 / std::max(1e-6, ar_ms));
      continue;
    }
    // MTP speculation.
    std::vector<std::uint32_t> mtp_out;
    std::size_t mtp_proposed = 0, mtp_accepted = 0;
    double mtp_ms = 0;
    {
      gpu->Reset();
      gpu->ResetMtp();
      auto draft = std::make_unique<LingMtpDraftBackend>(gpu.get(), 4, 0);
      gufo::speculative::SpeculativeOptions opts;
      opts.max_draft_tokens = 63;
      opts.min_draft_tokens = 1;
      opts.initial_draft_tokens = 63;
      opts.enable_adaptive_draft_length = false;
      opts.use_batched_verification = true;
      auto verifier =
          CreateLingSpeculativeVerifier(*gpu, std::move(draft), opts, 0);
      gufo::speculative::GenerationOptions gen;
      gen.max_new_tokens = max_new;
      const double m0 = NowMs();
      mtp_out = verifier->Generate(c.tokens, gen, nullptr);
      mtp_ms = NowMs() - m0;
      mtp_proposed = verifier->GetStats().total_draft_tokens;
      mtp_accepted = verifier->GetStats().total_accepted_tokens;
    }
    // Wide lookup verification timing: deterministic full-accept proposals
    // following this mode's own AR continuation.
    double lookup_ms = 0;
    std::size_t lookup_proposed = 0, lookup_accepted = 0;
    {
      gpu->Reset();
      gpu->ResetMtp();
      auto backend = std::make_unique<ProbeLookupBackend>(ar_tokens);
      gufo::speculative::SpeculativeOptions opts;
      opts.max_draft_tokens = 63;
      opts.min_draft_tokens = 1;
      opts.initial_draft_tokens = 63;
      opts.enable_adaptive_draft_length = false;
      opts.use_batched_verification = true;
      auto verifier =
          CreateLingSpeculativeVerifier(*gpu, std::move(backend), opts, 0);
      gufo::speculative::GenerationOptions gen;
      gen.max_new_tokens = max_new;
      const double l0 = NowMs();
      auto out = verifier->Generate(c.tokens, gen, nullptr);
      lookup_ms = NowMs() - l0;
      lookup_proposed = verifier->GetStats().total_draft_tokens;
      lookup_accepted = verifier->GetStats().total_accepted_tokens;
      if (out != generated) {
        std::fprintf(stderr, "lookup probe output mismatch on %s\n",
                     c.name.c_str());
      }
    }
    // Optional full/logit dumps for independent quality comparison.
    if (dump_all || dump_last || c.tokens.size() <= 10) {
      WriteLogits(out_dir, c, max_context, *gpu,
                  dump_all && c.tokens.size() <= 128);
    }
    json << "{\"case\":\"" << c.name << "\",\"mode\":\"" << mode_name
         << "\",\"prompt_tokens\":" << c.tokens.size()
         << ",\"max_new\":" << max_new << ",\"prefill_ms\":" << prefill_ms
         << ",\"prefill_tps\":"
         << (prefill_ms > 0 ? c.tokens.size() * 1000.0 / prefill_ms : 0)
         << ",\"ar_decode_ms\":" << ar_ms << ",\"ar_decode_tps\":"
         << (ar_ms > 0 ? (max_new - 1) * 1000.0 / ar_ms : 0)
         << ",\"mtp_ms\":" << mtp_ms
         << ",\"mtp_tps\":" << (mtp_ms > 0 ? max_new * 1000.0 / mtp_ms : 0)
         << ",\"mtp_proposed\":" << mtp_proposed
         << ",\"mtp_accepted\":" << mtp_accepted
         << ",\"lookup_ms\":" << lookup_ms << ",\"lookup_tps\":"
         << (lookup_ms > 0 ? max_new * 1000.0 / lookup_ms : 0)
         << ",\"lookup_proposed\":" << lookup_proposed
         << ",\"lookup_accepted\":" << lookup_accepted << ",\"ar_tokens\":[";
    for (std::size_t i = 0; i < generated.size(); ++i)
      json << (i ? "," : "") << generated[i];
    json << "],\"mtp_tokens\":[";
    for (std::size_t i = 0; i < mtp_out.size(); ++i)
      json << (i ? "," : "") << mtp_out[i];
    json << "]}\n";
    json.flush();
    std::printf("%s %s prefill %.1f tok/s ar %.1f mtp %.1f lookup %.1f\n",
                mode_name.c_str(), c.name.c_str(),
                c.tokens.size() * 1000.0 / std::max(1e-6, prefill_ms),
                (max_new - 1) * 1000.0 / std::max(1e-6, ar_ms),
                max_new * 1000.0 / std::max(1e-6, mtp_ms),
                max_new * 1000.0 / std::max(1e-6, lookup_ms));
  }
  const auto stats = gpu->GetDispatchStats();
  if (!gpu->PrecisionPolicy().IsExact() || profile_dispatch) {
    std::printf(
        "dispatch policy=%s exact=%llu wmma_int8=%llu wmma_fp16=%llu "
        "eligible=%llu executed=%llu fallback=%llu quant_calls=%llu "
        "quant_ms=%.3f fp16_casts=%llu fp16_ms=%.3f q8_scratch=%llu "
        "fp16_scratch=%llu expert_scratch=%llu expert_routes=%llu "
        "expert_groups=%llu\n",
        gpu->PrecisionPolicy().Canonical().c_str(),
        static_cast<unsigned long long>(stats.exact_kernel_invocations),
        static_cast<unsigned long long>(stats.wmma_int8_kernel_invocations),
        static_cast<unsigned long long>(stats.wmma_fp16_kernel_invocations),
        static_cast<unsigned long long>(stats.wmma_eligible_ops),
        static_cast<unsigned long long>(stats.wmma_executed_ops),
        static_cast<unsigned long long>(stats.fallback_ops),
        static_cast<unsigned long long>(stats.activation_quant_calls),
        stats.activation_quant_ms,
        static_cast<unsigned long long>(stats.activation_fp16_cast_calls),
        stats.activation_fp16_cast_ms,
        static_cast<unsigned long long>(stats.temporary_q8_scratch_bytes),
        static_cast<unsigned long long>(stats.temporary_fp16_scratch_bytes),
        static_cast<unsigned long long>(stats.temporary_expert_wmma_bytes),
        static_cast<unsigned long long>(stats.expert_down_route_count),
        static_cast<unsigned long long>(stats.expert_down_group_count));
    for (const auto& [reason, count] : stats.fallback_reasons) {
      std::printf("fallback %s=%llu\n", reason.c_str(),
                  static_cast<unsigned long long>(count));
    }
  }
  return 0;
}
