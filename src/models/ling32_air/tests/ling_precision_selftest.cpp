// Stage 0 measurement validation for Phase 5A.1. Runs repeated prefill+decode
// requests inside one process with explicit Reset, verifies bitwise
// determinism / cross-request isolation / request-order independence, and
// checks prefill-vs-decode position alignment. Tooling only.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "src/models/ling32_air/ling_gpu.hpp"
#include "src/models/ling32_air/ling_weights.hpp"

namespace {
using namespace gufo::models::ling32_air;

bool ReadTokens(const std::string& path, std::vector<std::uint32_t>* out) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return false;
  std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
  if (bytes.size() % sizeof(std::uint32_t) != 0)
    return false;
  out->resize(bytes.size() / sizeof(std::uint32_t));
  if (!bytes.empty())
    std::memcpy(out->data(), bytes.data(), bytes.size());
  return true;
}

struct Snapshot {
  std::vector<float> prompt_logits;
  std::vector<float> prompt_hidden;
  std::vector<float> decode_logits;
  std::vector<float> decode_hidden;
  std::vector<std::uint8_t> kda;
  std::vector<std::uint8_t> kv;
  std::vector<LingRouteSample> routes;
};

Snapshot RunRequest(LingGpuModel* gpu, const std::vector<std::uint32_t>& prompt,
                    const std::vector<std::uint32_t>& decode,
                    std::uint32_t decode_rows) {
  Snapshot s;
  gpu->Reset();
  gpu->SetRouteCapture(true);
  gpu->ForwardRows(prompt, 0, &s.prompt_logits, &s.prompt_hidden, true, 0,
                   false, nullptr, LingForwardPhase::kPrefill);
  s.routes = gpu->TakeRouteSamples();
  gpu->SetRouteCapture(false);
  const std::size_t vocab = gpu->config().vocab_size;
  std::vector<float> current(s.prompt_logits.end() - vocab,
                             s.prompt_logits.end());
  const std::uint32_t steps = std::min<std::uint32_t>(
      decode_rows, static_cast<std::uint32_t>(decode.size()));
  for (std::uint32_t i = 0; i < steps; ++i) {
    s.decode_logits.insert(s.decode_logits.end(), current.begin(),
                           current.end());
    std::vector<float> next_logits, next_hidden;
    gpu->ForwardTokenWithHidden(decode[i],
                                static_cast<std::uint32_t>(prompt.size() + i),
                                &next_logits, &next_hidden);
    s.decode_hidden.insert(s.decode_hidden.end(), next_hidden.begin(),
                           next_hidden.end());
    current = std::move(next_logits);
  }
  s.kda.resize(gpu->KdaStateBytes());
  gpu->CopyKdaStateOut(0, s.kda.data());
  const auto row_bytes = gpu->KvRowBytes();
  for (std::uint32_t il = 0; il < gpu->config().n_layer; ++il) {
    const auto slot = gpu->KvSlotForLayer(il);
    if (slot < 0)
      continue;
    const std::uint32_t rows = prompt.size() + steps;
    std::vector<std::byte> layer(static_cast<std::size_t>(rows) * row_bytes);
    gpu->CopyKvRowsOut(0, static_cast<std::uint32_t>(slot), 0, layer);
    s.kv.insert(
        s.kv.end(), reinterpret_cast<const std::uint8_t*>(layer.data()),
        reinterpret_cast<const std::uint8_t*>(layer.data()) + layer.size());
  }
  return s;
}

bool SameFloats(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         (a.empty() ||
          std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}
bool SameBytes(const std::vector<std::uint8_t>& a,
               const std::vector<std::uint8_t>& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size()) == 0);
}
double MaxAbs(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size())
    return 1e30;
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i)
    m = std::max(m, std::fabs(static_cast<double>(a[i]) - b[i]));
  return m;
}
bool SameRoutes(const std::vector<LingRouteSample>& a,
                const std::vector<LingRouteSample>& b) {
  if (a.size() != b.size())
    return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i].layer != b[i].layer || a[i].rows != b[i].rows ||
        a[i].experts != b[i].experts) {
      return false;
    }
    if (a[i].weights.size() != b[i].weights.size())
      return false;
    if (!a[i].weights.empty() &&
        std::memcmp(a[i].weights.data(), b[i].weights.data(),
                    a[i].weights.size() * sizeof(float)) != 0)
      return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, precision = "exact", tokens_path, decode_path;
  std::string out_path;
  std::uint32_t max_context = 128;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--model")
      model_path = next();
    else if (a == "--precision")
      precision = next();
    else if (a == "--tokens-bin")
      tokens_path = next();
    else if (a == "--decode-bin")
      decode_path = next();
    else if (a == "--out")
      out_path = next();
    else if (a == "--max-context")
      max_context = static_cast<std::uint32_t>(std::stoul(next()));
    else {
      std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
      return 2;
    }
  }
  if (model_path.empty() || tokens_path.empty() || out_path.empty()) {
    std::fprintf(stderr,
                 "usage: %s --model GGUF --precision NAME --tokens-bin FILE "
                 "[--decode-bin FILE] --out JSON [--max-context N]\n",
                 argv[0]);
    return 2;
  }
  std::string error;
  LingPrecisionPolicy policy;
  auto parsed = ParseLingPrecisionPolicy(precision, &error);
  if (!parsed) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 2;
  }
  policy = *parsed;
  std::vector<std::uint32_t> prompt, decode;
  if (!ReadTokens(tokens_path, &prompt) || prompt.empty()) {
    std::fprintf(stderr, "cannot read prompt tokens\n");
    return 2;
  }
  if (!decode_path.empty() && !ReadTokens(decode_path, &decode))
    return 2;
  if (decode.empty())
    decode = {prompt.back()};
  const std::uint32_t steps =
      static_cast<std::uint32_t>(std::min<std::size_t>(decode.size(), 8));
  auto reader = gufo::core::GgufReader::OpenFile(
      model_path, &error, {.allow_unsized_tensors = true});
  if (!reader) {
    std::fprintf(stderr, "open: %s\n", error.c_str());
    return 1;
  }
  const auto weights = LingWeights::Bind(*reader, &error);
  if (!weights) {
    std::fprintf(stderr, "bind: %s\n", error.c_str());
    return 1;
  }
  auto gpu =
      LingGpuModel::Load(*reader, *weights, max_context, &error, false, true, 1,
                         LingQuantExperiment::kExact, 0, policy, false);
  if (!gpu) {
    std::fprintf(stderr, "load: %s\n", error.c_str());
    return 1;
  }
  std::vector<std::uint32_t> prompt_b = prompt;
  std::reverse(prompt_b.begin(), prompt_b.end());
  const auto a1 = RunRequest(gpu.get(), prompt, decode, steps);
  const auto a2 = RunRequest(gpu.get(), prompt, decode, steps);
  const auto b1 = RunRequest(gpu.get(), prompt_b, decode, steps);
  const auto a3 = RunRequest(gpu.get(), prompt, decode, steps);
  const auto b2 = RunRequest(gpu.get(), prompt_b, decode, steps);

  // Prefill-vs-decode position alignment: prefill prompt then feed token at
  // pos=len(prompt), compared with a single prefill of prompt + that token
  // (frontier logits). Also compare hidden and KDA after the extra token.
  std::vector<std::uint32_t> extended = prompt;
  extended.push_back(decode[0]);
  gpu->Reset();
  std::vector<float> seq_logits, seq_hidden;
  gpu->ForwardRows(prompt, 0, nullptr, nullptr, false, 0, false, nullptr,
                   LingForwardPhase::kPrefill);
  std::vector<float> tok_logits, tok_hidden;
  gpu->ForwardTokenWithHidden(decode[0],
                              static_cast<std::uint32_t>(prompt.size()),
                              &tok_logits, &tok_hidden);
  gpu->Reset();
  gpu->ForwardRows(extended, 0, &seq_logits, &seq_hidden, true, 0, false,
                   nullptr, LingForwardPhase::kPrefill);
  const std::size_t vocab = gpu->config().vocab_size;
  const std::size_t width = gpu->config().hidden_size;
  std::vector<float> seq_frontier(seq_logits.end() - vocab, seq_logits.end());
  std::vector<float> seq_frontier_hidden(seq_hidden.end() - width,
                                         seq_hidden.end());
  const double align_logit_max = MaxAbs(tok_logits, seq_frontier);
  const double align_hidden_max = MaxAbs(tok_hidden, seq_frontier_hidden);
  std::uint32_t tok_top1 = 0, seq_top1 = 0;
  for (std::uint32_t i = 1; i < vocab; ++i) {
    if (tok_logits[i] > tok_logits[tok_top1])
      tok_top1 = i;
    if (seq_frontier[i] > seq_frontier[seq_top1])
      seq_top1 = i;
  }

  std::ofstream out(out_path);
  const auto report = [&](const char* name, const Snapshot& x,
                          const Snapshot& y, bool comma) {
    const bool ok = SameFloats(x.prompt_logits, y.prompt_logits) &&
                    SameFloats(x.prompt_hidden, y.prompt_hidden) &&
                    SameFloats(x.decode_logits, y.decode_logits) &&
                    SameFloats(x.decode_hidden, y.decode_hidden) &&
                    SameBytes(x.kda, y.kda) && SameBytes(x.kv, y.kv) &&
                    SameRoutes(x.routes, y.routes);
    out << "  \"" << name
        << "\": {\"bitwise_equal\": " << (ok ? "true" : "false")
        << ", \"prompt_logits_max_abs\": "
        << MaxAbs(x.prompt_logits, y.prompt_logits)
        << ", \"prompt_hidden_max_abs\": "
        << MaxAbs(x.prompt_hidden, y.prompt_hidden)
        << ", \"decode_logits_max_abs\": "
        << MaxAbs(x.decode_logits, y.decode_logits)
        << ", \"decode_hidden_max_abs\": "
        << MaxAbs(x.decode_hidden, y.decode_hidden)
        << ", \"kda_equal\": " << (SameBytes(x.kda, y.kda) ? "true" : "false")
        << ", \"kv_equal\": " << (SameBytes(x.kv, y.kv) ? "true" : "false")
        << ", \"routes_equal\": "
        << (SameRoutes(x.routes, y.routes) ? "true" : "false") << "}"
        << (comma ? ",\n" : "\n");
  };
  out << "{\n  \"policy\": \"" << policy.Canonical() << "\",\n"
      << "  \"prompt_tokens\": " << prompt.size() << ",\n"
      << "  \"decode_steps\": " << steps << ",\n"
      << "  \"determinism\": {\n";
  report("A_run1_vs_run2", a1, a2, true);
  report("A_fresh_vs_after_B", a1, a3, true);
  report("B_run1_vs_run2", b1, b2, false);
  out << "  },\n  \"prefill_decode_alignment\": {\n"
      << "    \"logits_max_abs\": " << align_logit_max << ",\n"
      << "    \"hidden_max_abs\": " << align_hidden_max << ",\n"
      << "    \"token_top1\": " << tok_top1 << ",\n"
      << "    \"sequence_top1\": " << seq_top1 << ",\n"
      << "    \"top1_equal\": " << (tok_top1 == seq_top1 ? "true" : "false")
      << "\n  }\n}\n";
  return 0;
}
