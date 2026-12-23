// End-to-end numerical validation probe for the experimental Ling precision
// policy. Runs one policy in a process (a 78 GiB model cannot be co-resident)
// and writes logits, hidden states, KDA/KV state, route samples and dispatch
// counters for comparison with an Exact run by
// tools/models/ling32_air/compare_precision.py.
//
// Usage:
//   ling32_precision_eval --model GGUF --precision NAME --tokens-bin FILE
//     [--decode-bin FILE] --out DIR [--max-context N] [--all-prompt-logits]
//     [--layer-capture 0,12,24,41] [--dump-routes] [--dump-state]
//     [--kv-mode full|edges|none] [--profile-dispatch] [--chunk N]
//     [--trial-gate-up MIN_HOT] [--trial-mla-prefill | --trial-mla-expanded]
//     [--trial-mla-decode SPLITS]
//   --trial-mla-adaptive replaces all fixed MLA options; decode is optional.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <iomanip>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/ling32_air/ling_gpu.hpp"
#include "src/models/ling32_air/ling_weights.hpp"
#include "src/models/ling32_air/tests/ling_mla_absorbed.hpp"
#include "src/models/ling32_air/tests/ling_mla_expanded.hpp"

namespace {

using namespace gufo::models::ling32_air;
using Clock = std::chrono::steady_clock;

// One evaluator load, seven trunk MLA slots on Air. Cap retained weights at
// 64 MiB; other slots use the same transient packing as the fixed trial.
struct MlaPackCache {
  struct Free {
    void operator()(test::ExpandedMlaWeights* p) const { (void)hipFree(p); }
  };
  static_assert(sizeof(test::ExpandedMlaWeights) == 8 * 1024 * 1024);
  std::array<std::unique_ptr<test::ExpandedMlaWeights, Free>, 8> layers;
  unsigned packed = 0;
};

void TrialMlaExpanded(const float* kb, const float* vb, const float* query,
                      const float* cache, unsigned pos, unsigned rows,
                      void* workspace, void* stats, float* out, unsigned slot,
                      void* pack_cache) {
  auto check = [](hipError_t status) {
    if (status != hipSuccess)
      throw std::runtime_error(std::string("expanded MLA: ") +
                               hipGetErrorString(status));
  };
  auto* scratch = static_cast<test::ExpandedMlaScratch*>(workspace);
  auto* packs = static_cast<MlaPackCache*>(pack_cache);
  auto* weights = &scratch->weights;
  if (packs && slot < packs->layers.size()) {
    // Lazy allocation and packing are included in the first forward. Pack
    // and use run on the same stream; later chunks reuse immutable weights.
    auto& layer = packs->layers[slot];
    if (!layer) {
      void* ptr = nullptr;
      check(hipMalloc(&ptr, sizeof(test::ExpandedMlaWeights)));
      layer.reset(static_cast<test::ExpandedMlaWeights*>(ptr));
      check(test::PackExpandedMla(kb, vb, layer.get()));
      ++packs->packed;
    }
    weights = layer.get();
  } else {
    check(test::PackExpandedMla(kb, vb, weights));
  }
  check(test::LaunchExpandedMlaWmma(query, cache, pos, rows, scratch,
                                    static_cast<float2*>(stats), out, weights));
}

bool Sync() {
  const auto status = hipDeviceSynchronize();
  if (status == hipSuccess)
    return true;
  std::fprintf(stderr, "HIP synchronization failed: %s\n",
               hipGetErrorString(status));
  return false;
}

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

bool WriteFloats(const std::string& path, const std::vector<float>& values) {
  std::ofstream out(path, std::ios::binary);
  if (!out)
    return false;
  if (!values.empty())
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(float)));
  return static_cast<bool>(out);
}

bool ParseU32List(const std::string& text, std::vector<std::uint32_t>* out) {
  std::stringstream ss(text);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (item.empty())
      continue;
    out->push_back(static_cast<std::uint32_t>(std::stoul(item)));
  }
  return !out->empty();
}

std::string ChoiceName(LingPrecisionChoice c) {
  switch (c) {
    case LingPrecisionChoice::kExact:
      return "exact";
    case LingPrecisionChoice::kWmmaInt8:
      return "wmma-int8";
    case LingPrecisionChoice::kWmmaFp16:
      return "wmma-fp16";
    case LingPrecisionChoice::kSelective:
      return "selective";
  }
  return "unknown";
}

bool ReadForcedRoutes(const std::string& path,
                      std::vector<LingForcedRoute>* out, std::string* error) {
  std::ifstream in(path);
  if (!in) {
    *error = "cannot open forced routes " + path;
    return false;
  }
  out->clear();
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty())
      continue;
    std::stringstream ss(line);
    LingForcedRoute r;
    std::string tok;
    std::vector<std::string> p;
    while (std::getline(ss, tok, '\t'))
      p.push_back(tok);
    if (p.size() < 5)
      continue;
    try {
      r.layer = static_cast<std::uint32_t>(std::stoul(p[0]));
      r.row = static_cast<std::uint32_t>(std::stoul(p[1]));
      r.slot = static_cast<std::uint32_t>(std::stoul(p[2]));
      r.expert = static_cast<std::uint32_t>(std::stoul(p[3]));
      r.weight = std::stof(p[4]);
    } catch (...) {
      *error = "invalid forced route line: " + line;
      return false;
    }
    out->push_back(r);
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path;
  std::string precision_name = "exact";
  std::string tokens_path, decode_path, out_dir = ".";
  std::uint32_t max_context = 0;
  std::uint32_t chunk_rows = 0;
  bool all_prompt_logits = false;
  bool dump_routes = false;
  bool dump_router_logits = true;
  bool dump_state = false;
  bool profile_dispatch = false;
  MlaPackCache mla_packs;
  bool adaptive = false;
  LingPrecisionTrials trials;
  bool have_dense = false, have_down = false;
  LingPrecisionChoice dense_choice = LingPrecisionChoice::kExact;
  LingPrecisionChoice down_choice = LingPrecisionChoice::kExact;
  std::vector<std::uint32_t> capture_layers;
  std::vector<std::uint32_t> projection_capture_layers;
  std::uint32_t projection_capture_rows = 0;
  std::string forced_routes_path;
  std::string forced_route_mode;
  bool have_exact_classes = false, have_exact_layers = false;
  bool force_expert_selective_fp16 = false;
  bool have_expert_exact_layers = false;
  std::uint32_t exact_class_mask = 0;
  LingLayerSelector exact_layers;
  LingLayerSelector expert_exact_layers;
  std::uint32_t selective_min_rows = 64;
  std::uint32_t expert_min_rows = 64;
  std::string kv_mode = "full";
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--model")
      model_path = next();
    else if (a == "--precision")
      precision_name = next();
    else if (a == "--tokens-bin")
      tokens_path = next();
    else if (a == "--decode-bin")
      decode_path = next();
    else if (a == "--out")
      out_dir = next();
    else if (a == "--max-context")
      max_context = static_cast<std::uint32_t>(std::stoul(next()));
    else if (a == "--chunk")
      chunk_rows = static_cast<std::uint32_t>(std::stoul(next()));
    else if (a == "--all-prompt-logits")
      all_prompt_logits = true;
    else if (a == "--dump-routes")
      dump_routes = true;
    else if (a == "--no-router-logits")
      dump_router_logits = false;
    else if (a == "--dump-state")
      dump_state = true;
    else if (a == "--profile-dispatch")
      profile_dispatch = true;
    else if (a == "--trial-mla-adaptive")
      adaptive = true;
    else if (a == "--trial-mla-prefill")
      trials.mla_prefill = test::LaunchAbsorbedMlaWmma;
    else if (a == "--trial-mla-expanded")
      trials.mla_expanded = TrialMlaExpanded;
    else if (a == "--trial-gate-up" || a == "--trial-mla-decode") {
      const bool gate = a == "--trial-gate-up";
      const unsigned max = gate ? 9U : LingPrecisionTrials::kMaxSplits;
      const auto text = next();
      unsigned n = 0;
      const auto end = text.data() + text.size();
      const auto [ptr, ec] = std::from_chars(text.data(), end, n);
      if (ec != std::errc{} || ptr != end || n == 0 || n > max) {
        std::fprintf(stderr, "%s requires an integer in [1,%u]\n", a.c_str(),
                     max);
        return 2;
      }
      if (gate)
        trials.gate_up_min_hot = n;
      else
        trials.mla_decode_splits = n;
    } else if (a == "--kv-mode")
      kv_mode = next();
    else if (a == "--layer-capture") {
      const auto text = next();
      if (!ParseU32List(text, &capture_layers)) {
        std::fprintf(stderr, "invalid --layer-capture list\n");
        return 2;
      }
    } else if (a == "--projection-capture") {
      const auto text = next();
      if (!ParseU32List(text, &projection_capture_layers)) {
        std::fprintf(stderr, "invalid --projection-capture list\n");
        return 2;
      }
      if (projection_capture_rows == 0)
        projection_capture_rows = 8;
    } else if (a == "--projection-capture-rows") {
      projection_capture_rows = static_cast<std::uint32_t>(std::stoul(next()));
    } else if (a == "--force-routes-file") {
      forced_routes_path = next();
    } else if (a == "--force-route-mode") {
      forced_route_mode = next();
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
    } else if (a == "--ling-dense-prefill") {
      have_dense = true;
      const auto value = next();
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
      const auto value = next();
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
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
      return 2;
    }
  }
  if (adaptive &&
      (trials.mla_prefill || trials.mla_expanded || trials.mla_decode_splits)) {
    std::fprintf(stderr, "--trial-mla-adaptive excludes fixed MLA trials\n");
    return 2;
  }
  if (trials.mla_prefill && trials.mla_expanded) {
    std::fprintf(stderr,
                 "--trial-mla-prefill and --trial-mla-expanded are "
                 "mutually exclusive\n");
    return 2;
  }
  if (model_path.empty() || tokens_path.empty()) {
    std::fprintf(stderr, "usage: %s --model GGUF --tokens-bin FILE ...\n",
                 argv[0]);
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
  std::vector<std::uint32_t> prompt, decode_tokens;
  if (!ReadTokens(tokens_path, &prompt) || prompt.empty()) {
    std::fprintf(stderr, "cannot read --tokens-bin %s\n", tokens_path.c_str());
    return 2;
  }
  if (!decode_path.empty() && !ReadTokens(decode_path, &decode_tokens)) {
    std::fprintf(stderr, "cannot read --decode-bin %s\n", decode_path.c_str());
    return 2;
  }
  if (trials.mla_decode_splits && decode_tokens.empty()) {
    std::fprintf(stderr, "--trial-mla-decode requires nonempty --decode-bin\n");
    return 2;
  }
  if (adaptive) {
    trials.mla_adaptive_absorbed = test::LaunchAbsorbedMlaWmma;
    trials.mla_expanded = TrialMlaExpanded;
    trials.mla_pack_cache = &mla_packs;
    if (!decode_tokens.empty()) {
      trials.mla_decode_splits = LingPrecisionTrials::kLongSplits;
      trials.mla_adaptive_decode = true;
    }
  }
  if (trials.mla_expanded)
    trials.mla_expanded_scratch_floats =
        sizeof(test::ExpandedMlaScratch) / sizeof(float);
  if (max_context == 0) {
    max_context =
        static_cast<std::uint32_t>(prompt.size() + decode_tokens.size() + 8);
  }
  auto reader = gufo::core::GgufReader::OpenFile(
      model_path, &error, {.allow_unsized_tensors = true});
  if (!reader) {
    std::fprintf(stderr, "open failed: %s\n", error.c_str());
    return 1;
  }
  const auto weights = LingWeights::Bind(*reader, &error);
  if (!weights.has_value()) {
    std::fprintf(stderr, "bind failed: %s\n", error.c_str());
    return 1;
  }
  auto gpu = LingGpuModel::Load(*reader, *weights, max_context, &error, false,
                                true, 1, LingQuantExperiment::kExact,
                                chunk_rows, policy, profile_dispatch, trials);
  if (!gpu) {
    std::fprintf(stderr, "load failed: %s\n", error.c_str());
    return 1;
  }
  gpu->Reset();
  std::vector<std::uint32_t> layers_to_capture = capture_layers;
  if (!layers_to_capture.empty())
    gpu->SetLayerCapture(layers_to_capture);
  if (!projection_capture_layers.empty())
    gpu->SetProjectionCapture(projection_capture_layers,
                              projection_capture_rows);
  if (!forced_routes_path.empty()) {
    std::vector<LingForcedRoute> forced;
    std::string why;
    if (!ReadForcedRoutes(forced_routes_path, &forced, &why)) {
      std::fprintf(stderr, "%s\n", why.c_str());
      return 2;
    }
    if (forced_route_mode == "m2") {
      gpu->SetForcedRoutes(forced, true);
    } else if (forced_route_mode == "m3") {
      gpu->SetForcedRoutes(forced, false);
    } else {
      std::fprintf(stderr,
                   "--force-routes-file requires --force-route-mode m2|m3\n");
      return 2;
    }
  }
  if (dump_routes)
    gpu->SetRouteCapture(true);

  std::vector<float> prompt_logits;
  std::vector<float> prompt_hidden;
  const std::uint32_t positions =
      static_cast<std::uint32_t>(prompt.size() + decode_tokens.size());
  // Validate ranges before any output is written.
  if (positions < prompt.size() || positions > max_context ||
      std::ranges::any_of(
          prompt, [&](auto t) { return t >= gpu->config().vocab_size; }) ||
      std::ranges::any_of(decode_tokens, [&](auto t) {
        return t >= gpu->config().vocab_size;
      })) {
    std::fprintf(stderr, "tokens or positions outside context vocabulary\n");
    return 2;
  }
  // Wall time for the forced forwards including requested captures and
  // downloads, excluding setup, state dumps, file I/O and history assembly.
  // ForwardRows can enqueue frontier copies after its final download.
  if (!Sync())
    return 1;
  const auto pp_start = Clock::now();
  try {
    gpu->ForwardRows(prompt, 0, &prompt_logits, &prompt_hidden,
                     all_prompt_logits, 0, false, nullptr,
                     LingForwardPhase::kPrefill);
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "prefill failed: %s\n", ex.what());
    return 1;
  }
  if (!Sync())
    return 1;
  const double pp_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - pp_start)
          .count();
  if (!WriteFloats(out_dir + "/prompt_logits.f32", prompt_logits)) {
    std::fprintf(stderr, "cannot write prompt logits\n");
    return 1;
  }
  // `prompt_hidden` holds all rows if rows > 1? ForwardRows always fills the
  // requested hidden output with every row; keep the frontier row only.
  const std::size_t hidden_size = gpu->config().hidden_size;
  if (prompt_hidden.size() >= hidden_size) {
    std::vector<float> frontier(prompt_hidden.end() - hidden_size,
                                prompt_hidden.end());
    if (!WriteFloats(out_dir + "/prompt_last_hidden.f32", frontier)) {
      std::fprintf(stderr, "cannot write prompt hidden\n");
      return 1;
    }
  }
  if (!projection_capture_layers.empty()) {
    const auto captures = gpu->TakeProjectionCaptures();
    std::ofstream manifest(out_dir + "/projection_captures.json");
    manifest << "[\n";
    for (std::size_t i = 0; i < captures.size(); ++i) {
      const auto& c = captures[i];
      const std::string file =
          "projection_" + std::to_string(i) + "_l" + std::to_string(c.layer) +
          "_" + std::string(LingProjectionClassName(c.cls)) + "_" + c.name +
          "_inv" + std::to_string(c.invocation) + ".f32";
      if (!WriteFloats(out_dir + "/" + file, c.inputs)) {
        std::fprintf(stderr, "cannot write projection capture\n");
        return 1;
      }
      manifest << (i ? ",\n" : "") << "  {\"index\": " << i << ", \"file\": \""
               << file << "\", \"layer\": " << c.layer << ", \"class\": \""
               << LingProjectionClassName(c.cls) << "\", \"name\": \"" << c.name
               << "\", \"rows\": " << c.rows
               << ", \"captured_rows\": " << c.captured_rows
               << ", \"k\": " << c.k << ", \"m\": " << c.m
               << ", \"weight_type\": " << c.weight_type
               << ", \"invocation\": " << c.invocation
               << ", \"tensor_bytes\": " << c.tensor_bytes << "}";
    }
    manifest << "\n]\n";
  }
  auto write_state = [&](const std::string& tag) -> bool {
    if (!dump_state)
      return true;
    const std::size_t kda_bytes = gpu->KdaStateBytes();
    std::vector<std::uint8_t> kda(kda_bytes);
    gpu->CopyKdaStateOut(0, kda.data());
    std::ofstream kda_out(out_dir + "/kda_" + tag + ".bin", std::ios::binary);
    kda_out.write(reinterpret_cast<const char*>(kda.data()),
                  static_cast<std::streamsize>(kda.size()));
    if (!kda_out)
      return false;
    if (kv_mode == "none")
      return true;
    const std::uint32_t rows = static_cast<std::uint32_t>(
        tag == "prefill" ? prompt.size() : positions);
    const std::size_t row_bytes = gpu->KvRowBytes();
    for (std::uint32_t il = 0; il < gpu->config().n_layer; ++il) {
      const auto slot = gpu->KvSlotForLayer(il);
      if (slot < 0)
        continue;
      std::vector<std::uint32_t> wanted;
      if (kv_mode == "full" && rows <= 4096) {
        wanted.resize(rows);
        for (std::uint32_t r = 0; r < rows; ++r)
          wanted[r] = r;
      } else {
        wanted = {0};
        if (rows > 1)
          wanted.push_back(rows / 2);
        if (rows > 2)
          wanted.push_back(rows - 1);
      }
      for (const auto r : wanted) {
        std::vector<std::byte> row(row_bytes);
        gpu->CopyKvRowsOut(0, static_cast<std::uint32_t>(slot), r, row);
        std::ofstream kv_out(out_dir + "/kv_" + tag + "_l" +
                                 std::to_string(il) + "_r" + std::to_string(r) +
                                 ".bin",
                             std::ios::binary);
        kv_out.write(reinterpret_cast<const char*>(row.data()),
                     static_cast<std::streamsize>(row.size()));
        if (!kv_out)
          return false;
      }
    }
    return true;
  };
  if (!write_state("prefill")) {
    std::fprintf(stderr, "cannot write prefill state\n");
    return 1;
  }
  gpu->ClearForcedRoutes();
  if (dump_routes) {
    const auto samples = gpu->TakeRouteSamples();
    gpu->SetRouteCapture(false);
    std::ofstream routes(out_dir + "/routes.tsv");
    for (const auto& sample : samples) {
      const std::size_t used =
          static_cast<std::size_t>(sample.rows) * gpu->config().n_expert_used;
      for (std::size_t i = 0; i < used && i < sample.experts.size(); ++i) {
        const auto row = i / gpu->config().n_expert_used;
        const auto slot = i % gpu->config().n_expert_used;
        routes << sample.layer << '\t' << row << '\t' << slot << '\t'
               << sample.experts[i] << '\t'
               << (i < sample.weights.size() ? sample.weights[i] : 0.0F)
               << '\n';
      }
      if (dump_router_logits && !sample.router_logits.empty()) {
        std::ofstream rl(out_dir + "/router_logits_l" +
                             std::to_string(sample.layer) + ".f32",
                         std::ios::binary);
        rl.write(reinterpret_cast<const char*>(sample.router_logits.data()),
                 static_cast<std::streamsize>(sample.router_logits.size() *
                                              sizeof(float)));
      }
    }
  }
  std::vector<float> current_logits(
      prompt_logits.end() - gpu->config().vocab_size, prompt_logits.end());
  std::vector<float> decode_logits;
  std::vector<float> decode_hidden, next_hidden;
  Clock::duration tg_time{};
  for (std::size_t i = 0; i < decode_tokens.size(); ++i) {
    decode_logits.insert(decode_logits.end(), current_logits.begin(),
                         current_logits.end());
    // Both downloads are synchronous. Count every forced input, including
    // the last one which predicts final_logits rather than a scored token.
    const auto start = Clock::now();
    gpu->ForwardTokenWithHidden(decode_tokens[i],
                                static_cast<std::uint32_t>(prompt.size() + i),
                                &current_logits, &next_hidden);
    tg_time += Clock::now() - start;
    decode_hidden.insert(decode_hidden.end(), next_hidden.begin(),
                         next_hidden.end());
  }
  const double tg_ms =
      std::chrono::duration<double, std::milli>(tg_time).count();
  auto write_tokens = [&](const std::string& path,
                          const std::vector<std::uint32_t>& tokens) {
    std::ofstream out(path, std::ios::binary);
    if (!tokens.empty())
      out.write(
          reinterpret_cast<const char*>(tokens.data()),
          static_cast<std::streamsize>(tokens.size() * sizeof(std::uint32_t)));
    return static_cast<bool>(out);
  };
  if (!write_tokens(out_dir + "/prompt_tokens.bin", prompt) ||
      !write_tokens(out_dir + "/decode_tokens.bin", decode_tokens)) {
    std::fprintf(stderr, "cannot write token ids\n");
    return 1;
  }
  if (!decode_tokens.empty() && !write_state("decode")) {
    std::fprintf(stderr, "cannot write decode state\n");
    return 1;
  }
  if (!WriteFloats(out_dir + "/decode_logits.f32", decode_logits) ||
      !WriteFloats(out_dir + "/decode_hidden.f32", decode_hidden) ||
      !WriteFloats(out_dir + "/final_logits.f32", current_logits)) {
    std::fprintf(stderr, "cannot write decode outputs\n");
    return 1;
  }
  if (!layers_to_capture.empty()) {
    const auto captures = gpu->TakeLayerCaptures();
    for (std::size_t i = 0; i < captures.size(); ++i) {
      const auto path = out_dir + "/layer_capture_" + std::to_string(i) + "_l" +
                        std::to_string(captures[i].layer) + "_rows" +
                        std::to_string(captures[i].rows) + ".f32";
      if (!WriteFloats(path, captures[i].values)) {
        std::fprintf(stderr, "cannot write layer capture %zu\n", i);
        return 1;
      }
    }
  }
  const auto stats = gpu->GetDispatchStats();
  std::string label = policy.Canonical();
  if (trials.gate_up_min_hot)
    label += ",trial_gate_up=" + std::to_string(trials.gate_up_min_hot);
  if (trials.mla_prefill)
    label += ",trial_mla_prefill=absorbed-wmma";
  if (adaptive)
    label += ",trial_mla_adaptive=true";
  else if (trials.mla_expanded)
    label += ",trial_mla_expanded=expanded-wmma";
  if (!adaptive && trials.mla_decode_splits)
    label += ",trial_mla_decode=" + std::to_string(trials.mla_decode_splits);
  std::ofstream meta(out_dir + "/meta.json");
  meta << std::setprecision(12) << "{\n"
       << "  \"policy\": \"" << label << "\",\n"
       << "  \"base_policy\": \"" << policy.Canonical() << "\",\n"
       << "  \"trial_gate_up_min_hot\": " << trials.gate_up_min_hot << ",\n"
       << "  \"trial_mla_adaptive\": " << (adaptive ? "true" : "false") << ",\n"
       << "  \"trial_mla_expanded_min_rows\": "
       << (adaptive ? LingPrecisionTrials::kExpandedMinRows : 0) << ",\n"
       << "  \"trial_mla_long_depth\": "
       << (adaptive ? LingPrecisionTrials::kLongDepth : 0) << ",\n"
       << "  \"trial_mla_short_splits\": "
       << (adaptive ? LingPrecisionTrials::kShortSplits : 0) << ",\n"
       << "  \"trial_mla_long_splits\": "
       << (adaptive ? LingPrecisionTrials::kLongSplits : 0) << ",\n"
       << "  \"trial_mla_prefill\": " << (trials.mla_prefill ? "true" : "false")
       << ",\n"
       << "  \"trial_mla_expanded\": "
       << (!adaptive && trials.mla_expanded ? "true" : "false") << ",\n"
       << "  \"trial_mla_decode_splits\": "
       << (adaptive ? 0 : trials.mla_decode_splits) << ",\n"
       << "  \"chunk_rows\": " << gpu->MaxChunkRows() << ",\n"
       << "  \"timing_scope\": \"forced forward wall time including "
          "downloads\",\n"
       << "  \"profile_dispatch\": " << (profile_dispatch ? "true" : "false")
       << ",\n"
       << "  \"dump_routes\": " << (dump_routes ? "true" : "false") << ",\n"
       << "  \"pp_ms\": " << pp_ms << ",\n"
       << "  \"tg_ms\": " << tg_ms << ",\n"
       << "  \"pp_tps\": " << (pp_ms > 0 ? prompt.size() * 1000.0 / pp_ms : 0)
       << ",\n"
       << "  \"tg_tps\": "
       << (tg_ms > 0 ? decode_tokens.size() * 1000.0 / tg_ms : 0) << ",\n"
       << "  \"dense\": \"" << ChoiceName(policy.dense_projections) << "\",\n"
       << "  \"expert_down\": \"" << ChoiceName(policy.expert_down) << "\",\n"
       << "  \"prompt_tokens\": " << prompt.size() << ",\n"
       << "  \"decode_tokens\": " << decode_tokens.size() << ",\n"
       << "  \"prompt_logits_rows\": "
       << (all_prompt_logits ? prompt.size() : 1) << ",\n"
       << "  \"hidden_size\": " << hidden_size << ",\n"
       << "  \"vocab_size\": " << gpu->config().vocab_size << ",\n"
       << "  \"max_context\": " << max_context << ",\n"
       << "  \"uploaded_bytes\": " << gpu->UploadedBytes() << ",\n"
       << "  \"kda_state_bytes\": " << gpu->KdaStateBytes() << ",\n"
       << "  \"kv_row_bytes\": " << gpu->KvRowBytes() << ",\n"
       << "  \"dispatch\": {\n"
       << "    \"trial_gate_up_calls\": " << stats.trial_gate_up_calls << ",\n"
       << "    \"trial_mla_prefill_calls\": " << stats.trial_mla_prefill_calls
       << ",\n"
       << "    \"trial_mla_expanded_calls\": " << stats.trial_mla_expanded_calls
       << ",\n"
       << "    \"trial_mla_packed_layers\": " << mla_packs.packed << ",\n"
       << "    \"trial_mla_packed_bytes\": "
       << mla_packs.packed * sizeof(test::ExpandedMlaWeights) << ",\n"
       << "    \"trial_mla_decode_calls\": " << stats.trial_mla_decode_calls
       << ",\n"
       << "    \"trial_mla_decode_32_calls\": "
       << stats.trial_mla_decode_32_calls << ",\n"
       << "    \"trial_mla_decode_40_calls\": "
       << stats.trial_mla_decode_40_calls << ",\n"
       << "    \"trial_mla_decode_64_calls\": "
       << stats.trial_mla_decode_64_calls << ",\n"
       << "    \"exact\": " << stats.exact_kernel_invocations << ",\n"
       << "    \"wmma_int8\": " << stats.wmma_int8_kernel_invocations << ",\n"
       << "    \"wmma_fp16\": " << stats.wmma_fp16_kernel_invocations << ",\n"
       << "    \"eligible\": " << stats.wmma_eligible_ops << ",\n"
       << "    \"executed\": " << stats.wmma_executed_ops << ",\n"
       << "    \"fallback\": " << stats.fallback_ops << ",\n"
       << "    \"quant_calls\": " << stats.activation_quant_calls << ",\n"
       << "    \"quant_bytes\": " << stats.activation_quant_bytes << ",\n"
       << "    \"quant_ms\": " << stats.activation_quant_ms << ",\n"
       << "    \"fp16_cast_calls\": " << stats.activation_fp16_cast_calls
       << ",\n"
       << "    \"fp16_cast_bytes\": " << stats.activation_fp16_cast_bytes
       << ",\n"
       << "    \"fp16_cast_ms\": " << stats.activation_fp16_cast_ms << ",\n"
       << "    \"q8_scratch_bytes\": " << stats.temporary_q8_scratch_bytes
       << ",\n"
       << "    \"fp16_scratch_bytes\": " << stats.temporary_fp16_scratch_bytes
       << ",\n"
       << "    \"expert_scratch_bytes\": " << stats.temporary_expert_wmma_bytes
       << ",\n"
       << "    \"expert_routes\": " << stats.expert_down_route_count << ",\n"
       << "    \"expert_groups\": " << stats.expert_down_group_count << ",\n"
       << "    \"fallback_reasons\": {";
  bool first = true;
  for (const auto& [reason, count] : stats.fallback_reasons) {
    meta << (first ? "" : ",") << "\"" << reason << "\": " << count;
    first = false;
  }
  meta << "}\n  }\n}\n";
  meta.close();
  if (!meta) {
    std::fprintf(stderr, "cannot write meta.json\n");
    return 1;
  }
  return 0;
}
