// Stage 4 state intervention probe (S0-S3): injects a chosen KDA recurrent
// state and MLA KV cache at the prefill boundary, then runs exact
// teacher-forced decode and writes logits/hidden/state for causal comparison.
// Diagnostic tooling only; not part of the serving path.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <iterator>
#include <map>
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
  if (bytes.size() % 4 != 0)
    return false;
  out->resize(bytes.size() / 4);
  if (!out->empty())
    std::memcpy(out->data(), bytes.data(), bytes.size());
  return true;
}

bool ReadBytes(const std::string& path, std::vector<std::uint8_t>* out) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return false;
  out->assign(std::istreambuf_iterator<char>(in),
              std::istreambuf_iterator<char>());
  return true;
}

bool WriteFloats(const std::string& path, const std::vector<float>& v) {
  std::ofstream out(path, std::ios::binary);
  if (!v.empty())
    out.write(reinterpret_cast<const char*>(v.data()),
              static_cast<std::streamsize>(v.size() * sizeof(float)));
  return static_cast<bool>(out);
}

bool WriteBytes(const std::string& path, const std::vector<std::uint8_t>& v) {
  std::ofstream out(path, std::ios::binary);
  if (!v.empty())
    out.write(reinterpret_cast<const char*>(v.data()),
              static_cast<std::streamsize>(v.size()));
  return static_cast<bool>(out);
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, exact_dir, candidate_dir, decode_path, out_dir;
  std::string variants = "s0,s1,s2,s3";
  std::uint32_t prompt_len = 0;
  std::uint32_t max_context = 128;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--model")
      model_path = next();
    else if (a == "--exact-dir")
      exact_dir = next();
    else if (a == "--candidate-dir")
      candidate_dir = next();
    else if (a == "--decode-bin")
      decode_path = next();
    else if (a == "--out")
      out_dir = next();
    else if (a == "--prompt-len")
      prompt_len = static_cast<std::uint32_t>(std::stoul(next()));
    else if (a == "--max-context")
      max_context = static_cast<std::uint32_t>(std::stoul(next()));
    else if (a == "--variants")
      variants = next();
    else {
      std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
      return 2;
    }
  }
  if (model_path.empty() || exact_dir.empty() || candidate_dir.empty() ||
      decode_path.empty() || out_dir.empty() || prompt_len == 0) {
    std::fprintf(stderr,
                 "usage: %s --model GGUF --exact-dir DIR --candidate-dir DIR "
                 "--decode-bin FILE --out DIR --prompt-len N "
                 "[--variants s0,s1,s2,s3] [--max-context N]\n",
                 argv[0]);
    return 2;
  }
  std::vector<std::uint32_t> decode;
  if (!ReadTokens(decode_path, &decode) || decode.size() < 2) {
    std::fprintf(stderr, "cannot read decode tokens (need >=2)\n");
    return 2;
  }
  std::string error;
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
  LingPrecisionPolicy exact_policy;
  auto gpu =
      LingGpuModel::Load(*reader, *weights, max_context, &error, false, true, 1,
                         LingQuantExperiment::kExact, 0, exact_policy, false);
  if (!gpu) {
    std::fprintf(stderr, "load: %s\n", error.c_str());
    return 1;
  }
  const std::uint32_t n_layer = gpu->config().n_layer;
  const std::size_t row_bytes = gpu->KvRowBytes();
  std::filesystem::create_directories(out_dir);
  std::map<std::string, std::pair<std::string, std::string>> sources = {
      {"s0", {exact_dir, exact_dir}},
      {"s1", {candidate_dir, candidate_dir}},
      {"s2", {exact_dir, candidate_dir}},
      {"s3", {candidate_dir, exact_dir}},
  };
  std::stringstream variant_ss(variants);
  std::string variant;
  while (std::getline(variant_ss, variant, ',')) {
    if (variant.empty())
      continue;
    auto it = sources.find(variant);
    if (it == sources.end()) {
      std::fprintf(stderr, "unknown variant %s\n", variant.c_str());
      return 2;
    }
    const std::string kda_dir = it->second.first;
    const std::string kv_dir = it->second.second;
    gpu->Reset();
    std::vector<std::uint8_t> kda;
    if (!ReadBytes(kda_dir + "/kda_prefill.bin", &kda) ||
        kda.size() != gpu->KdaStateBytes()) {
      std::fprintf(stderr, "bad KDA state for %s\n", variant.c_str());
      return 1;
    }
    gpu->CopyKdaStateIn(0, kda.data());
    for (std::uint32_t il = 0; il < n_layer; ++il) {
      const auto slot = gpu->KvSlotForLayer(il);
      if (slot < 0)
        continue;
      std::vector<std::uint8_t> layer(static_cast<std::size_t>(prompt_len) *
                                      row_bytes);
      for (std::uint32_t r = 0; r < prompt_len; ++r) {
        std::vector<std::uint8_t> row;
        const std::string path = kv_dir + "/kv_prefill_l" + std::to_string(il) +
                                 "_r" + std::to_string(r) + ".bin";
        if (!ReadBytes(path, &row) || row.size() != row_bytes) {
          std::fprintf(stderr, "missing/bad KV row %s\n", path.c_str());
          return 1;
        }
        std::memcpy(layer.data() + static_cast<std::size_t>(r) * row_bytes,
                    row.data(), row_bytes);
      }
      gpu->CopyKvRowsIn(
          0, static_cast<std::uint32_t>(slot), 0,
          std::span<const std::byte>(
              reinterpret_cast<const std::byte*>(layer.data()), layer.size()));
    }
    const std::string prefix = out_dir + "/" + variant;
    std::vector<std::uint8_t> boundary(gpu->KdaStateBytes());
    gpu->CopyKdaStateOut(0, boundary.data());
    WriteBytes(prefix + "_kda_boundary.bin", boundary);
    std::vector<float> decode_logits, decode_hidden;
    const std::size_t vocab = gpu->config().vocab_size;
    const std::size_t width = gpu->config().hidden_size;
    const std::uint32_t steps = static_cast<std::uint32_t>(decode.size() - 1);
    for (std::uint32_t i = 0; i < steps; ++i) {
      std::vector<float> logits, hidden;
      gpu->ForwardTokenWithHidden(decode[i], prompt_len + i, &logits, &hidden);
      decode_logits.insert(decode_logits.end(), logits.begin(), logits.end());
      decode_hidden.insert(decode_hidden.end(), hidden.begin(), hidden.end());
    }
    WriteFloats(prefix + "_decode_logits.f32", decode_logits);
    WriteFloats(prefix + "_decode_hidden.f32", decode_hidden);
    std::vector<std::uint8_t> final_kda(gpu->KdaStateBytes());
    gpu->CopyKdaStateOut(0, final_kda.data());
    WriteBytes(prefix + "_kda_final.bin", final_kda);
    {
      std::ofstream meta(prefix + "_meta.json");
      meta << "{\n  \"variant\": \"" << variant << "\",\n"
           << "  \"prompt_len\": " << prompt_len << ",\n"
           << "  \"decode_steps\": " << steps << ",\n"
           << "  \"vocab_size\": " << vocab << ",\n"
           << "  \"hidden_size\": " << width << ",\n"
           << "  \"kda_source\": \"" << kda_dir << "\",\n"
           << "  \"kv_source\": \"" << kv_dir << "\"\n}\n";
    }
    std::printf("STATE_PROBE %s steps=%u vocab=%zu hidden=%zu\n",
                variant.c_str(), steps, vocab, width);
  }
  return 0;
}
