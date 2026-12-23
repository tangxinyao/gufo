// GPU teacher-forced logits dump over the bound Ling-3.2-air GGUF.
// Usage: ling32_gpu_logits --model FILE --tokens 1,2,3 --out DIR
//        [--max-context N]

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/platform/prefault.hpp>
#include <string>
#include <vector>

#include "src/models/ling32_air/ling_gpu.hpp"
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

}  // namespace

int main(int argc, char** argv) {
  std::string model_path;
  std::string out_dir;
  std::string token_text;
  std::string hidden_out_path;
  std::uint32_t max_context = 0;
  bool stream_experts = false;
  bool no_prefetch = false;
  bool cold_cache = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc) {
      model_path = argv[++i];
    } else if (arg == "--tokens" && i + 1 < argc) {
      token_text = argv[++i];
    } else if (arg == "--out" && i + 1 < argc) {
      out_dir = argv[++i];
    } else if (arg == "--hidden-out" && i + 1 < argc) {
      hidden_out_path = argv[++i];
    } else if (arg == "--max-context" && i + 1 < argc) {
      max_context = static_cast<std::uint32_t>(std::stoul(argv[++i]));
    } else if (arg == "--stream-experts") {
      stream_experts = true;
    } else if (arg == "--no-prefetch") {
      no_prefetch = true;
    } else if (arg == "--cold-cache") {
      cold_cache = true;
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
      return 2;
    }
  }
  if (model_path.empty() || token_text.empty() || out_dir.empty()) {
    std::fprintf(stderr, "invalid arguments\n");
    return 2;
  }
  const auto tokens = ParseTokens(token_text);
  if (tokens.empty()) {
    return 2;
  }
  const auto start = std::chrono::steady_clock::now();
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
  const std::uint32_t context =
      max_context != 0 ? max_context
                       : static_cast<std::uint32_t>(tokens.size() + 8);
  auto gpu = gufo::models::ling32_air::LingGpuModel::Load(
      *reader, *weights, context, &error, stream_experts, !no_prefetch);
  if (!gpu) {
    std::fprintf(stderr, "gpu load failed: %s\n", error.c_str());
    return 1;
  }
  if (cold_cache && stream_experts) {
    // Drop the resident pages of every streamed expert tensor so the decode
    // below refaults them from the file (a controlled cold page cache).
    std::uint64_t released = 0;
    gufo::models::ling32_air::ForEachTensor(
        *weights, [&](const std::string& name,
                      const gufo::models::ling32_air::LingTensor& t) {
          const bool expert = name.ends_with(".ffn_gate_exps.weight") ||
                              name.ends_with(".ffn_up_exps.weight") ||
                              name.ends_with(".ffn_down_exps.weight");
          if (expert && t.data != nullptr && t.size_bytes != 0) {
            gufo::platform::ReleaseMappedPages(t.data, t.size_bytes);
            released += t.size_bytes;
          }
        });
    std::printf("cold cache: released %.2f GiB of expert pages\n",
                static_cast<double>(released) / (1ULL << 30));
  }
  const double load_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  std::printf("GPU load: uploaded %.2f GiB in %.2f s%s\n",
              static_cast<double>(gpu->UploadedBytes()) / (1ULL << 30), load_s,
              stream_experts ? " (experts streamed)" : " (resident)");
  std::filesystem::create_directories(out_dir);
  std::ofstream out(std::filesystem::path(out_dir) / "logits.f32",
                    std::ios::binary);
  std::ofstream hidden_out;
  if (!hidden_out_path.empty()) {
    hidden_out.open(hidden_out_path, std::ios::binary);
  }
  const std::size_t vocab = weights->config.vocab_size;
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> logits;
    std::vector<float> hidden;
    if (hidden_out) {
      gpu->ForwardTokenWithHidden(tokens[i], static_cast<std::uint32_t>(i),
                                  &logits, &hidden);
      hidden_out.write(
          reinterpret_cast<const char*>(hidden.data()),
          static_cast<std::streamsize>(hidden.size() * sizeof(float)));
    } else {
      gpu->ForwardToken(tokens[i], static_cast<std::uint32_t>(i), &logits);
    }
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    std::uint32_t argmax = 0;
    for (std::uint32_t v = 1; v < logits.size(); ++v) {
      if (logits[v] > logits[argmax]) {
        argmax = v;
      }
    }
    std::printf("pos %zu token %u -> argmax %u (%.4f) in %.3f s\n", i,
                tokens[i], argmax, logits[argmax], elapsed);
    out.write(reinterpret_cast<const char*>(logits.data()),
              static_cast<std::streamsize>(vocab * sizeof(float)));
  }
  std::ofstream tfile(std::filesystem::path(out_dir) / "tokens.txt");
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    tfile << (i == 0 ? "" : ",") << tokens[i];
  }
  tfile << "\n";
  if (stream_experts) {
    gpu->DrainPrefetch();
    std::printf("prefetch: %.2f GiB prefaulted across %zu tokens\n",
                static_cast<double>(gpu->PrefetchedBytes()) / (1ULL << 30),
                tokens.size());
  }
  return 0;
}
