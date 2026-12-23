// CPU reference path over a bound Ling-3.2-air GGUF: binds all tensors,
// teacher-forces a token sequence through KDA/MLA/MoE layers and writes one
// vocabulary logits row per prompt position (`<out>/logits.f32`).
//
// Usage: ling32_cpu_logits --model FILE --tokens 1,2,3 --out DIR
//                           [--max-context N]

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <span>
#include <string>
#include <vector>

#include "src/models/ling32_air/ling_cpu.hpp"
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
  std::uint32_t max_context = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc) {
      model_path = argv[++i];
    } else if (arg == "--tokens" && i + 1 < argc) {
      token_text = argv[++i];
    } else if (arg == "--out" && i + 1 < argc) {
      out_dir = argv[++i];
    } else if (arg == "--max-context" && i + 1 < argc) {
      max_context = static_cast<std::uint32_t>(std::stoul(argv[++i]));
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
      return 2;
    }
  }
  if (model_path.empty() || token_text.empty() || out_dir.empty()) {
    std::fprintf(stderr,
                 "usage: ling32_cpu_logits --model FILE --tokens 1,2,3 "
                 "--out DIR [--max-context N]\n");
    return 2;
  }
  const auto tokens = ParseTokens(token_text);
  if (tokens.empty()) {
    std::fprintf(stderr, "no tokens\n");
    return 2;
  }

  auto load_start = std::chrono::steady_clock::now();
  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(model_path, &error);
  if (!reader) {
    std::fprintf(stderr, "open failed: %s\n", error.c_str());
    return 1;
  }
  auto weights = gufo::models::ling32_air::LingWeights::Bind(*reader, &error);
  if (!weights.has_value()) {
    std::fprintf(stderr, "bind failed: %s\n", error.c_str());
    return 1;
  }
  std::size_t bound = 0;
  gufo::models::ling32_air::ForEachTensor(
      *weights, [&](const std::string&, const auto&) { ++bound; });
  std::fputs(gufo::models::ling32_air::Summarize(*weights).c_str(), stdout);
  const double load_s = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - load_start)
                            .count();
  std::printf(
      "Load: bound %zu tensors, 0 missing, 0 shape mismatches in %.3f "
      "s\n",
      bound, load_s);
  for (const auto token : tokens) {
    if (token >= weights->config.vocab_size) {
      std::fprintf(stderr, "token %u out of range\n", token);
      return 1;
    }
  }

  const std::uint32_t context =
      max_context != 0 ? max_context
                       : static_cast<std::uint32_t>(tokens.size() + 8);
  gufo::models::ling32_air::LingCpuState state(weights->config, context);
  std::vector<float> logits(weights->config.vocab_size);
  std::vector<float> hidden_logits;
  std::filesystem::create_directories(out_dir);
  std::ofstream out(std::filesystem::path(out_dir) / "logits.f32",
                    std::ios::binary);
  if (!out) {
    std::fprintf(stderr, "cannot write logits\n");
    return 1;
  }
  double total_s = 0.0;
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    const auto start = std::chrono::steady_clock::now();
    gufo::models::ling32_air::LingCpuForwardToken(
        *weights, state, tokens[i], static_cast<std::uint32_t>(i), logits);
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    total_s += elapsed;
    std::uint32_t argmax = 0;
    for (std::uint32_t v = 1; v < logits.size(); ++v) {
      if (logits[v] > logits[argmax]) {
        argmax = v;
      }
    }
    std::printf("pos %zu token %u -> argmax %u (%.4f) in %.3f s\n", i,
                tokens[i], argmax, logits[argmax], elapsed);
    out.write(reinterpret_cast<const char*>(logits.data()),
              static_cast<std::streamsize>(logits.size() * sizeof(float)));
  }
  std::printf("Done: %zu positions, %.3f s (%.3f s/token)\n", tokens.size(),
              total_s, total_s / static_cast<double>(tokens.size()));
  {
    std::ofstream tfile(std::filesystem::path(out_dir) / "tokens.txt");
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      tfile << (i == 0 ? "" : ",") << tokens[i];
    }
    tfile << "\n";
  }
  return 0;
}
