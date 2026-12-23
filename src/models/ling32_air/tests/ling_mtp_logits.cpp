// MTP teacher-forced logits dump. Feeds prompt token p with target hidden p-1
// (zeros for p=0) at position p, matching llama.cpp's MTP catch-up.
// Usage: ling32_mtp_logits --model FILE --tokens 1,2 --hidden FILE --out DIR
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <string>
#include <vector>

#include "src/models/ling32_air/ling_gpu.hpp"
#include "src/models/ling32_air/ling_weights.hpp"

int main(int argc, char** argv) {
  std::string model_path;
  std::string token_text;
  std::string hidden_path;
  std::string out_dir;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc) {
      model_path = argv[++i];
    } else if (arg == "--tokens" && i + 1 < argc) {
      token_text = argv[++i];
    } else if (arg == "--hidden" && i + 1 < argc) {
      hidden_path = argv[++i];
    } else if (arg == "--out" && i + 1 < argc) {
      out_dir = argv[++i];
    }
  }
  std::vector<std::uint32_t> tokens;
  {
    std::size_t pos = 0;
    while (pos < token_text.size()) {
      const std::size_t comma = token_text.find(',', pos);
      const auto piece = token_text.substr(
          pos, comma == std::string::npos ? std::string::npos : comma - pos);
      if (!piece.empty()) {
        tokens.push_back(static_cast<std::uint32_t>(std::stoul(piece)));
      }
      if (comma == std::string::npos)
        break;
      pos = comma + 1;
    }
  }
  if (model_path.empty() || tokens.empty() || hidden_path.empty() ||
      out_dir.empty()) {
    return 2;
  }
  std::string error;
  const auto reader = gufo::core::GgufReader::OpenFile(model_path, &error);
  if (!reader)
    return 1;
  const auto weights =
      gufo::models::ling32_air::LingWeights::Bind(*reader, &error);
  if (!weights.has_value()) {
    std::fprintf(stderr, "bind failed: %s\n", error.c_str());
    return 1;
  }
  const std::uint32_t hidden = weights->config.hidden_size;
  std::vector<float> target_hidden(tokens.size() * hidden);
  {
    std::ifstream in(hidden_path, std::ios::binary);
    in.read(reinterpret_cast<char*>(target_hidden.data()),
            static_cast<std::streamsize>(target_hidden.size() * sizeof(float)));
    if (!in) {
      std::fprintf(stderr, "cannot read hidden file\n");
      return 1;
    }
  }
  const std::uint32_t context = static_cast<std::uint32_t>(tokens.size() + 8);
  auto gpu = gufo::models::ling32_air::LingGpuModel::Load(*reader, *weights,
                                                          context, &error);
  if (!gpu) {
    std::fprintf(stderr, "gpu load failed: %s\n", error.c_str());
    return 1;
  }
  gpu->Reset();
  gpu->ResetMtp();
  std::filesystem::create_directories(out_dir);
  std::ofstream out(std::filesystem::path(out_dir) / "logits.f32",
                    std::ios::binary);
  std::vector<float> zeros(hidden, 0.0F);
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    const float* h =
        i == 0 ? zeros.data() : target_hidden.data() + (i - 1) * hidden;
    std::vector<float> logits;
    std::vector<float> next_hidden;
    gpu->MtpForward(tokens[i], std::span<const float>(h, hidden),
                    static_cast<std::uint32_t>(i), &logits, &next_hidden);
    out.write(reinterpret_cast<const char*>(logits.data()),
              static_cast<std::streamsize>(logits.size() * sizeof(float)));
  }
  std::ofstream tfile(std::filesystem::path(out_dir) / "tokens.txt");
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    tfile << (i == 0 ? "" : ",") << tokens[i];
  }
  tfile << "\n";
  return 0;
}
