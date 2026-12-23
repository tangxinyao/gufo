// Teacher-forced logits oracle built on llama.cpp's C API (read-only use; this
// file links the existing llama.cpp build, no llama.cpp source is modified).
//
// Usage: llama_oracle --model FILE --tokens 1,2,3 --out DIR [--ctx N]
//                     [--ngl N] [--cpu]
// Writes <out>/logits.f32: one vocabulary row per token position.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "llama.h"

namespace {

std::vector<int> ParseTokens(const std::string& text) {
  std::vector<int> tokens;
  std::size_t pos = 0;
  while (pos < text.size()) {
    const std::size_t comma = text.find(',', pos);
    const auto piece = text.substr(
        pos, comma == std::string::npos ? std::string::npos : comma - pos);
    if (!piece.empty()) {
      tokens.push_back(std::stoi(piece));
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
  int n_ctx = 0;
  int ngl = 999;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc) {
      model_path = argv[++i];
    } else if (arg == "--tokens" && i + 1 < argc) {
      token_text = argv[++i];
    } else if (arg == "--out" && i + 1 < argc) {
      out_dir = argv[++i];
    } else if (arg == "--ctx" && i + 1 < argc) {
      n_ctx = std::stoi(argv[++i]);
    } else if (arg == "--ngl" && i + 1 < argc) {
      ngl = std::stoi(argv[++i]);
    } else if (arg == "--cpu") {
      ngl = 0;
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
    std::fprintf(stderr, "no tokens\n");
    return 2;
  }
  if (n_ctx == 0) {
    n_ctx = static_cast<int>(tokens.size()) + 8;
  }

  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = ngl;
  mp.load_mtp = false;
  llama_model* model = llama_model_load_from_file(model_path.c_str(), mp);
  if (model == nullptr) {
    std::fprintf(stderr, "llama_model_load_from_file failed\n");
    return 1;
  }
  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = static_cast<uint32_t>(n_ctx);
  cp.n_batch = static_cast<uint32_t>(tokens.size());
  cp.n_ubatch = static_cast<uint32_t>(tokens.size());
  cp.n_seq_max = 1;
  cp.n_threads = 32;
  cp.n_threads_batch = 32;
  llama_context* ctx = llama_init_from_model(model, cp);
  if (ctx == nullptr) {
    std::fprintf(stderr, "llama_init_from_model failed\n");
    llama_model_free(model);
    return 1;
  }
  const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
  const int32_t n_tokens = static_cast<int32_t>(tokens.size());
  llama_batch batch = llama_batch_init(n_tokens, 0, 1);
  for (int32_t i = 0; i < n_tokens; ++i) {
    batch.token[i] = tokens[i];
    batch.pos[i] = i;
    batch.n_seq_id[i] = 1;
    batch.seq_id[i][0] = 0;
    batch.logits[i] = 1;
  }
  batch.n_tokens = n_tokens;
  const int rc = llama_decode(ctx, batch);
  if (rc != 0) {
    std::fprintf(stderr, "llama_decode failed: %d\n", rc);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 1;
  }
  std::filesystem::create_directories(out_dir);
  std::ofstream out(std::filesystem::path(out_dir) / "logits.f32",
                    std::ios::binary);
  for (int32_t i = 0; i < n_tokens; ++i) {
    const float* logits = llama_get_logits_ith(ctx, i);
    if (logits == nullptr) {
      std::fprintf(stderr, "no logits at position %d\n", i);
      return 1;
    }
    out.write(reinterpret_cast<const char*>(logits),
              static_cast<std::streamsize>(n_vocab * sizeof(float)));
  }
  std::FILE* tok_file =
      std::fopen((std::filesystem::path(out_dir) / "tokens.txt").c_str(), "w");
  if (tok_file != nullptr) {
    for (int32_t i = 0; i < n_tokens; ++i) {
      std::fprintf(tok_file, "%s%d", i == 0 ? "" : ",", tokens[i]);
    }
    std::fprintf(tok_file, "\n");
    std::fclose(tok_file);
  }
  std::printf("llama oracle: %d positions, vocab %d, wrote %s\n", n_tokens,
              n_vocab, (std::filesystem::path(out_dir) / "logits.f32").c_str());
  llama_batch_free(batch);
  llama_free(ctx);
  llama_model_free(model);
  llama_backend_free();
  return 0;
}
