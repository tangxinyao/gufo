// llama.cpp MTP oracle: teacher-forces prompt tokens through the target, takes
// the target h_nextn rows and feeds the MTP draft layer in catch-up mode
// (token p paired with target hidden p-1 at position p), dumping draft logits.
//
// Usage: llama_mtp_oracle --model FILE --tokens 1,2,3 --out DIR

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
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc) {
      model_path = argv[++i];
    } else if (arg == "--tokens" && i + 1 < argc) {
      token_text = argv[++i];
    } else if (arg == "--out" && i + 1 < argc) {
      out_dir = argv[++i];
    }
  }
  const auto tokens = ParseTokens(token_text);
  if (model_path.empty() || tokens.empty() || out_dir.empty()) {
    return 2;
  }
  const int32_t n_tokens = static_cast<int32_t>(tokens.size());
  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = 999;
  mp.load_mtp = true;
  llama_model* model = llama_model_load_from_file(model_path.c_str(), mp);
  if (model == nullptr) {
    std::fprintf(stderr, "model load failed\n");
    return 1;
  }
  const int n_embd = llama_model_n_embd(model);
  const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
  const int n_embd_nextn = llama_model_n_embd_nextn(model);
  std::printf("n_embd %d n_embd_nextn %d n_vocab %d\n", n_embd, n_embd_nextn,
              n_vocab);

  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = static_cast<uint32_t>(n_tokens + 16);
  cp.n_batch = static_cast<uint32_t>(n_tokens);
  cp.n_ubatch = static_cast<uint32_t>(n_tokens);
  cp.n_seq_max = 1;
  cp.n_threads = 32;
  cp.n_threads_batch = 32;
  llama_context* ctx_tgt = llama_init_from_model(model, cp);
  if (ctx_tgt == nullptr) {
    std::fprintf(stderr, "target context failed\n");
    return 1;
  }
  llama_set_embeddings_nextn(ctx_tgt, true, false);
  llama_batch batch = llama_batch_init(n_tokens, 0, 1);
  for (int32_t i = 0; i < n_tokens; ++i) {
    batch.token[i] = tokens[i];
    batch.pos[i] = i;
    batch.n_seq_id[i] = 1;
    batch.seq_id[i][0] = 0;
    batch.logits[i] = 1;
  }
  batch.n_tokens = n_tokens;
  int rc = llama_decode(ctx_tgt, batch);
  if (rc != 0) {
    std::fprintf(stderr, "target decode failed %d\n", rc);
    return 1;
  }
  std::vector<float> hidden(static_cast<std::size_t>(n_tokens) * n_embd);
  for (int32_t i = 0; i < n_tokens; ++i) {
    const float* h = llama_get_embeddings_nextn_ith(ctx_tgt, i);
    if (h == nullptr) {
      std::fprintf(stderr, "no target nextn hidden at %d\n", i);
      return 1;
    }
    std::memcpy(hidden.data() + static_cast<std::size_t>(i) * n_embd, h,
                n_embd * sizeof(float));
  }

  llama_context_params cpd = llama_context_default_params();
  cpd.n_ctx = static_cast<uint32_t>(n_tokens + 16);
  cpd.n_batch = static_cast<uint32_t>(n_tokens);
  cpd.n_ubatch = static_cast<uint32_t>(n_tokens);
  cpd.n_seq_max = 1;
  cpd.n_threads = 32;
  cpd.n_threads_batch = 32;
  cpd.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
  cpd.type_k = GGML_TYPE_F32;
  cpd.type_v = GGML_TYPE_F32;
  llama_context* ctx_mtp = llama_init_from_model(model, cpd);
  if (ctx_mtp == nullptr) {
    std::fprintf(stderr, "mtp context failed\n");
    return 1;
  }
  llama_batch_ext* eb = llama_batch_ext_init(ctx_mtp);
  const std::vector<float> zeros(n_embd_nextn, 0.0F);
  for (int32_t i = 0; i < n_tokens; ++i) {
    const int32_t idx = llama_batch_ext_add_token(eb, 0, tokens[i]);
    if (idx < 0) {
      std::fprintf(stderr, "batch add failed %d\n", idx);
      return 1;
    }
    const llama_pos pos = i;
    if (!llama_batch_ext_set_pos(eb, idx, &pos)) {
      std::fprintf(stderr, "set_pos failed\n");
      return 1;
    }
    const float* h =
        i == 0 ? zeros.data()
               : hidden.data() + static_cast<std::size_t>(i - 1) * n_embd;
    const llama_embd state = {h, 1, static_cast<std::size_t>(n_embd)};
    if (!llama_batch_ext_set_embd_state(eb, idx, state)) {
      std::fprintf(stderr, "set_embd_state failed\n");
      return 1;
    }
    llama_batch_ext_set_output_logits(eb, idx, true);
  }
  rc = llama_process(ctx_mtp, LLAMA_PROCESS_TYPE_DECODE, eb);
  if (rc != 0) {
    std::fprintf(stderr, "mtp decode failed %d\n", rc);
    return 1;
  }
  std::filesystem::create_directories(out_dir);
  std::ofstream out(std::filesystem::path(out_dir) / "logits.f32",
                    std::ios::binary);
  for (int32_t i = 0; i < n_tokens; ++i) {
    const float* logits = llama_get_logits_ith(ctx_mtp, i);
    if (logits == nullptr) {
      std::fprintf(stderr, "no mtp logits at %d\n", i);
      return 1;
    }
    out.write(reinterpret_cast<const char*>(logits),
              static_cast<std::streamsize>(n_vocab * sizeof(float)));
  }
  std::ofstream hout(std::filesystem::path(out_dir) / "target_hidden.f32",
                     std::ios::binary);
  hout.write(reinterpret_cast<const char*>(hidden.data()),
             static_cast<std::streamsize>(hidden.size() * sizeof(float)));
  std::ofstream tfile(std::filesystem::path(out_dir) / "tokens.txt");
  for (int32_t i = 0; i < n_tokens; ++i) {
    tfile << (i == 0 ? "" : ",") << tokens[i];
  }
  tfile << "\n";
  std::printf("llama mtp oracle: %d rows written to %s\n", n_tokens,
              out_dir.c_str());
  llama_batch_ext_free(eb);
  llama_free(ctx_mtp);
  llama_batch_free(batch);
  llama_free(ctx_tgt);
  llama_model_free(model);
  llama_backend_free();
  return 0;
}
