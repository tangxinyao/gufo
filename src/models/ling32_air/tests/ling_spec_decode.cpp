// Greedy MTP speculative decoding check against ordinary autoregressive decode.
// Usage: ling32_spec_decode --model FILE --tokens 1,2,3 --max-new N
//        [--draft K] [--max-context N]
// Reports AR vs speculative latency, tokens/s, MTP acceptance, and asserts the
// generated token sequence is identical.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <gufo/ext/gguf_reader.hpp>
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

std::uint32_t Argmax(const std::vector<float>& v) {
  std::uint32_t best = 0;
  for (std::uint32_t i = 1; i < v.size(); ++i) {
    if (v[i] > v[best]) {
      best = i;
    }
  }
  return best;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path;
  std::string token_text;
  std::uint32_t max_new = 8;
  std::uint32_t draft_len = 4;
  std::uint32_t max_context = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc) {
      model_path = argv[++i];
    } else if (arg == "--tokens" && i + 1 < argc) {
      token_text = argv[++i];
    } else if (arg == "--max-new" && i + 1 < argc) {
      max_new = static_cast<std::uint32_t>(std::stoul(argv[++i]));
    } else if (arg == "--draft" && i + 1 < argc) {
      draft_len = static_cast<std::uint32_t>(std::stoul(argv[++i]));
    } else if (arg == "--max-context" && i + 1 < argc) {
      max_context = static_cast<std::uint32_t>(std::stoul(argv[++i]));
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
      return 2;
    }
  }
  const auto prompt = ParseTokens(token_text);
  if (model_path.empty() || prompt.empty() || draft_len == 0) {
    std::fprintf(stderr, "invalid arguments\n");
    return 2;
  }
  const std::uint32_t context =
      max_context != 0
          ? max_context
          : static_cast<std::uint32_t>(prompt.size() + max_new + draft_len + 4);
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
  auto gpu = gufo::models::ling32_air::LingGpuModel::Load(*reader, *weights,
                                                          context, &error);
  if (!gpu) {
    std::fprintf(stderr, "gpu load failed: %s\n", error.c_str());
    return 1;
  }
  const auto& c = weights->config;
  const std::uint32_t hidden = c.hidden_size;
  std::printf("loaded %.2f GiB\n",
              static_cast<double>(gpu->UploadedBytes()) / (1ULL << 30));

  // Autoregressive greedy baseline.
  gpu->Reset();
  std::vector<float> logits;
  std::vector<std::uint32_t> ar;
  const auto ar_start = std::chrono::steady_clock::now();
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
  const double prefill_s =
      std::chrono::duration<double>(prefill_end - ar_start).count();
  const double ar_decode_s =
      std::chrono::duration<double>(ar_end - prefill_end).count();
  std::printf(
      "AR: prefill %zu tokens %.3f s, decode %u tokens %.3f s = %.2f "
      "tok/s\n",
      prompt.size(), prefill_s, max_new, ar_decode_s,
      max_new / std::max(1e-9, ar_decode_s));

  // Speculative greedy decode with the MTP layer.
  gpu->Reset();
  gpu->ResetMtp();
  std::vector<std::vector<float>> prompt_h(prompt.size());
  for (std::size_t i = 0; i < prompt.size(); ++i) {
    gpu->ForwardTokenWithHidden(prompt[i], static_cast<std::uint32_t>(i),
                                &logits, &prompt_h[i]);
  }
  const std::vector<float> zeros(hidden, 0.0F);
  // Catch-up: MTP row p pairs token prompt[p] with target hidden p-1.
  for (std::size_t p = 0; p < prompt.size(); ++p) {
    const auto& h = p == 0 ? zeros : prompt_h[p - 1];
    gpu->MtpForward(prompt[p], h, static_cast<std::uint32_t>(p), nullptr,
                    nullptr);
  }
  const auto sp_start = std::chrono::steady_clock::now();
  std::vector<std::uint32_t> sp;
  std::vector<float> pending_hidden = prompt_h.back();
  std::uint32_t pending_token = Argmax(logits);
  std::uint32_t pos = static_cast<std::uint32_t>(prompt.size());
  sp.push_back(pending_token);
  std::uint64_t drafts_total = 0;
  std::uint64_t drafts_accepted = 0;
  std::uint32_t rounds = 0;
  while (sp.size() < max_new) {
    ++rounds;
    // Draft a chain of up to draft_len tokens from (pending_token, pending_h).
    std::vector<std::uint32_t> draft(draft_len);
    std::uint32_t d_token = pending_token;
    std::vector<float> d_hidden = pending_hidden;
    std::uint32_t d_pos = pos;
    for (std::uint32_t j = 0; j < draft_len; ++j) {
      std::vector<float> d_logits;
      std::vector<float> next_hidden;
      gpu->MtpForward(d_token, d_hidden, d_pos, &d_logits, &next_hidden);
      draft[j] = Argmax(d_logits);
      d_token = draft[j];
      d_hidden = next_hidden;
      ++d_pos;
    }
    drafts_total += draft_len;
    // Verify against the target, processing one token at a time so the target
    // state always stays on the accepted prefix (no rollback needed).
    std::uint32_t cur_token = pending_token;
    std::uint32_t cur_pos = pos;
    bool matched_all = true;
    std::vector<float> L;
    std::vector<float> H;
    for (std::uint32_t j = 0; j < draft_len; ++j) {
      gpu->ForwardTokenWithHidden(cur_token, cur_pos, &L, &H);
      const auto target_next = Argmax(L);
      if (target_next == draft[j]) {
        ++drafts_accepted;
        sp.push_back(draft[j]);
        // Repair the MTP row of the accepted token at cur_pos + 1 with the
        // target hidden of cur_pos.
        if (j + 1 < draft_len || sp.size() < max_new) {
          gpu->MtpForward(draft[j], H, cur_pos + 1, nullptr, nullptr);
        }
        cur_token = draft[j];
        ++cur_pos;
        if (sp.size() >= max_new) {
          pending_token = cur_token;
          pending_hidden = H;
          pos = cur_pos;
          matched_all = false;  // stop outer loop: enough tokens
          break;
        }
      } else {
        sp.push_back(target_next);
        pending_token = target_next;
        pending_hidden = H;
        pos = cur_pos + 1;
        matched_all = false;
        break;
      }
    }
    if (matched_all) {
      // All draft tokens matched. The target processed through the token
      // before the last accepted draft; the last accepted draft becomes the
      // next pending token, paired with the last target hidden.
      pending_token = draft.back();
      pending_hidden = H;
      pos = cur_pos;
    }
  }
  const auto sp_end = std::chrono::steady_clock::now();
  const double sp_s = std::chrono::duration<double>(sp_end - sp_start).count();
  std::printf(
      "SPEC: %u tokens %.3f s = %.2f tok/s, rounds %u, drafts %llu "
      "accepted %llu (%.3f)\n",
      max_new, sp_s, max_new / std::max(1e-9, sp_s), rounds,
      static_cast<unsigned long long>(drafts_total),
      static_cast<unsigned long long>(drafts_accepted),
      drafts_total == 0 ? 0.0
                        : static_cast<double>(drafts_accepted) / drafts_total);
  bool equal = ar.size() == sp.size();
  for (std::size_t i = 0; equal && i < ar.size(); ++i) {
    equal = ar[i] == sp[i];
  }
  std::printf("AR tokens:");
  for (auto t : ar)
    std::printf(" %u", t);
  std::printf("\nSPEC tokens:");
  for (auto t : sp)
    std::printf(" %u", t);
  std::printf("\n%s: greedy speculative output %s AR\n",
              equal ? "PASS" : "FAIL", equal ? "matches" : "differs from");
  return equal ? 0 : 1;
}
