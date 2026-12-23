#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "src/models/ling32_air/ling_config.hpp"
#include "src/models/ling32_air/ling_tensor.hpp"

namespace gufo::models::ling32_air {

struct LingKdaWeights {
  LingTensor attn_q;  // ne (hidden, d_inner)
  LingTensor attn_k;  // ne (hidden, d_inner)
  LingTensor attn_v;  // ne (hidden, d_inner)
  LingTensor conv_q;  // ne (d_conv, 1, d_inner)
  LingTensor conv_k;
  LingTensor conv_v;
  LingTensor f_a;          // decay gate projection, ne (hidden, d_inner)
  LingTensor beta;         // ne (hidden, n_head)
  LingTensor ssm_a;        // ne (1, n_head), exp(A_log)
  LingTensor ssm_dt;       // ne (d_inner)
  LingTensor g_a;          // output gate projection, ne (hidden, d_inner)
  LingTensor o_norm;       // ne (kda_head_dim)
  LingTensor attn_output;  // ne (d_inner, hidden)
};

struct LingMlaWeights {
  // q_lora_rank == 0: attn_q; else q_a / q_a_norm / q_b.
  LingTensor attn_q;       // ne (hidden, n_head * qk_head_dim)
  LingTensor q_a;          // ne (hidden, q_lora_rank)
  LingTensor q_a_norm;     // ne (q_lora_rank)
  LingTensor q_b;          // ne (q_lora_rank, n_head * qk_head_dim)
  LingTensor kv_a_mqa;     // ne (hidden, kv_lora_rank + rope_dim)
  LingTensor kv_a_norm;    // ne (kv_lora_rank)
  LingTensor k_b;          // ne (qk_nope_dim, kv_lora_rank, n_head)
  LingTensor v_b;          // ne (kv_lora_rank, v_head_dim, n_head)
  LingTensor gate;         // ne (hidden, n_head)
  LingTensor attn_output;  // ne (n_head * v_head_dim, hidden)
};

struct LingDenseFfnWeights {
  LingTensor gate;  // ne (hidden, n_ff)
  LingTensor up;    // ne (hidden, n_ff)
  LingTensor down;  // ne (n_ff, hidden)
};

struct LingMoeWeights {
  LingTensor gate_inp;     // router, ne (hidden, n_expert)
  LingTensor exp_probs_b;  // bias, ne (n_expert)
  LingTensor gate_exps;    // ne (hidden, n_ff_exp, n_expert)
  LingTensor up_exps;      // ne (hidden, n_ff_exp, n_expert)
  LingTensor down_exps;    // ne (n_ff_exp, hidden, n_expert)
  LingTensor gate_shexp;   // ne (hidden, n_ff_shexp)
  LingTensor up_shexp;     // ne (hidden, n_ff_shexp)
  LingTensor down_shexp;   // ne (n_ff_shexp, hidden)
};

struct LingLayerWeights {
  bool is_kda = false;
  bool is_dense = false;
  LingTensor attn_norm;  // ne (hidden)
  LingTensor ffn_norm;   // ne (hidden)
  LingKdaWeights kda;
  LingMlaWeights mla;
  LingDenseFfnWeights dense;
  LingMoeWeights moe;
};

struct LingMtpWeights {
  LingLayerWeights layer;     // MLA + MoE block
  LingTensor eh_proj;         // ne (2 * hidden, hidden)
  LingTensor enorm;           // ne (hidden)
  LingTensor hnorm;           // ne (hidden)
  LingTensor layer_out_norm;  // ne (hidden)
};

/// Every weight of one text model, bound to a mapped GGUF. Valid while the
/// reader lives (plus `widened` copies).
struct LingWeights {
  LingConfig config;
  LingTensor token_embd;   // ne (hidden, vocab)
  LingTensor output_norm;  // ne (hidden)
  LingTensor output;       // ne (hidden, vocab), tied to token_embd if absent
  std::vector<LingLayerWeights> layers;
  std::optional<LingMtpWeights> mtp;
  std::vector<std::shared_ptr<const std::vector<float>>> widened;

  /// Parses metadata and binds every tensor: names, shapes and allowed types.
  /// Any missing or unexpected tensor is an error. Returns nullopt and fills
  /// `why` on failure.
  [[nodiscard]] static std::optional<LingWeights> Bind(
      const core::GgufReader& reader, std::string* why);
};

/// Calls `fn(gguf_name, tensor)` for every bound tensor.
void ForEachTensor(
    const LingWeights& weights,
    const std::function<void(const std::string&, const LingTensor&)>& fn);

/// Calls `fn(gguf_name, tensor)` for every bound tensor, mutable.
void ForEachTensorMutable(
    LingWeights& weights,
    const std::function<void(const std::string&, LingTensor&)>& fn);

/// Human-readable binding summary: counts, types, bytes per type, layers.
[[nodiscard]] std::string Summarize(const LingWeights& weights);

}  // namespace gufo::models::ling32_air
