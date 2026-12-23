#pragma once

#include <array>
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <string>
#include <vector>

namespace gufo::models::ling32_air {

/// Hyper-parameters of one `bailingmoe3` text model, read from the GGUF
/// metadata. The engine parameters the differences between Ling-3.2-air
/// (42 + 1 layers, q_lora_rank 0, M-RoPE + YaRN) and the smaller sibling
/// (24 layers, q_lora_rank 256, standard RoPE).
struct LingConfig {
  std::uint32_t block_count = 0;  // trunk layers + MTP layers
  std::uint32_t n_layer = 0;      // trunk layers
  std::uint32_t n_nextn = 0;      // MTP layers (0 or 1)
  std::uint32_t hidden_size = 0;
  std::uint32_t vocab_size = 0;

  std::uint32_t n_head = 0;
  std::uint32_t kda_head_dim = 0;
  std::uint32_t ssm_conv_kernel = 0;
  float kda_gate_lower_bound = -5.0F;
  bool kda_safe_gate = true;

  std::uint32_t kv_lora_rank = 0;
  std::uint32_t q_lora_rank = 0;
  std::uint32_t qk_nope_dim = 0;
  std::uint32_t qk_rope_dim = 0;
  std::uint32_t v_head_dim = 0;
  float rms_eps = 1e-6F;

  std::uint32_t n_ff = 0;        // dense intermediate width
  std::uint32_t n_ff_exp = 0;    // routed expert width
  std::uint32_t n_ff_shexp = 0;  // shared expert width
  std::uint32_t n_expert = 0;
  std::uint32_t n_expert_used = 0;
  std::uint32_t n_group = 0;
  std::uint32_t n_group_used = 0;
  std::uint32_t n_dense_lead = 0;
  float expert_weights_scale = 0.0F;
  bool expert_weights_norm = false;
  std::uint32_t expert_gating_func = 0;

  float rope_freq_base = 10000.0F;
  float rope_freq_scale = 1.0F;
  std::uint32_t rope_orig_ctx = 0;
  std::uint32_t rope_dim = 0;
  std::array<std::uint32_t, 4> rope_sections{};
  bool mrope = false;
  bool yarn = false;
  float yarn_ext_factor = 0.0F;
  float yarn_attn_factor = 1.0F;
  float yarn_beta_fast = 32.0F;
  float yarn_beta_slow = 1.0F;

  /// Per block (trunk + MTP): 0 means KDA, 1 means MLA (llama.cpp's
  /// `attention.head_count_kv` array).
  std::vector<std::uint32_t> head_count_kv;
  /// Per block SwiGLU clamp limits; 0 disables clamping.
  std::vector<float> swiglu_clamp_exp;
  std::vector<float> swiglu_clamp_shexp;

  [[nodiscard]] bool IsKda(std::uint32_t layer) const noexcept {
    return layer < head_count_kv.size() && head_count_kv[layer] == 0;
  }
  [[nodiscard]] bool IsMla(std::uint32_t layer) const noexcept {
    return layer < head_count_kv.size() && head_count_kv[layer] > 0;
  }
  [[nodiscard]] bool IsDense(std::uint32_t layer) const noexcept {
    return layer < n_dense_lead;
  }
  [[nodiscard]] std::uint32_t KdaInnerSize() const noexcept {
    return n_head * kda_head_dim;
  }
  [[nodiscard]] std::uint32_t MlaQSize() const noexcept {
    return n_head * (qk_nope_dim + qk_rope_dim);
  }
  [[nodiscard]] std::uint32_t MlaOutputSize() const noexcept {
    return n_head * v_head_dim;
  }
  [[nodiscard]] float ClampExp(std::uint32_t layer) const noexcept {
    return layer < swiglu_clamp_exp.size() ? swiglu_clamp_exp[layer] : 0.0F;
  }
  [[nodiscard]] float ClampShexp(std::uint32_t layer) const noexcept {
    return layer < swiglu_clamp_shexp.size() ? swiglu_clamp_shexp[layer] : 0.0F;
  }
};

/// Parses and validates the text metadata of `reader`. Returns false and
/// fills `why` (when given) with the first mismatch.
[[nodiscard]] bool ParseLingConfig(const core::GgufReader& reader,
                                   LingConfig* out, std::string* why);

}  // namespace gufo::models::ling32_air
