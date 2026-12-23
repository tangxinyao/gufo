#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "src/models/ling32_air/ling_config.hpp"
#include "src/models/ling32_air/ling_weights.hpp"

namespace gufo::models::ling32_air {

/// Recurrent/KV state of the CPU reference path, matching llama.cpp's memory
/// layout: KDA conv history (F32), KDA recurrent state (F32, transposed),
/// and the compressed MLA KV cache (kv latent + rotated k_pe per token).
class LingCpuState {
public:
  LingCpuState(const LingConfig& config, std::uint32_t max_context);

  void Reset() noexcept;

  /// Conv history for one KDA layer and one of q/k/v (0/1/2). Layout is
  /// `[d_conv - 1][inner]`, oldest first.
  [[nodiscard]] float* Conv(std::uint32_t layer, std::uint32_t qkv) noexcept;
  /// Recurrent state of one head, stored transposed: `M[j * head_dim + i] =
  /// S[i][j]`, as in ggml_gated_delta_net_ext.
  [[nodiscard]] float* Ssm(std::uint32_t layer, std::uint32_t head) noexcept;
  /// KV cache row at `pos` of an MLA layer: `[kv_lora_rank + rope_dim]`.
  [[nodiscard]] float* Kv(std::uint32_t layer, std::uint32_t pos) noexcept;

  [[nodiscard]] const LingConfig& config() const noexcept { return config_; }
  [[nodiscard]] std::uint32_t MaxContext() const noexcept {
    return max_context_;
  }

private:
  LingConfig config_;
  std::uint32_t max_context_ = 0;
  std::uint32_t conv_range_ = 0;
  std::uint32_t ssm_head_elems_ = 0;
  std::uint32_t kv_dim_ = 0;
  std::vector<float> conv_;
  std::vector<float> ssm_;
  std::vector<float> kv_;
  std::vector<std::int32_t> kv_slot_;
};

/// Per-position RoPE cos/sin for the rotary pairs of one token. For text
/// M-RoPE the height/width/base positions equal the temporal position; image
/// inputs pass their own axes.
struct LingRopeTable {
  std::vector<float> cos;
  std::vector<float> sin;
};

[[nodiscard]] LingRopeTable BuildLingRopeTable(const LingConfig& config,
                                               std::uint32_t pos_t,
                                               std::uint32_t pos_h,
                                               std::uint32_t pos_w);
[[nodiscard]] LingRopeTable BuildLingRopeTable(const LingConfig& config,
                                               std::uint32_t pos);

/// Applies the rotary transform to one `rope_dim`-wide vector in place.
void ApplyLingRope(const LingConfig& config, std::span<float> vec,
                   const LingRopeTable& table);

/// Executes one token through the trunk and writes the vocabulary logits.
/// Returns the post-output-norm hidden state (also written to `hidden_out`
/// when non-null).
void LingCpuForwardToken(const LingWeights& weights, LingCpuState& state,
                         std::uint32_t token, std::uint32_t pos,
                         std::span<float> logits,
                         std::span<float> hidden_out = {});
/// Forward with explicit M-RoPE axes for one token (text: t=h=w=pos; image:
/// distinct temporal/height/width positions). `pos` indexes the KV cache.
void LingCpuForwardTokenMrope(const LingWeights& weights, LingCpuState& state,
                              std::uint32_t token, std::uint32_t pos_t,
                              std::uint32_t pos_h, std::uint32_t pos_w,
                              std::uint32_t pos, std::span<float> logits,
                              std::span<float> hidden_out = {});

/// Executes one MTP draft-layer token from the target hidden state and the
/// draft input token; writes draft logits and returns the normalized draft
/// hidden state (`h_nextn`).
void LingCpuMtpForward(const LingWeights& weights, LingCpuState& state,
                       std::uint32_t token,
                       std::span<const float> target_hidden, std::uint32_t pos,
                       std::span<float> logits, std::span<float> hidden_nextn);

/// Single-layer building blocks (also used by the kernel unit tests).
void LingKdaForward(const LingConfig& config, const LingKdaWeights& weights,
                    LingCpuState& state, std::uint32_t layer,
                    std::span<const float> x, std::span<float> out,
                    std::uint32_t pos);
void LingMlaForward(const LingConfig& config, const LingMlaWeights& weights,
                    LingCpuState& state, std::uint32_t layer,
                    std::span<const float> x, std::span<float> out,
                    std::uint32_t pos_t, std::uint32_t pos_h,
                    std::uint32_t pos_w, std::uint32_t pos);
void LingFfnForward(const LingConfig& config, const LingLayerWeights& layer,
                    std::uint32_t layer_index, std::span<const float> x,
                    std::span<float> out);

}  // namespace gufo::models::ling32_air
