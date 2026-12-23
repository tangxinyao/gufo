#pragma once

#include <cstdint>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace gufo::models::ling32_air::hip {

/// Normalizes resized F32 RGB pixels and patchifies them into merged-order
/// rows `[n_patches][3*patch*patch]`.
void LaunchLingVisionPatchifyNorm(const float* resized_rgb, float* patches,
                                  std::uint32_t width, std::uint32_t height,
                                  const float* mean, const float* std,
                                  std::uint32_t patch_size,
                                  std::uint32_t n_patches,
                                  hipStream_t stream = nullptr);

/// Adds the patch bias and bilinear-interpolated learned position embedding.
void LaunchLingVisionAddPosition(
    float* hidden, const float* patch_bias, const float* position_embd,
    std::uint32_t grid_width_patches, std::uint32_t grid_height_patches,
    std::uint32_t num_grid_per_side, std::uint32_t n_patches,
    std::uint32_t hidden_size, hipStream_t stream = nullptr);

/// LayerNorm over `rows` rows of `width` floats.
void LaunchLingVisionLayerNorm(const float* input, float* output,
                               const float* weight, const float* bias,
                               std::uint32_t rows, std::uint32_t width,
                               float eps, hipStream_t stream = nullptr);

/// Applies bias, split into q/k/v and three-axis vision M-RoPE. Outputs are
/// head-major `[head][token][head_dim]` for attention.
void LaunchLingVisionQkvRope(const float* qkv, const float* bias, float* q,
                             float* k, float* v, std::uint32_t count,
                             std::uint32_t head_count, std::uint32_t head_dim,
                             std::uint32_t grid_width_patches,
                             hipStream_t stream = nullptr);

/// Full non-causal attention over `count` tokens for every head. Writes
/// token-major output `[token][hidden]`.
void LaunchLingVisionAttention(const float* q, const float* k, const float* v,
                               float* out, std::uint32_t count,
                               std::uint32_t head_count, std::uint32_t head_dim,
                               hipStream_t stream = nullptr);

/// hidden[i] += proj[i] + bias[i % width].
void LaunchLingVisionBiasResidual(float* hidden, const float* proj,
                                  const float* bias, std::uint32_t rows,
                                  std::uint32_t width,
                                  hipStream_t stream = nullptr);

/// output[i] = gelu(input[i] + bias[i % width]).
void LaunchLingVisionGeluBias(const float* input, const float* bias,
                              float* output, std::uint32_t rows,
                              std::uint32_t width,
                              hipStream_t stream = nullptr);

/// output[i] += bias[i % width].
void LaunchLingVisionAddBias(float* output, const float* bias,
                             std::uint32_t rows, std::uint32_t width,
                             hipStream_t stream = nullptr);

}  // namespace gufo::models::ling32_air::hip
#endif
