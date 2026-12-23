#if defined(ENGINE_ENABLE_HIP)
#include "src/models/ling32_air/kernels/ling_vision_kernels.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace gufo::models::ling32_air::hip {
namespace {

constexpr std::uint32_t kMaxHeadDim = 72;
constexpr std::uint32_t kKeyBlock = 16;
constexpr std::uint32_t kQueryBlock = 8;
constexpr std::uint32_t kThreads = 256;
constexpr float kSqrt2OverPi = 0.7978845608028654f;
constexpr float kGeluCoef = 0.044715f;

__device__ __forceinline__ float Gelu(float x) {
  return 0.5f * x *
         (1.0f + tanhf(kSqrt2OverPi * x * (1.0f + kGeluCoef * x * x)));
}

__device__ __forceinline__ unsigned PatchCoordinates(unsigned patch,
                                                     unsigned grid_width,
                                                     unsigned* y, unsigned* x) {
  const unsigned merge = patch / 4;
  const unsigned w_div = grid_width / 2;
  const unsigned r0 = merge / w_div;
  const unsigned c0 = merge % w_div;
  const unsigned r1 = (patch % 4) / 2;
  const unsigned c1 = patch % 2;
  *y = r0 * 2 + r1;
  *x = c0 * 2 + c1;
  return patch;
}

__global__ void VisionPatchifyNormKernel(
    const float* __restrict__ resized_rgb, float* __restrict__ patches,
    std::uint32_t width, std::uint32_t grid_width,
    const float* __restrict__ mean, const float* __restrict__ std,
    std::uint32_t patch_size, std::uint32_t patch_dim,
    std::uint32_t n_patches) {
  const std::size_t total = static_cast<std::size_t>(n_patches) * patch_dim;
  const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    const std::uint32_t patch = static_cast<std::uint32_t>(i / patch_dim);
    const std::uint32_t k = static_cast<std::uint32_t>(i % patch_dim);
    const std::uint32_t spatial = patch_size * patch_size;
    const std::uint32_t ci = k / spatial;
    const std::uint32_t rem = k % spatial;
    const std::uint32_t ky = rem / patch_size;
    const std::uint32_t kx = rem % patch_size;
    unsigned y = 0, x = 0;
    (void)PatchCoordinates(patch, grid_width, &y, &x);
    const std::size_t pix =
        (static_cast<std::size_t>(y * patch_size + ky) * width +
         x * patch_size + kx) *
            3 +
        ci;
    patches[i] = (resized_rgb[pix] / 255.0f - mean[ci]) / std[ci];
  }
}

__global__ void VisionAddPositionKernel(
    float* __restrict__ hidden, const float* __restrict__ patch_bias,
    const float* __restrict__ position_embd, std::uint32_t grid_width,
    std::uint32_t grid_height, std::uint32_t grid_side, std::uint32_t n_patches,
    std::uint32_t hidden_size) {
  const std::size_t total = static_cast<std::size_t>(n_patches) * hidden_size;
  const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    const std::uint32_t p = static_cast<std::uint32_t>(i / hidden_size);
    const std::uint32_t o = static_cast<std::uint32_t>(i % hidden_size);
    unsigned y = 0, x = 0;
    (void)PatchCoordinates(p, grid_width, &y, &x);
    const float hidx =
        static_cast<float>(y) * (grid_side - 1) /
        static_cast<float>(grid_height > 1 ? grid_height - 1 : 1);
    const float widx = static_cast<float>(x) * (grid_side - 1) /
                       static_cast<float>(grid_width > 1 ? grid_width - 1 : 1);
    const int h0 = static_cast<int>(hidx);
    const int w0 = static_cast<int>(widx);
    const int h1 = min(h0 + 1, static_cast<int>(grid_side - 1));
    const int w1 = min(w0 + 1, static_cast<int>(grid_side - 1));
    const float dh = hidx - h0;
    const float dw = widx - w0;
    const float w00 = (1 - dh) * (1 - dw);
    const float w01 = (1 - dh) * dw;
    const float w10 = dh * (1 - dw);
    const float w11 = dh * dw;
    const auto* pos_base = position_embd + o;
    const std::size_t stride =
        static_cast<std::size_t>(grid_side) * hidden_size;
    const float pos =
        w00 * pos_base[static_cast<std::size_t>(h0) * stride +
                       static_cast<std::size_t>(w0) * hidden_size] +
        w01 * pos_base[static_cast<std::size_t>(h0) * stride +
                       static_cast<std::size_t>(w1) * hidden_size] +
        w10 * pos_base[static_cast<std::size_t>(h1) * stride +
                       static_cast<std::size_t>(w0) * hidden_size] +
        w11 * pos_base[static_cast<std::size_t>(h1) * stride +
                       static_cast<std::size_t>(w1) * hidden_size];
    hidden[i] = hidden[i] + patch_bias[o] + pos;
  }
}

__global__ void VisionLayerNormKernel(const float* __restrict__ input,
                                      float* __restrict__ output,
                                      const float* __restrict__ weight,
                                      const float* __restrict__ bias,
                                      std::uint32_t width, float eps) {
  const std::uint32_t row = blockIdx.x;
  __shared__ float sums[kThreads];
  const float* in = input + static_cast<std::size_t>(row) * width;
  float* out = output + static_cast<std::size_t>(row) * width;
  float value = 0.0f;
  for (std::uint32_t j = threadIdx.x; j < width; j += kThreads) {
    value += in[j];
  }
  sums[threadIdx.x] = value;
  __syncthreads();
  for (std::uint32_t stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      sums[threadIdx.x] += sums[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float mean = sums[0] / static_cast<float>(width);
  __syncthreads();
  value = 0.0f;
  for (std::uint32_t j = threadIdx.x; j < width; j += kThreads) {
    const float centered = in[j] - mean;
    value += centered * centered;
  }
  sums[threadIdx.x] = value;
  __syncthreads();
  for (std::uint32_t stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      sums[threadIdx.x] += sums[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float inv = rsqrtf(sums[0] / static_cast<float>(width) + eps);
  for (std::uint32_t j = threadIdx.x; j < width; j += kThreads) {
    out[j] = (in[j] - mean) * inv * weight[j] + bias[j];
  }
}

__global__ void VisionQkvRopeKernel(
    const float* __restrict__ qkv, const float* __restrict__ bias,
    float* __restrict__ q, float* __restrict__ k, float* __restrict__ v,
    std::uint32_t count, std::uint32_t head_count, std::uint32_t head_dim,
    std::uint32_t grid_width) {
  const std::uint32_t hidden = head_count * head_dim;
  const std::size_t total = static_cast<std::size_t>(count) * hidden;
  const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  (void)scale;
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    const std::uint32_t token = static_cast<std::uint32_t>(i / hidden);
    const std::uint32_t rem = static_cast<std::uint32_t>(i % hidden);
    const std::uint32_t head = rem / head_dim;
    const std::uint32_t d = rem % head_dim;
    unsigned y = 0, x = 0;
    (void)PatchCoordinates(token, grid_width, &y, &x);
    const std::size_t in_base =
        static_cast<std::size_t>(token) * 3 * hidden + head * head_dim;
    const std::size_t out_base =
        (static_cast<std::size_t>(head) * count + token) * head_dim;
    v[out_base + d] =
        qkv[in_base + 2 * hidden + d] + bias[2 * hidden + head * head_dim + d];
    const std::uint32_t rotary_dim = head_dim / 2;
    if (d >= rotary_dim) {
      continue;
    }
    const std::uint32_t half_freq = rotary_dim / 2;
    const std::uint32_t j = d % half_freq;
    const float inv_freq = powf(10000.0f, -2.0f * static_cast<float>(j) /
                                              static_cast<float>(rotary_dim));
    const float position = static_cast<float>(d < half_freq ? y : x);
    const float angle = position * inv_freq;
    const float c = cosf(angle);
    const float s = sinf(angle);
    const float q0 = qkv[in_base + d] + bias[head * head_dim + d];
    const float q1 =
        qkv[in_base + d + rotary_dim] + bias[head * head_dim + d + rotary_dim];
    const float k0 =
        qkv[in_base + hidden + d] + bias[hidden + head * head_dim + d];
    const float k1 = qkv[in_base + hidden + d + rotary_dim] +
                     bias[hidden + head * head_dim + d + rotary_dim];
    q[out_base + d] = q0 * c - q1 * s;
    q[out_base + d + rotary_dim] = q0 * s + q1 * c;
    k[out_base + d] = k0 * c - k1 * s;
    k[out_base + d + rotary_dim] = k0 * s + k1 * c;
  }
}

__global__ __launch_bounds__(256) void VisionAttentionKernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, float* __restrict__ out, std::uint32_t count,
    std::uint32_t head_count, std::uint32_t head_dim) {
  __shared__ float sk[kKeyBlock][kMaxHeadDim];
  __shared__ float sv[kKeyBlock][kMaxHeadDim];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid % 32;
  const std::uint32_t warp = tid / 32;
  const std::uint32_t head = blockIdx.y;
  const std::uint32_t tile = blockIdx.x;
  const std::uint32_t hidden = head_count * head_dim;
  const std::size_t head_offset =
      static_cast<std::size_t>(head) * count * head_dim;
  const std::uint32_t query = tile * kQueryBlock + warp;
  const bool active = query < count;
  float qv[3] = {0.0f, 0.0f, 0.0f};
  float acc[3] = {0.0f, 0.0f, 0.0f};
  if (active) {
    for (std::uint32_t idx = 0; idx < 3; ++idx) {
      const std::uint32_t d = lane + idx * 32;
      if (d < head_dim) {
        qv[idx] =
            q[head_offset + static_cast<std::size_t>(query) * head_dim + d];
      }
    }
  }
  float maximum = -INFINITY;
  float denominator = 0.0f;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  for (std::uint32_t base = 0; base < count; base += kKeyBlock) {
    for (std::uint32_t idx = tid; idx < kKeyBlock * head_dim; idx += kThreads) {
      const std::uint32_t key = idx / head_dim;
      const std::uint32_t d = idx % head_dim;
      const std::uint32_t gk = base + key;
      if (gk < count) {
        sk[key][d] =
            k[head_offset + static_cast<std::size_t>(gk) * head_dim + d];
        sv[key][d] =
            v[head_offset + static_cast<std::size_t>(gk) * head_dim + d];
      } else {
        sk[key][d] = 0.0f;
        sv[key][d] = 0.0f;
      }
    }
    __syncthreads();
    if (active) {
      const std::uint32_t keys = min(kKeyBlock, count - base);
      for (std::uint32_t key = 0; key < keys; ++key) {
        float dot = 0.0f;
        for (std::uint32_t idx = 0; idx < 3; ++idx) {
          const std::uint32_t d = lane + idx * 32;
          if (d < head_dim) {
            dot += qv[idx] * sk[key][d];
          }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          dot += __shfl_xor(dot, offset);
        }
        const float score = dot * scale;
        const float next_max = fmaxf(maximum, score);
        const float correction =
            maximum == -INFINITY ? 0.0f : expf(maximum - next_max);
        const float weight = expf(score - next_max);
        denominator = denominator * correction + weight;
        for (std::uint32_t idx = 0; idx < 3; ++idx) {
          const std::uint32_t d = lane + idx * 32;
          if (d < head_dim) {
            acc[idx] = acc[idx] * correction + weight * sv[key][d];
          }
        }
        maximum = next_max;
      }
    }
    __syncthreads();
  }
  if (active) {
    const float inv = 1.0f / denominator;
    for (std::uint32_t idx = 0; idx < 3; ++idx) {
      const std::uint32_t d = lane + idx * 32;
      if (d < head_dim) {
        out[static_cast<std::size_t>(query) * hidden + head * head_dim + d] =
            acc[idx] * inv;
      }
    }
  }
}

__global__ void VisionBiasResidualKernel(float* __restrict__ hidden,
                                         const float* __restrict__ proj,
                                         const float* __restrict__ bias,
                                         std::uint32_t rows,
                                         std::uint32_t width) {
  const std::size_t total = static_cast<std::size_t>(rows) * width;
  const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    hidden[i] =
        hidden[i] + (proj[i] + bias[static_cast<std::uint32_t>(i % width)]);
  }
}

__global__ void VisionGeluBiasKernel(const float* __restrict__ input,
                                     const float* __restrict__ bias,
                                     float* __restrict__ output,
                                     std::uint32_t rows, std::uint32_t width) {
  const std::size_t total = static_cast<std::size_t>(rows) * width;
  const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    const float x = input[i] + bias[static_cast<std::uint32_t>(i % width)];
    output[i] = Gelu(x);
  }
}

__global__ void VisionAddBiasKernel(float* __restrict__ output,
                                    const float* __restrict__ bias,
                                    std::uint32_t rows, std::uint32_t width) {
  const std::size_t total = static_cast<std::size_t>(rows) * width;
  const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    output[i] += bias[static_cast<std::uint32_t>(i % width)];
  }
}

std::uint32_t Blocks(std::size_t total, std::uint32_t threads = kThreads) {
  return static_cast<std::uint32_t>(
      std::max<std::size_t>(1, (total + threads - 1) / threads));
}

}  // namespace

void LaunchLingVisionPatchifyNorm(const float* resized_rgb, float* patches,
                                  std::uint32_t width, std::uint32_t height,
                                  const float* mean, const float* std,
                                  std::uint32_t patch_size,
                                  std::uint32_t n_patches, hipStream_t stream) {
  (void)height;
  const std::uint32_t patch_dim = 3 * patch_size * patch_size;
  const std::size_t total = static_cast<std::size_t>(n_patches) * patch_dim;
  const std::uint32_t blocks = static_cast<std::uint32_t>(std::min<std::size_t>(
      65535, std::max<std::size_t>(1, (total + kThreads - 1) / kThreads)));
  VisionPatchifyNormKernel<<<blocks, kThreads, 0, stream>>>(
      resized_rgb, patches, width, width / patch_size, mean, std, patch_size,
      patch_dim, n_patches);
}

void LaunchLingVisionAddPosition(
    float* hidden, const float* patch_bias, const float* position_embd,
    std::uint32_t grid_width_patches, std::uint32_t grid_height_patches,
    std::uint32_t num_grid_per_side, std::uint32_t n_patches,
    std::uint32_t hidden_size, hipStream_t stream) {
  const std::size_t total = static_cast<std::size_t>(n_patches) * hidden_size;
  const std::uint32_t blocks = static_cast<std::uint32_t>(std::min<std::size_t>(
      65535, std::max<std::size_t>(1, (total + kThreads - 1) / kThreads)));
  VisionAddPositionKernel<<<blocks, kThreads, 0, stream>>>(
      hidden, patch_bias, position_embd, grid_width_patches,
      grid_height_patches, num_grid_per_side, n_patches, hidden_size);
}

void LaunchLingVisionLayerNorm(const float* input, float* output,
                               const float* weight, const float* bias,
                               std::uint32_t rows, std::uint32_t width,
                               float eps, hipStream_t stream) {
  VisionLayerNormKernel<<<rows, kThreads, 0, stream>>>(input, output, weight,
                                                       bias, width, eps);
}

void LaunchLingVisionQkvRope(const float* qkv, const float* bias, float* q,
                             float* k, float* v, std::uint32_t count,
                             std::uint32_t head_count, std::uint32_t head_dim,
                             std::uint32_t grid_width_patches,
                             hipStream_t stream) {
  const std::size_t total =
      static_cast<std::size_t>(count) * head_count * head_dim;
  const std::uint32_t blocks = static_cast<std::uint32_t>(std::min<std::size_t>(
      65535, std::max<std::size_t>(1, (total + kThreads - 1) / kThreads)));
  VisionQkvRopeKernel<<<blocks, kThreads, 0, stream>>>(
      qkv, bias, q, k, v, count, head_count, head_dim, grid_width_patches);
}

void LaunchLingVisionAttention(const float* q, const float* k, const float* v,
                               float* out, std::uint32_t count,
                               std::uint32_t head_count, std::uint32_t head_dim,
                               hipStream_t stream) {
  const dim3 blocks((count + kQueryBlock - 1) / kQueryBlock, head_count);
  VisionAttentionKernel<<<blocks, kThreads, 0, stream>>>(q, k, v, out, count,
                                                         head_count, head_dim);
}

void LaunchLingVisionBiasResidual(float* hidden, const float* proj,
                                  const float* bias, std::uint32_t rows,
                                  std::uint32_t width, hipStream_t stream) {
  const std::size_t total = static_cast<std::size_t>(rows) * width;
  const std::uint32_t blocks = static_cast<std::uint32_t>(std::min<std::size_t>(
      65535, std::max<std::size_t>(1, (total + kThreads - 1) / kThreads)));
  VisionBiasResidualKernel<<<blocks, kThreads, 0, stream>>>(hidden, proj, bias,
                                                            rows, width);
}

void LaunchLingVisionGeluBias(const float* input, const float* bias,
                              float* output, std::uint32_t rows,
                              std::uint32_t width, hipStream_t stream) {
  const std::size_t total = static_cast<std::size_t>(rows) * width;
  const std::uint32_t blocks = static_cast<std::uint32_t>(std::min<std::size_t>(
      65535, std::max<std::size_t>(1, (total + kThreads - 1) / kThreads)));
  VisionGeluBiasKernel<<<blocks, kThreads, 0, stream>>>(input, bias, output,
                                                        rows, width);
}

void LaunchLingVisionAddBias(float* output, const float* bias,
                             std::uint32_t rows, std::uint32_t width,
                             hipStream_t stream) {
  const std::size_t total = static_cast<std::size_t>(rows) * width;
  const std::uint32_t blocks = static_cast<std::uint32_t>(std::min<std::size_t>(
      65535, std::max<std::size_t>(1, (total + kThreads - 1) / kThreads)));
  VisionAddBiasKernel<<<blocks, kThreads, 0, stream>>>(output, bias, rows,
                                                       width);
}

}  // namespace gufo::models::ling32_air::hip
#endif
