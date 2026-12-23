// Experimental unified-Q8_1 projection kernels: scalar exact INT8 dot with
// INT32 accumulation matching the Qwen tiled-activation W8A8 WMMA kernel's
// per-output K-block accumulation order. Not used by the production default.
#if defined(ENGINE_ENABLE_HIP)
#include "src/models/ling32_air/kernels/ling_q8_experiment.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/families/qwen/hip_common/quant_ops.hpp"
#include "src/families/qwen/kernels/prefill_quant_gemm.hpp"

namespace gufo::models::ling32_air::hip {
namespace {

struct Q8ScalarBlock {
  std::int32_t c0;
  std::int32_t c1;
  float dw0;
  float dw1;
  float dx;
  float off;
  float sx;
  float pad;
};

// gfx11 has no sdot2/sdot4 target builtin, but the ISA accepts the packed
// signed-byte dot4 instruction. Each 4-byte operand is four int8 values; the
// integer accumulation is exact and associative, so this matches the scalar
// per-element sum bit for bit before the FP32 block accumulation.
__device__ __forceinline__ std::int32_t Dot4I8(std::uint32_t a, std::uint32_t b,
                                               std::int32_t c) {
  std::int32_t d;
  asm("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c));
  return d;
}

__device__ __forceinline__ std::int32_t Dot16I8(const std::uint32_t w[4],
                                                const std::uint32_t* x) {
  std::int32_t c = Dot4I8(w[0], x[0], 0);
  c = Dot4I8(w[1], x[1], c);
  c = Dot4I8(w[2], x[2], c);
  c = Dot4I8(w[3], x[3], c);
  return c;
}

template<GgmlType Type>
__global__ __launch_bounds__(128) void LingQ8ScalarProjectionKernel(
    const void* __restrict__ w, const void* __restrict__ q8,
    float* __restrict__ y, std::uint32_t m, std::uint32_t k) {
  constexpr bool kPerHalf =
      Type == GgmlType::kQ6_K;  // Q6_K has 16-element scales
  constexpr bool kHasOffset = Type == GgmlType::kQ4_K;
  constexpr std::uint32_t kBlockWarps = 4;
  constexpr std::uint32_t kChunk = 32;
  __shared__ Q8ScalarBlock shared_blocks[kBlockWarps][kChunk];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5u;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t row = blockIdx.x * kBlockWarps + warp;
  if (row >= m)
    return;
  const std::uint32_t num_blocks = k / 32;
  const std::size_t row_bytes = ::gufo::hip::QuantRowBytes(Type, k);
  const auto* weight_row = static_cast<const std::uint8_t*>(w) +
                           static_cast<std::size_t>(row) * row_bytes;
  const std::size_t tile_bytes =
      static_cast<std::size_t>(num_blocks) * ::gufo::hip::kQ8ActTileBytes;
  const auto* tiles = static_cast<const std::uint8_t*>(q8);
  const auto* sums = reinterpret_cast<const float*>(
      static_cast<const std::uint8_t*>(q8) + tile_bytes);

  float acc = 0.0F;
  for (std::uint32_t kb0 = 0; kb0 < num_blocks; kb0 += kChunk) {
    const std::uint32_t kb = kb0 + lane;
    if (kb < num_blocks) {
      const std::uint8_t* tile =
          tiles + static_cast<std::size_t>(kb) * ::gufo::hip::kQ8ActTileBytes;
      const auto* qlo = tile;
      const auto* qhi = tile + 256;
      const float dx = *reinterpret_cast<const float*>(
          tile + ::gufo::hip::kQ8ActScaleOffset);
      const float sx = sums[static_cast<std::size_t>(kb) * 16];
      ::gufo::hip::QuantSub16 lo;
      ::gufo::hip::QuantSub16 hi;
      ::gufo::hip::DecodeQuantSub16<true>(Type, weight_row, kb * 2, lo);
      ::gufo::hip::DecodeQuantSub16<true>(Type, weight_row, kb * 2 + 1, hi);
      const std::int32_t c0 =
          Dot16I8(lo.w, reinterpret_cast<const std::uint32_t*>(qlo));
      const std::int32_t c1 =
          Dot16I8(hi.w, reinterpret_cast<const std::uint32_t*>(qhi));
      Q8ScalarBlock d;
      d.dw0 = lo.scale;
      d.dw1 = hi.scale;
      d.dx = dx;
      d.off = lo.offset;
      d.sx = sx;
      if constexpr (kPerHalf) {
        d.c0 = c0;
        d.c1 = c1;
      } else {
        d.c0 = c0 + c1;
        d.c1 = 0;
      }
      shared_blocks[warp][lane] = d;
    }
    __syncwarp();
    if (lane == 0) {
      const std::uint32_t count = min(kChunk, num_blocks - kb0);
      const auto add_block = [&](const Q8ScalarBlock& d) {
        if constexpr (kPerHalf) {
          acc += (d.dw0 * d.dx) * static_cast<float>(d.c0) +
                 (d.dw1 * d.dx) * static_cast<float>(d.c1);
        } else {
          acc += (d.dw0 * d.dx) * static_cast<float>(d.c0);
          if constexpr (kHasOffset) {
            acc -= d.off * d.sx;
          }
        }
      };
      if (count == kChunk) {
#pragma unroll 4
        for (std::uint32_t j = 0; j < kChunk; ++j)
          add_block(shared_blocks[warp][j]);
      } else {
#pragma unroll 4
        for (std::uint32_t j = 0; j < count; ++j)
          add_block(shared_blocks[warp][j]);
      }
    }
    __syncwarp();
  }
  if (lane == 0) {
    y[row] = acc;
  }
}

template<bool StoreActivationSum>
__global__ __launch_bounds__(256) void LingQuantizeActivationQ8_1ScalarKernel(
    const float* __restrict__ x, void* __restrict__ y, std::uint32_t k) {
  const std::uint32_t num_blocks = k / 32;
  const std::uint32_t warp = threadIdx.x >> 5u;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t kb = blockIdx.x * (blockDim.x >> 5u) + warp;
  if (kb >= num_blocks)
    return;
  const float val = x[static_cast<std::size_t>(kb) * 32 + lane];
  float max_abs = fabsf(val);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    max_abs = fmaxf(max_abs, __shfl_xor(max_abs, off));
  const float d = max_abs / 127.0F;
  const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
  const std::int8_t q = static_cast<std::int8_t>(roundf(val * id));
  ::gufo::hip::StoreQ8ActLane<StoreActivationSum>(y, 1, num_blocks, 0, kb, lane,
                                                  d, q);
}

}  // namespace

void LaunchLingQuantizeActivationQ8_1Scalar(const float* x, void* q8,
                                            std::uint32_t in_dim) {
  // One warp per 32-element quantization block. Bit-identical to Qwen's
  // QuantizeActivationToQ8_1Kernel token-0 lane, but the scalar projection
  // reads only token 0, so the 15-row tile tail does not need clearing.
  const std::uint32_t num_blocks = in_dim / 32;
  constexpr std::uint32_t kThreads = 256;
  constexpr std::uint32_t kWarps = kThreads / 32;
  const std::uint32_t grid = (num_blocks + kWarps - 1) / kWarps;
  LingQuantizeActivationQ8_1ScalarKernel<true>
      <<<grid, kThreads>>>(x, q8, in_dim);
}

void LaunchLingQ8ScalarProjection(const LingTensor& matrix, const void* q8,
                                  float* y, std::uint32_t batch,
                                  std::uint32_t in_dim, std::uint32_t out_dim) {
  if (batch != 1) {
    throw std::invalid_argument("Q8 scalar prototype supports batch 1");
  }
  const dim3 grid((out_dim + 3) / 4);
  if (matrix.type == GgmlType::kQ4_K) {
    LingQ8ScalarProjectionKernel<GgmlType::kQ4_K>
        <<<grid, 128>>>(matrix.data, q8, y, out_dim, in_dim);
  } else if (matrix.type == GgmlType::kQ6_K) {
    LingQ8ScalarProjectionKernel<GgmlType::kQ6_K>
        <<<grid, 128>>>(matrix.data, q8, y, out_dim, in_dim);
  } else {
    throw std::invalid_argument("Q8 scalar prototype requires Q4_K/Q6_K");
  }
}

__global__ void LingProfileMarkerKernel(int id) {
  if (id == -999999) {
    printf("%d\n", id);
  }
}

void LaunchLingProfileMarker(int id) {
  LingProfileMarkerKernel<<<1, 1>>>(id);
}

}  // namespace gufo::models::ling32_air::hip
#endif
