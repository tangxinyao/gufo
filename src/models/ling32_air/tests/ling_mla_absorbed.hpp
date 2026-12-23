#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>

namespace gufo::models::ling32_air::test {

constexpr int kHeads = 32, kRank = 512, kRope = 64, kNope = 128;
constexpr int kKv = kRank + kRope, kQk = kNope + kRope;
constexpr int kRows = 4, kBlockHeads = 8, kThreads = 256;
using Half2 = _Float16 __attribute__((ext_vector_type(2)));
using Half8 = _Float16 __attribute__((ext_vector_type(8)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));

// Two groups of four wave32s share a 16-key tile. Each group owns 16 queries
// (4 rows x 4 heads). Split KQ^T across four 144-wide slices, then split
// V^T P^T across four 128-wide output slices. No history-sized score buffer.
__global__ __launch_bounds__(kThreads) void AbsorbedMlaWmma(
    const float* __restrict__ q, const float* __restrict__ q_all,
    const float* __restrict__ cache, int depth, int rows,
    float* __restrict__ out) {
  constexpr int kStride = kKv + 8;
  __shared__ __align__(16) _Float16 kv[16][kStride];
  __shared__ float partial[2][4][8][32];
  const int tid = threadIdx.x, lane = tid % 32, col = lane % 16,
            parity = lane / 16;
  const int group = tid / 128, part = (tid / 32) % 4;
  const int first = blockIdx.y * kRows;
  const int row = first + col / 4;
  const int head = blockIdx.x * kBlockHeads + group * 4 + col % 4;
  // Inactive lanes still participate in WMMA and all block barriers.
  const int query = min(row, rows - 1) * kHeads + head;
  const int end = depth + min(first + kRows, rows);
  const int limit = depth + min(row + 1, rows);
  Half16 qfrag[9];
#pragma unroll
  for (int t = 0; t < 9; ++t) {
    const int d = part * 144 + t * 16;
    const float* src = d < kRank ? q + query * kRank + d
                                 : q_all + query * kQk + kNope + (d - kRank);
#pragma unroll
    for (int j = 0; j < 16; ++j)
      qfrag[t][j] = static_cast<_Float16>(src[j]);
  }
  Float8 acc[8] = {};
  float maximum = -INFINITY, sum = 0;
  for (int base = 0; base < end; base += 16) {
    // Vector loads from the original [position][576] FP32 cache. Padding
    // staggers the banks of successive rows when loading K fragments.
#pragma unroll
    for (int i = tid; i < 16 * kKv / 8; i += kThreads) {
      const int key = i / (kKv / 8), d = (i % (kKv / 8)) * 8;
      Half8 v = {};
      if (base + key < end) {
        const float* p = cache + static_cast<std::size_t>(base + key) * kKv + d;
        v = __builtin_convertvector(*reinterpret_cast<const Float8*>(p), Half8);
      }
      *reinterpret_cast<Half8*>(&kv[key][d]) = v;
    }
    __syncthreads();
    // WMMA column = query; lane halves own even and odd keys respectively.
    Float8 s = {};
#pragma unroll
    for (int t = 0; t < 9; ++t) {
      const Half8* p =
          reinterpret_cast<const Half8*>(&kv[col][part * 144 + t * 16]);
      const Half16 k = __builtin_shufflevector(p[0], p[1], 0, 1, 2, 3, 4, 5, 6,
                                               7, 8, 9, 10, 11, 12, 13, 14, 15);
      s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k, qfrag[t], s);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
      partial[group][part][j][lane] = s[j];
    __syncthreads();
    float next = maximum;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float dot = 0;
#pragma unroll
      for (int p = 0; p < 4; ++p)
        dot += partial[group][p][j][lane];
      s[j] =
          base + 2 * j + parity < limit ? dot * rsqrtf(float(kQk)) : -INFINITY;
      next = fmaxf(next, s[j]);
    }
    next = fmaxf(next, __shfl_xor(next, 16));
    const float corr = expf(maximum - next);
    maximum = next;
    // Keep the denominator FP32 and replicate the rounded numerator weights
    // in both lane halves. On gfx1151 a zero-weight partner in a WMMA pair
    // can still change rounding when its V changes from padding to a future
    // key. For an odd causal length, always peel the unpaired key, regardless
    // of the block's end. Fully masked pairs already have two zero weights.
    const int last = limit - base - 1;
    Half16 weights;
    float subtotal = 0, tail_weight = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float w = expf(s[j] - maximum);
      subtotal += w;
      const float other = __shfl_xor(w, 16);
      const _Float16 even = static_cast<_Float16>(parity ? other : w);
      const bool tail = 2 * j == last;
      if (tail)
        tail_weight = float(even);
      weights[2 * j] = tail ? _Float16(0) : even;
      weights[2 * j + 1] = static_cast<_Float16>(parity ? w : other);
    }
    sum = sum * corr + (subtotal + __shfl_xor(subtotal, 16));
    // Gather adjacent channel pairs together. One WMMA handles the even
    // channels and the other the odd channels of each 32-channel strip.
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      Half16 even, odd;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const Half2 pair = *reinterpret_cast<const Half2*>(
            &kv[j][part * 128 + t * 32 + 2 * col]);
        even[j] = pair[0];
        odd[j] = pair[1];
      }
      acc[2 * t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
          even, weights, acc[2 * t] * corr);
      acc[2 * t + 1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
          odd, weights, acc[2 * t + 1] * corr);
      // Keep all four gathers from overlapping and spilling the Q fragments.
      __builtin_amdgcn_sched_barrier(0);
    }
    // Add the singleton once, using the same FP16 inputs and FP32 accumulator.
    if (tail_weight != 0) {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int d = part * 128 + t * 32 + 2 * (2 * j + parity);
          const Half2 pair = *reinterpret_cast<const Half2*>(&kv[last][d]);
          acc[2 * t][j] = fmaf(tail_weight, float(pair[0]), acc[2 * t][j]);
          acc[2 * t + 1][j] =
              fmaf(tail_weight, float(pair[1]), acc[2 * t + 1][j]);
        }
      }
    }
    __syncthreads();
  }
  if (row < rows) {
    const float inv = 1.f / sum;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int d = part * 128 + t * 32 + 2 * (2 * j + parity);
        out[query * kRank + d] = acc[2 * t][j] * inv;
        out[query * kRank + d + 1] = acc[2 * t + 1][j] * inv;
      }
    }
  }
}

inline void LaunchAbsorbedMlaWmma(const float* latent, const float* query,
                                  const float* cache, unsigned pos,
                                  unsigned rows, float* out) {
  const dim3 grid(kHeads / kBlockHeads, (rows + kRows - 1) / kRows);
  AbsorbedMlaWmma<<<grid, kThreads>>>(latent, query, cache, pos, rows, out);
}

}  // namespace gufo::models::ling32_air::test
