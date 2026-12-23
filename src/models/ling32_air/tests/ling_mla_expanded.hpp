#pragma once

#include <algorithm>

#include "src/models/ling32_air/tests/ling_mla_absorbed.hpp"

namespace gufo::models::ling32_air::test {

// Non-absorbed: stream 1024 positions at a time (16 MiB total for K+V).
// Store K as [head,position,128], V as [head,position/16,128,16]. Reversing
// WMMA operands for V produces this transpose without a separate pack pass.
constexpr int kChunk = 1024;
constexpr int kExpanded = kHeads * kChunk * kNope;
static_assert(kChunk % 32 == 0);

// Only immutable coefficients (8 MiB) can be retained across calls. One
// history chunk is shared across all layers; the FP32 KV cache is untouched.
struct ExpandedMlaWeights {
  _Float16 wk[kHeads * kNope * kRank], wv[kHeads * kNope * kRank];
};

struct ExpandedMlaScratch {
  ExpandedMlaWeights weights;
  _Float16 keys[kExpanded], values[kExpanded];
};

// K_b arrives as [head,rank,channel]; V_b is already [head,channel,rank].
__global__ void PackExpandedWeights(const float* kb, const float* vb,
                                    ExpandedMlaWeights* weights) {
  __shared__ float tile[16][17];
  const int x = threadIdx.x, y = threadIdx.y;
  const int h = blockIdx.z, c = blockIdx.x * 16, d = blockIdx.y * 16;
  tile[y][x] = kb[((h * kRank + d + y) * kNope) + c + x];
  const int i = (h * kNope + c + y) * kRank + d + x;
  weights->wv[i] = _Float16(vb[i]);
  __syncthreads();
  weights->wk[i] = _Float16(tile[x][y]);
}

inline hipError_t PackExpandedMla(const float* kb, const float* vb,
                                  ExpandedMlaWeights* weights) {
  const dim3 grid(kNope / 16, kRank / 16, kHeads);
  PackExpandedWeights<<<grid, dim3(16, 16)>>>(kb, vb, weights);
  return hipGetLastError();
}

inline hipError_t PackExpandedMla(const float* kb, const float* vb,
                                  ExpandedMlaScratch* scratch) {
  return PackExpandedMla(kb, vb, &scratch->weights);
}

__device__ Half16 ToHalf(const float* src) {
  const auto* p = reinterpret_cast<const Float8*>(src);
  const Half8 a = __builtin_convertvector(p[0], Half8);
  const Half8 b = __builtin_convertvector(p[1], Half8);
  return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                                 13, 14, 15);
}

// One wave computes 32 positions x 32 channels of both K and V. The static
// weights are packed once in [head,channel,rank] order; only the latent
// portion is projected. The shared RoPE key stays in the original cache.
__global__ void ExpandKv(const float* cache, int count, const _Float16* wk,
                         const _Float16* wv, _Float16* keys, _Float16* values) {
  const int col = threadIdx.x % 16, parity = threadIdx.x / 16;
  const int head = blockIdx.z, channel = blockIdx.x * 32;
  const int first = blockIdx.y * 32;
  Float8 k[2][2] = {}, v[2][2] = {};
  for (int d = 0; d < kRank; d += 16) {
    Half16 x[2] = {};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int pos = first + i * 16 + col;
      if (pos < count)
        x[i] = ToHalf(cache + pos * kKv + d);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int off = (head * kNope + channel + j * 16 + col) * kRank + d;
      const Half16 a = *reinterpret_cast<const Half16*>(wk + off);
      const Half16 b = *reinterpret_cast<const Half16*>(wv + off);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        k[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x[i], a, k[i][j]);
        v[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, x[i], v[i][j]);
      }
    }
  }
  // Write the padded final tile too: no stale operands from an earlier chunk.
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int tile = (head * kChunk + first + i * 16) * kNope;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c = channel + j * 16;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        const int r = 2 * t + parity;
        keys[tile + r * kNope + c + col] = _Float16(k[i][j][t]);
        values[tile + (c + r) * 16 + col] = _Float16(v[i][j][t]);
      }
    }
  }
}

// One wave owns 16 queries of one head. At a chunk boundary carry the FP32
// running maximum, denominator and unnormalized output, not a score matrix.
__global__ __launch_bounds__(32, 1) void ExpandedMlaWmma(
    const float* q, const float* cache, const _Float16* keys,
    const _Float16* values, int begin, int depth, int rows, float2* stats,
    float* out) {
  const int col = threadIdx.x % 16, parity = threadIdx.x / 16;
  const int head = blockIdx.x, first = blockIdx.y * 16;
  const int end = min(kChunk, depth + min(first + 16, rows) - begin);
  if (end <= 0)
    return;
  const int row = min(first + col, rows - 1), query = row * kHeads + head;
  const int limit = depth + row + 1 - begin;
  const bool active = first + col < rows && limit > 0;
  Half16 qfrag[kQk / 16];
#pragma unroll
  for (int t = 0; t < kQk / 16; ++t)
    qfrag[t] = ToHalf(q + query * kQk + t * 16);
  Float8 acc[kNope / 16] = {};
  float maximum = begin ? 0.f : -INFINITY, sum = 0;
  out += query * kNope;
  if (begin && active) {
    const float2 state = stats[query];
    maximum = state.x;
    sum = state.y;
#pragma unroll
    for (int t = 0; t < kNope / 16; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j)
        acc[t][j] = out[t * 16 + 2 * j + parity];
  }
  for (int base = 0; base < end; base += 16) {
    const int tile = (head * kChunk + base) * kNope;
    Float8 s = {};
#pragma unroll
    for (int t = 0; t < kNope / 16; ++t) {
      const Half16 k =
          *reinterpret_cast<const Half16*>(keys + tile + col * kNope + 16 * t);
      s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k, qfrag[t], s);
    }
#pragma unroll
    for (int t = 0; t < kRope / 16; ++t) {
      Half16 rope = {};
      if (base + col < end)
        rope = ToHalf(cache + (base + col) * kKv + kRank + 16 * t);
      s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(rope,
                                                     qfrag[kNope / 16 + t], s);
    }
    float next = maximum;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      s[j] =
          base + 2 * j + parity < limit ? s[j] * rsqrtf(float(kQk)) : -INFINITY;
      next = fmaxf(next, s[j]);
    }
    next = fmaxf(next, __shfl_xor(next, 16));
    const float corr = expf(maximum - next);
    maximum = next;
    // Same causal singleton guard as absorbed WMMA. A future partner must
    // not affect the result, even if the partner's probability rounds to 0.
    const int last = limit - base - 1;
    Half16 weights;
    float subtotal = 0, tail = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float w = expf(s[j] - maximum);
      subtotal += w;
      const float other = __shfl_xor(w, 16);
      const _Float16 even = _Float16(parity ? other : w);
      if (last == 2 * j)
        tail = float(even);
      weights[2 * j] = last == 2 * j ? _Float16(0) : even;
      weights[2 * j + 1] = _Float16(parity ? w : other);
    }
    sum = sum * corr + (subtotal + __shfl_xor(subtotal, 16));
#pragma unroll
    for (int t = 0; t < kNope / 16; ++t) {
      const _Float16* v = values + tile + t * 16 * 16;
      const Half16 vf = *reinterpret_cast<const Half16*>(v + col * 16);
      const Float8 a = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
          vf, weights, acc[t] * corr);
      if (base < limit)
        acc[t] = a;
      // Bound overlapping V loads while Q and the full numerator are live.
      __builtin_amdgcn_sched_barrier(0);
    }
    if (tail != 0) {
#pragma unroll
      for (int t = 0; t < kNope / 16; ++t) {
        const _Float16* v = values + tile + t * 16 * 16;
#pragma unroll
        for (int j = 0; j < 8; ++j)
          acc[t][j] =
              fmaf(tail, float(v[(2 * j + parity) * 16 + last]), acc[t][j]);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
  }
  if (active) {
    if (limit > kChunk && !parity)
      stats[query] = make_float2(maximum, sum);
    const float scale = limit > kChunk ? 1.f : 1.f / sum;
#pragma unroll
    for (int t = 0; t < kNope / 16; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j)
        out[t * 16 + 2 * j + parity] = acc[t][j] * scale;
  }
}

inline hipError_t LaunchExpandedMlaWmma(
    const float* query, const float* cache, int depth, int rows,
    ExpandedMlaScratch* scratch, float2* stats, float* out,
    const ExpandedMlaWeights* weights = nullptr) {
  if (!weights)
    weights = &scratch->weights;
  const dim3 grid(kHeads, (rows + 15) / 16);
  for (int begin = 0; begin < depth + rows; begin += kChunk) {
    const int n = std::min(kChunk, depth + rows - begin);
    const float* chunk = cache + static_cast<std::size_t>(begin) * kKv;
    const dim3 expansion(kNope / 32, (n + 31) / 32, kHeads);
    ExpandKv<<<expansion, 32>>>(chunk, n, weights->wk, weights->wv,
                                scratch->keys, scratch->values);
    if (auto err = hipGetLastError(); err != hipSuccess)
      return err;
    ExpandedMlaWmma<<<grid, 32>>>(query, chunk, scratch->keys, scratch->values,
                                  begin, depth, rows, stats, out);
    if (auto err = hipGetLastError(); err != hipSuccess)
      return err;
  }
  return hipSuccess;
}

}  // namespace gufo::models::ling32_air::test
