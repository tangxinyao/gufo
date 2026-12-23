#if defined(ENGINE_ENABLE_HIP)
#include "src/models/ling32_air/kernels/ling_batch.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "src/families/qwen/hip_common/quant_ops.hpp"
#include "src/families/qwen/kernels/ops/gemm.hpp"
#include "src/families/qwen/kernels/small_batch_gemm.hpp"
#include "src/models/ling32_air/kernels/ling_warp.hpp"

namespace gufo::models::ling32_air::hip {
namespace {

// Compact single-block planner: histogram, prefix sum, group compaction and
// sentinel fill. Plan rows are expert tile groups; every nonempty row starts
// with a route index whose expert owns the group, and empty slots use `count`.
__global__ __launch_bounds__(1024) void PlanExpertsKernel(
    const unsigned* indices, unsigned count, unsigned experts,
    unsigned max_groups, unsigned* plan) {
  __shared__ unsigned count_e[kMaxPlanExperts];
  __shared__ unsigned offsets[kMaxPlanExperts + 1];
  __shared__ unsigned cursor[kMaxPlanExperts + 1];
  __shared__ unsigned sorted[kLdsRoutes];
  __shared__ unsigned total_groups;
  const unsigned tid = threadIdx.x;
  if (experts == 0 || experts > kMaxPlanExperts) {
    for (unsigned g = tid; g < max_groups; g += blockDim.x) {
      auto* slots = plan + static_cast<std::size_t>(g) * kExpertTile;
      for (unsigned s = 0; s < kExpertTile; ++s)
        slots[s] = count;
    }
    return;
  }
  for (unsigned e = tid; e < experts; e += blockDim.x)
    count_e[e] = 0;
  __syncthreads();
  for (unsigned i = tid; i < count; i += blockDim.x) {
    const unsigned e = indices[i];
    if (e < experts)
      atomicAdd(&count_e[e], 1u);
  }
  __syncthreads();
  if (tid == 0) {
    unsigned acc = 0;
    for (unsigned e = 0; e < experts; ++e) {
      offsets[e] = acc;
      acc += count_e[e];
    }
    offsets[experts] = acc;
  }
  __syncthreads();
  for (unsigned e = tid; e < experts; e += blockDim.x)
    cursor[e] = offsets[e];
  __syncthreads();
  for (unsigned i = tid; i < count; i += blockDim.x) {
    const unsigned e = indices[i];
    if (e < experts) {
      const unsigned pos = atomicAdd(&cursor[e], 1u);
      sorted[pos] = i;
    }
  }
  __syncthreads();
  if (tid == 0) {
    unsigned acc = 0;
    for (unsigned e = 0; e < experts; ++e) {
      cursor[e] = acc;
      acc += (count_e[e] + kExpertTile - 1) / kExpertTile;
    }
    cursor[experts] = acc;
    total_groups = acc;
  }
  __syncthreads();
  const unsigned groups = total_groups;
  for (unsigned g = tid; g < groups; g += blockDim.x) {
    unsigned low = 0;
    unsigned high = experts;
    while (low + 1 < high) {
      const unsigned mid = (low + high) >> 1;
      if (cursor[mid] <= g)
        low = mid;
      else
        high = mid;
    }
    const unsigned e = low;
    const unsigned local_group = g - cursor[e];
    const unsigned base = offsets[e] + local_group * kExpertTile;
    auto* slots = plan + static_cast<std::size_t>(g) * kExpertTile;
    for (unsigned s = 0; s < kExpertTile; ++s) {
      const unsigned index = local_group * kExpertTile + s;
      slots[s] = index < count_e[e] ? sorted[base + s] : count;
    }
  }
  for (unsigned g = groups + tid; g < max_groups; g += blockDim.x) {
    auto* slots = plan + static_cast<std::size_t>(g) * kExpertTile;
    for (unsigned s = 0; s < kExpertTile; ++s)
      slots[s] = count;
  }
}

// Large chunks: keep only one counter per expert in each block. Prefill
// padding (including unused groups) while the shard histograms are built.
__global__ void ExpertHistogramKernel(const unsigned* indices, unsigned count,
                                      unsigned experts, unsigned* scratch,
                                      unsigned* plan, unsigned slots,
                                      unsigned* cold, unsigned cold_slots) {
  __shared__ unsigned hist[kMaxPlanExperts];
  const unsigned tid = threadIdx.x;
  for (unsigned e = tid; e < experts; e += blockDim.x)
    hist[e] = 0;
  __syncthreads();
  const unsigned start = blockIdx.x * kRoutesPerShard;
  for (unsigned i = start + tid; i < start + kRoutesPerShard && i < count;
       i += blockDim.x) {
    const unsigned e = indices[i];
    if (e < experts)
      atomicAdd(&hist[e], 1u);
  }
  __syncthreads();
  for (unsigned e = tid; e < experts; e += blockDim.x)
    scratch[blockIdx.x * experts + e] = hist[e];
  for (unsigned i = blockIdx.x * blockDim.x + tid; i < slots + cold_slots;
       i += gridDim.x * blockDim.x) {
    if (i < slots)
      plan[i] = count;
    else
      cold[i - slots] = count;
  }
}

// Scan padded expert sizes separately for the two plans. Only pad the last
// shard of an expert: a tile may span shards, and the hot/cold decision must
// use the full chunk's load. Cold offsets start at `slots` for scatter.
__global__ void ExpertOffsetsKernel(unsigned* scratch, unsigned shards,
                                    unsigned experts, unsigned tile,
                                    unsigned slots, unsigned min_hot) {
  __shared__ uint2 prefix[kMaxPlanExperts];
  const unsigned e = threadIdx.x;
  unsigned n = 0;
  if (e < experts) {
    for (unsigned s = 0; s < shards; ++s)
      n += scratch[s * experts + e];
  }
  const bool cold = n < min_hot;
  const unsigned width = cold ? kExpertTile : tile;
  const unsigned padded = (n + width - 1) / width * width;
  uint2 sum = cold ? make_uint2(0, padded) : make_uint2(padded, 0);
  for (unsigned stride = 1; stride < experts; stride *= 2) {
    prefix[e] = sum;
    __syncthreads();
    if (e >= stride) {
      const uint2 prev = prefix[e - stride];
      sum.x += prev.x;
      sum.y += prev.y;
    }
    __syncthreads();
  }
  if (e >= experts)
    return;
  unsigned offset = (cold ? slots + sum.y : sum.x) - padded;
  for (unsigned s = 0; s < shards; ++s) {
    unsigned& entry = scratch[s * experts + e];
    const unsigned size = entry;
    entry = offset;
    offset += size;
  }
}

__global__ void ExpertScatterKernel(const unsigned* indices, unsigned count,
                                    unsigned experts, const unsigned* scratch,
                                    unsigned* plan, unsigned slots,
                                    unsigned* cold) {
  __shared__ unsigned cursor[kMaxPlanExperts];
  const unsigned tid = threadIdx.x;
  for (unsigned e = tid; e < experts; e += blockDim.x)
    cursor[e] = scratch[blockIdx.x * experts + e];
  __syncthreads();
  const unsigned start = blockIdx.x * kRoutesPerShard;
  for (unsigned i = start + tid; i < start + kRoutesPerShard && i < count;
       i += blockDim.x) {
    const unsigned e = indices[i];
    if (e >= experts)
      continue;
    const unsigned pos = atomicAdd(&cursor[e], 1u);
    if (pos < slots)
      plan[pos] = i;
    else
      cold[pos - slots] = i;
  }
}

__device__ __forceinline__ void SyncExpertTile() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __syncthreads();
  asm volatile("" ::: "memory");
}

// Exact grouped-expert projection with LDS activation staging. One block
// owns Rows output rows per wave and up to eight routes of one expert; every
// route keeps the scalar GEMV's per-lane sub-block order and XOR reduction.
template<GgmlType Type, unsigned Rows>
__launch_bounds__(512, 2) __global__
    void TiledExpertsExactKernel(const void* matrix, const float* x, float* y,
                                 const unsigned* indices, const unsigned* plan,
                                 unsigned rows, unsigned cols, unsigned count,
                                 unsigned divisor) {
  constexpr unsigned kSlots = kExpertTile;
  constexpr std::size_t kStride = 16 + 4;
  constexpr std::size_t kTileStride = 32 * kStride;
  __shared__ float staged_x[kSlots * kTileStride];
  __shared__ float staged_sums[kSlots * 32];

  const unsigned* slots = plan + blockIdx.y * kSlots;
  if (slots[0] == count)
    return;
  const unsigned expert = indices[slots[0]];
  const unsigned lid = threadIdx.x & 31u;
  const unsigned warp = threadIdx.x >> 5u;
  const unsigned live_rows = rows;
  const unsigned row_base = (blockIdx.x * 16 + warp) * Rows;

  const char* weight_expert = static_cast<const char*>(matrix) +
                              static_cast<std::size_t>(expert) * rows *
                                  ::gufo::hip::QuantRowBytes(Type, cols);
  const std::size_t row_bytes = ::gufo::hip::QuantRowBytes(Type, cols);
  const float* input_ptrs[kSlots] = {};
  float* output_ptrs[kSlots] = {};
  bool live[kSlots] = {};
  for (unsigned t = 0; t < kSlots; ++t) {
    const unsigned i = slots[t];
    if (i != count) {
      live[t] = true;
      input_ptrs[t] = x + static_cast<std::size_t>(i / divisor) * cols;
      output_ptrs[t] = y + static_cast<std::size_t>(i) * rows;
    }
  }
  const std::size_t num_sub = cols / 16;
  float sums[Rows][kSlots]{};
  for (std::size_t tile_base = 0; tile_base < num_sub; tile_base += 32) {
    for (unsigned flat = threadIdx.x; flat < kSlots * 32; flat += blockDim.x) {
      const unsigned t = flat / 32;
      const std::size_t sub = tile_base + (flat % 32);
      float* dst = staged_x + t * kTileStride + (flat % 32) * kStride;
      float total = 0.0F;
      for (std::size_t group = 0; group < 4; ++group) {
        float4 v = {0.0F, 0.0F, 0.0F, 0.0F};
        if (live[t] && sub < num_sub) {
          v = *reinterpret_cast<const float4*>(input_ptrs[t] + sub * 16 +
                                               group * 4);
        }
        *reinterpret_cast<float4*>(dst + group * 4) = v;
        total += v.x;
        total += v.y;
        total += v.z;
        total += v.w;
      }
      staged_sums[t * 32 + (flat % 32)] = total;
    }
    SyncExpertTile();

    const std::size_t sub = tile_base + lid;
    if (sub < num_sub) {
      ::gufo::hip::QuantSub16 decoded[Rows];
      bool row_live[Rows];
#pragma unroll
      for (unsigned r = 0; r < Rows; ++r) {
        const unsigned row = row_base + r;
        row_live[r] = row < live_rows;
        const unsigned safe_row = row_live[r] ? row : (live_rows - 1);
        ::gufo::hip::DecodeQuantSub16<true>(
            Type,
            weight_expert + static_cast<std::size_t>(safe_row) * row_bytes, sub,
            decoded[r]);
      }
#pragma unroll
      for (unsigned t = 0; t < kSlots; ++t) {
        if (!live[t])
          continue;
        const float xsum = staged_sums[t * 32 + lid];
        const float* src = staged_x + t * kTileStride + lid * kStride;
        float4 xv[4];
        *reinterpret_cast<float4*>(&xv[0]) =
            *reinterpret_cast<const float4*>(src);
        *reinterpret_cast<float4*>(&xv[1]) =
            *reinterpret_cast<const float4*>(src + 4);
        *reinterpret_cast<float4*>(&xv[2]) =
            *reinterpret_cast<const float4*>(src + 8);
        *reinterpret_cast<float4*>(&xv[3]) =
            *reinterpret_cast<const float4*>(src + 12);
        const float* xb = reinterpret_cast<const float*>(xv);
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
          if (!row_live[r])
            continue;
          float dot = 0.0F;
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            dot += static_cast<float>(decoded[r].q[j]) * xb[j];
          }
          sums[r][t] += (decoded[r].scale * dot) - (decoded[r].offset * xsum);
        }
      }
    }
    SyncExpertTile();
  }
#pragma unroll
  for (unsigned r = 0; r < Rows; ++r) {
    const unsigned row = row_base + r;
    if (row >= live_rows)
      continue;
#pragma unroll
    for (unsigned t = 0; t < kSlots; ++t) {
      if (!live[t])
        continue;
      float value = sums[r][t];
      for (int off = 16; off; off >>= 1)
        value += XorLane(value, off);
      if (lid == 0)
        output_ptrs[t][row] = value;
    }
  }
}

// Fused gate/up grouped expert projection: both matrices share the same
// expert plan and LDS activation stage, preserving each output's exact scalar
// accumulation order.
template<GgmlType Type, unsigned Rows>
__launch_bounds__(512, 2) __global__
    void TiledExpertsGateUpExactKernel(const void* matrix0, const void* matrix1,
                                       const float* x, float* y_act,
                                       const unsigned* indices,
                                       const unsigned* plan, unsigned rows,
                                       unsigned cols, unsigned count,
                                       unsigned divisor, float limit) {
  constexpr unsigned kSlots = kExpertTile;
  constexpr std::size_t kStride = 16 + 4;
  constexpr std::size_t kTileStride = 32 * kStride;
  __shared__ float staged_x[kSlots * kTileStride];
  __shared__ float staged_sums[kSlots * 32];

  const unsigned* slots = plan + blockIdx.y * kSlots;
  if (slots[0] == count)
    return;
  const unsigned expert = indices[slots[0]];
  const unsigned lid = threadIdx.x & 31u;
  const unsigned warp = threadIdx.x >> 5u;
  const unsigned row_base = (blockIdx.x * 16 + warp) * Rows;
  const std::size_t row_bytes = ::gufo::hip::QuantRowBytes(Type, cols);
  const std::size_t expert_row = static_cast<std::size_t>(expert) * rows;
  const char* w0 = static_cast<const char*>(matrix0) + expert_row * row_bytes;
  const char* w1 = static_cast<const char*>(matrix1) + expert_row * row_bytes;
  const float* input_ptrs[kSlots] = {};
  float* out_act[kSlots] = {};
  bool live[kSlots] = {};
  for (unsigned t = 0; t < kSlots; ++t) {
    const unsigned i = slots[t];
    if (i != count) {
      live[t] = true;
      input_ptrs[t] = x + static_cast<std::size_t>(i / divisor) * cols;
      out_act[t] = y_act + static_cast<std::size_t>(i) * rows;
    }
  }
  const std::size_t num_sub = cols / 16;
  float sums[Rows][kSlots][2]{};
  for (std::size_t tile_base = 0; tile_base < num_sub; tile_base += 32) {
    for (unsigned flat = threadIdx.x; flat < kSlots * 32; flat += blockDim.x) {
      const unsigned t = flat / 32;
      const std::size_t sub = tile_base + (flat % 32);
      float* dst = staged_x + t * kTileStride + (flat % 32) * kStride;
      float total = 0.0F;
      for (std::size_t group = 0; group < 4; ++group) {
        float4 v = {0.0F, 0.0F, 0.0F, 0.0F};
        if (live[t] && sub < num_sub) {
          v = *reinterpret_cast<const float4*>(input_ptrs[t] + sub * 16 +
                                               group * 4);
        }
        *reinterpret_cast<float4*>(dst + group * 4) = v;
        total += v.x;
        total += v.y;
        total += v.z;
        total += v.w;
      }
      staged_sums[t * 32 + (flat % 32)] = total;
    }
    SyncExpertTile();
    const std::size_t sub = tile_base + lid;
    if (sub < num_sub) {
      ::gufo::hip::QuantSub16 d0[Rows];
      ::gufo::hip::QuantSub16 d1[Rows];
      bool row_live[Rows];
#pragma unroll
      for (unsigned r = 0; r < Rows; ++r) {
        const unsigned row = row_base + r;
        row_live[r] = row < rows;
        const unsigned safe_row = row_live[r] ? row : (rows - 1);
        const std::size_t off = static_cast<std::size_t>(safe_row) * row_bytes;
        ::gufo::hip::DecodeQuantSub16<true>(Type, w0 + off, sub, d0[r]);
        ::gufo::hip::DecodeQuantSub16<true>(Type, w1 + off, sub, d1[r]);
      }
#pragma unroll
      for (unsigned t = 0; t < kSlots; ++t) {
        if (!live[t])
          continue;
        const float xsum = staged_sums[t * 32 + lid];
        const float* src = staged_x + t * kTileStride + lid * kStride;
        float xb[16];
        *reinterpret_cast<float4*>(xb) = *reinterpret_cast<const float4*>(src);
        *reinterpret_cast<float4*>(xb + 4) =
            *reinterpret_cast<const float4*>(src + 4);
        *reinterpret_cast<float4*>(xb + 8) =
            *reinterpret_cast<const float4*>(src + 8);
        *reinterpret_cast<float4*>(xb + 12) =
            *reinterpret_cast<const float4*>(src + 12);
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
          if (!row_live[r])
            continue;
          float dot0 = 0.0F;
          float dot1 = 0.0F;
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            dot0 += static_cast<float>(d0[r].q[j]) * xb[j];
            dot1 += static_cast<float>(d1[r].q[j]) * xb[j];
          }
          sums[r][t][0] += (d0[r].scale * dot0) - (d0[r].offset * xsum);
          sums[r][t][1] += (d1[r].scale * dot1) - (d1[r].offset * xsum);
        }
      }
    }
    SyncExpertTile();
  }
#pragma unroll
  for (unsigned r = 0; r < Rows; ++r) {
    const unsigned row = row_base + r;
    if (row >= rows)
      continue;
#pragma unroll
    for (unsigned t = 0; t < kSlots; ++t) {
      if (!live[t])
        continue;
      float v0 = sums[r][t][0];
      float v1 = sums[r][t][1];
      for (int off = 16; off; off >>= 1) {
        v0 += XorLane(v0, off);
        v1 += XorLane(v1, off);
      }
      if (lid == 0) {
        float g = v0 * (1.0F / (1.0F + expf(-v0)));
        float u = v1;
        if (limit > 1e-6F) {
          g = fminf(g, limit);
          u = fminf(fmaxf(u, -limit), limit);
        }
        out_act[t][row] = g * u;
      }
    }
  }
}

// Batched per-head F32 dot: one block owns one head and OutRows consecutive
// output rows, reusing each token's activation vector across them. The
// per-output dot and reduction tree match LingHeadDotKernel exactly.
template<unsigned Columns, unsigned OutRows>
__global__ void LingHeadBatchKernel(const float* __restrict__ matrix,
                                    const float* __restrict__ x,
                                    float* __restrict__ y, unsigned rows,
                                    unsigned heads, unsigned stride,
                                    unsigned batch) {
  static_assert(Columns == 128 || Columns == 512);
  constexpr unsigned kWaves = Columns / 128;
  extern __shared__ float partial[];
  const unsigned tid = threadIdx.x;
  const unsigned head = blockIdx.y;
  const unsigned out_base = blockIdx.x * OutRows;
  const unsigned warp = tid >> 5u;
  const unsigned lane = tid & 31u;
  float4 w[OutRows];
#pragma unroll
  for (unsigned r = 0; r < OutRows; ++r) {
    const unsigned out = out_base + r;
    if (out < rows) {
      const float4* wrow = reinterpret_cast<const float4*>(
          matrix + (static_cast<std::size_t>(head) * rows + out) * Columns);
      w[r] = wrow[tid];
    } else {
      w[r] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    }
  }
  if constexpr (kWaves == 1) {
    for (unsigned t = 0; t < batch; ++t) {
      const std::size_t bh = static_cast<std::size_t>(t) * heads + head;
      const float4* xrow = reinterpret_cast<const float4*>(x + bh * stride);
      const float4 b = xrow[tid];
#pragma unroll
      for (unsigned r = 0; r < OutRows; ++r) {
        float sum = w[r].x * b.x + w[r].y * b.y + w[r].z * b.z + w[r].w * b.w;
        for (int off = 16; off; off >>= 1)
          sum += XorLane(sum, off);
        if (lane == 0 && out_base + r < rows)
          y[bh * rows + out_base + r] = sum;
      }
    }
    return;
  } else {
    for (unsigned t = 0; t < batch; ++t) {
      const std::size_t bh = static_cast<std::size_t>(t) * heads + head;
      const float4* xrow = reinterpret_cast<const float4*>(x + bh * stride);
      const float4 b = xrow[tid];
#pragma unroll
      for (unsigned r = 0; r < OutRows; ++r) {
        float sum = w[r].x * b.x + w[r].y * b.y + w[r].z * b.z + w[r].w * b.w;
        for (int off = 16; off; off >>= 1)
          sum += XorLane(sum, off);
        if (lane == 0)
          partial[(r * kWaves + warp) * batch + t] = sum;
      }
    }
    __syncthreads();
    for (unsigned t = tid; t < batch; t += blockDim.x) {
      const std::size_t bh = static_cast<std::size_t>(t) * heads + head;
#pragma unroll
      for (unsigned r = 0; r < OutRows; ++r) {
        if (out_base + r >= rows)
          continue;
        const float* p = partial + (r * kWaves) * batch + t;
        float sum = p[0] + p[2 * batch];
        sum += p[1 * batch] + p[3 * batch];
        y[bh * rows + out_base + r] = sum;
      }
    }
  }
}

// The two widened MLA matrices have 128 and 512 columns. The generic
// 256-thread float4 GEMV has only one and four nonzero wave sums here.
// Omit the empty waves but retain the second XOR tree for the wider dot.
template<unsigned Columns>
__global__ void LingHeadDotKernel(const float* matrix, const float* x, float* y,
                                  unsigned rows, unsigned stride) {
  static_assert(Columns == 128 || Columns == 512 || Columns == 2560);
  constexpr auto waves = Columns < 1024 ? Columns / 128 : 8;
  const auto tid = threadIdx.x;
  const auto head = blockIdx.y;
  const auto bh = blockIdx.z * gridDim.y + head;
  const auto* w = matrix + (head * rows + blockIdx.x) * Columns;
  float sum = 0;
  // The F32 router uses all eight waves and two or three float4 groups.
  for (unsigned i = tid; i < Columns / 4; i += waves * 32) {
    const float4 a = reinterpret_cast<const float4*>(w)[i];
    const float4 b = reinterpret_cast<const float4*>(x + bh * stride)[i];
    sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  }
  for (int offset = 16; offset; offset >>= 1)
    sum += XorLane(sum, offset);
  if constexpr (waves > 1) {
    __shared__ float partial[waves];
    if (tid % 32 == 0)
      partial[tid / 32] = sum;
    __syncthreads();
    if (tid >= 32)
      return;
    sum = tid < waves ? partial[tid] : 0.0F;
    for (int offset = waves / 2; offset; offset >>= 1)
      sum += XorLane(sum, offset);
  }
  if (tid == 0)
    y[bh * rows + blockIdx.x] = sum;
}

__global__ void LingConcat2Kernel(const float* a, const float* b, float* out,
                                  unsigned rows, unsigned dim) {
  const unsigned stride = 2 * dim;
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * stride)
    return;
  const unsigned row = i / stride;
  const unsigned col = i % stride;
  out[i] = col < dim ? a[row * dim + col] : b[row * dim + (col - dim)];
}

// Batched F32 router projection: one block per output row, weights loaded
// once into registers and reused across all token rows. Per-token dot and
// reduction match LingHeadDotKernel/FastGEMV threshold widths exactly.
__global__ void LingRouterBatchKernel(const float* __restrict__ matrix,
                                      const float* __restrict__ x,
                                      float* __restrict__ y, unsigned rows,
                                      unsigned cols, unsigned batch) {
  constexpr unsigned kWaves = 8;
  extern __shared__ float partial[];
  const unsigned tid = threadIdx.x;
  const unsigned out = blockIdx.x;
  const unsigned chunks = cols / 4;
  const unsigned warp = tid >> 5u;
  const float4* w4 = reinterpret_cast<const float4*>(
      matrix + static_cast<std::size_t>(out) * cols);
  float4 wv[3] = {};
#pragma unroll
  for (unsigned k = 0; k < 3; ++k) {
    const unsigned i = tid + k * 256;
    if (i < chunks)
      wv[k] = w4[i];
  }
  // Compute every token's per-warp partial without inter-token barriers;
  // the cross-warp tree runs once after one barrier for the whole batch.
  for (unsigned t = 0; t < batch; ++t) {
    const float4* x4 =
        reinterpret_cast<const float4*>(x + static_cast<std::size_t>(t) * cols);
    float sum = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < 3; ++k) {
      const unsigned i = tid + k * 256;
      if (i < chunks) {
        const float4 b = x4[i];
        sum += wv[k].x * b.x + wv[k].y * b.y + wv[k].z * b.z + wv[k].w * b.w;
      }
    }
    for (int off = 16; off; off >>= 1)
      sum += XorLane(sum, off);
    if ((tid & 31u) == 0)
      partial[warp * batch + t] = sum;
  }
  __syncthreads();
  for (unsigned t = tid; t < batch; t += blockDim.x) {
    const float p0 = partial[0 * batch + t];
    const float p1 = partial[1 * batch + t];
    const float p2 = partial[2 * batch + t];
    const float p3 = partial[3 * batch + t];
    const float p4 = partial[4 * batch + t];
    const float p5 = partial[5 * batch + t];
    const float p6 = partial[6 * batch + t];
    const float p7 = partial[7 * batch + t];
    float sum = p0 + p4;
    sum += p2 + p6;
    sum += (p1 + p5) + (p3 + p7);
    y[static_cast<std::size_t>(t) * rows + out] = sum;
  }
  (void)kWaves;
}

// Reuse each activation load across four experts. Tile tokens independently
// so LDS stays at 4 KiB and the grid grows with prefill length. The 256
// threads still own exactly the same float4 groups as LingRouterBatchKernel.
constexpr unsigned kRouterRows = 4;
constexpr unsigned kRouterTokens = 32;

__global__ void LingRouterTiledKernel(const float* __restrict__ matrix,
                                      const float* __restrict__ x,
                                      float* __restrict__ y, unsigned batch) {
  constexpr unsigned kChunks = 2560 / 4;
  constexpr unsigned kTile = kRouterTokens * kRouterRows;
  __shared__ float partial[8][kTile];
  const unsigned tid = threadIdx.x;
  const unsigned out = blockIdx.x * kRouterRows;
  const unsigned first = blockIdx.y * kRouterTokens;
  const unsigned count = min(kRouterTokens, batch - first);
  const auto* w4 = reinterpret_cast<const float4*>(matrix) + out * kChunks;
  const auto* x4 = reinterpret_cast<const float4*>(x) + first * kChunks;
  float4 wv[kRouterRows][3] = {};
#pragma unroll
  for (unsigned k = 0; k < 3; ++k) {
    const unsigned i = tid + k * 256;
    if (i < kChunks) {
#pragma unroll
      for (unsigned r = 0; r < kRouterRows; ++r)
        wv[r][k] = w4[r * kChunks + i];
    }
  }
  for (unsigned t = 0; t < count; ++t) {
    float sum[kRouterRows] = {};
#pragma unroll
    for (unsigned k = 0; k < 3; ++k) {
      const unsigned i = tid + k * 256;
      if (i < kChunks) {
        const float4 b = x4[t * kChunks + i];
#pragma unroll
        for (unsigned r = 0; r < kRouterRows; ++r) {
          const float4 a = wv[r][k];
          sum[r] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
      }
    }
#pragma unroll
    for (unsigned r = 0; r < kRouterRows; ++r)
      sum[r] = WarpSum(sum[r]);
    if ((tid & 31u) == 0) {
#pragma unroll
      for (unsigned r = 0; r < kRouterRows; ++r)
        partial[tid >> 5u][t * kRouterRows + r] = sum[r];
    }
  }
  __syncthreads();
  if (tid < count * kRouterRows) {
    float sum = partial[0][tid] + partial[4][tid];
    sum += partial[2][tid] + partial[6][tid];
    sum += (partial[1][tid] + partial[5][tid]) +
           (partial[3][tid] + partial[7][tid]);
    y[(first + tid / kRouterRows) * 512 + out + tid % kRouterRows] = sum;
  }
}

__global__ void LingArgmaxKernel(const float* logits, unsigned vocab,
                                 unsigned* out) {
  const unsigned row = blockIdx.x;
  const unsigned tid = threadIdx.x;
  const float* values = logits + static_cast<std::size_t>(row) * vocab;
  if (isnan(values[0])) {
    if (tid == 0)
      out[row] = 0;
    return;
  }
  __shared__ float s_val[256];
  __shared__ unsigned s_idx[256];
  float best_val = -INFINITY;
  unsigned best_idx = 0xFFFFFFFFU;
  for (unsigned i = tid; i < vocab; i += blockDim.x) {
    const float v = values[i];
    if (v > best_val || (v == best_val && i < best_idx)) {
      best_val = v;
      best_idx = i;
    }
  }
  s_val[tid] = best_val;
  s_idx[tid] = best_idx;
  __syncthreads();
  for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      const float other_val = s_val[tid + stride];
      const unsigned other_idx = s_idx[tid + stride];
      if (other_val > s_val[tid] ||
          (other_val == s_val[tid] && other_idx < s_idx[tid])) {
        s_val[tid] = other_val;
        s_idx[tid] = other_idx;
      }
    }
    __syncthreads();
  }
  if (tid == 0)
    out[row] = s_idx[0];
}

__global__ void LingNormKernel(const float* x, const float* weight, float* y,
                               std::size_t dim, float eps, unsigned stride) {
  __shared__ float sums[256];
  const auto tid = threadIdx.x;
  x += blockIdx.x * stride;
  y += blockIdx.x * dim;
  float sum = 0.0F;
  for (std::size_t i = tid; i < dim; i += blockDim.x)
    sum += x[i] * x[i];
  sums[tid] = sum;
  __syncthreads();
  for (auto s = blockDim.x / 2; s; s >>= 1) {
    if (tid < s)
      sums[tid] += sums[tid + s];
    __syncthreads();
  }
  const float scale = rsqrtf(sums[0] / static_cast<float>(dim) + eps);
  for (std::size_t i = tid; i < dim; i += blockDim.x)
    y[i] = (x[i] * scale) * weight[i];
}
}  // namespace

void PlanLingExpertShards(const unsigned* indices, unsigned count,
                          unsigned experts, unsigned* scratch, unsigned tile,
                          unsigned* plan, unsigned* cold_plan,
                          unsigned min_hot) {
  if (!scratch || count <= kLdsRoutes || count > kMaxRoutes || !experts ||
      experts > kMaxPlanExperts || !tile || (min_hot > 1 && !cold_plan))
    throw std::invalid_argument("invalid Ling sharded expert plan or scratch");
  const unsigned shards = (count + kRoutesPerShard - 1) / kRoutesPerShard;
  const unsigned slots = LingExpertPlanGroups(count, experts, tile) * tile;
  const unsigned cold_slots =
      cold_plan ? LingExpertPlanGroups(count, experts) * kExpertTile : 0;
  ExpertHistogramKernel<<<shards, 256>>>(indices, count, experts, scratch, plan,
                                         slots, cold_plan, cold_slots);
  ExpertOffsetsKernel<<<1, kMaxPlanExperts>>>(scratch, shards, experts, tile,
                                              slots, min_hot);
  ExpertScatterKernel<<<shards, 256>>>(indices, count, experts, scratch, plan,
                                       slots, cold_plan);
}

void PlanLingExperts(const unsigned* indices, unsigned count, unsigned* plan,
                     unsigned experts, unsigned* scratch) {
  if (count == 0 || experts == 0 || experts > kMaxPlanExperts)
    return;
  if (count > kLdsRoutes)
    return PlanLingExpertShards(indices, count, experts, scratch, kExpertTile,
                                plan);
  const unsigned groups = LingExpertPlanGroups(count, experts);
  PlanExpertsKernel<<<1, 1024>>>(indices, count, experts, groups, plan);
}

void LaunchLingTiledExperts(const LingTensor& matrix, const float* x, float* y,
                            const unsigned* indices, const unsigned* plan,
                            unsigned count, unsigned input_divisor,
                            unsigned experts) {
  const auto launch = [&]<GgmlType Type, unsigned Rows>() {
    const unsigned rows_per_block = 16 * Rows;
    const dim3 grid((matrix.ne[1] + rows_per_block - 1) / rows_per_block,
                    LingExpertPlanGroups(count, experts));
    TiledExpertsExactKernel<Type, Rows>
        <<<grid, 512>>>(matrix.data, x, y, indices, plan, matrix.ne[1],
                        matrix.ne[0], count, input_divisor);
  };
  if (matrix.type == GgmlType::kQ4_K) {
    launch.template operator()<GgmlType::kQ4_K, 4>();
  } else {
    launch.template operator()<GgmlType::kQ6_K, 4>();
  }
}

namespace {

// Exact FP32-activation K-quant projection. The shared Qwen kernel stages each
// activation sub-block in LDS once per block of sixteen output-row warps and
// keeps every token's original scalar dot-product order and descending XOR
// reduction. Token groups of eight share the launch; the caller splits a
// ragged tail into its own exact-width launch.
template<GgmlType Type>
constexpr std::size_t ExactRowsPerWave = Type == GgmlType::kQ4_K ? 4 : 2;

template<GgmlType Type, unsigned Batch, unsigned Groups>
void LaunchExactRows(const void* w, const float* x, float* y, std::size_t m,
                     std::size_t k, hipStream_t stream) {
  constexpr std::size_t kRows = ExactRowsPerWave<Type>;
  constexpr std::size_t kRowsPerBlock = 16 * kRows;
  const dim3 grid(static_cast<unsigned>(
      ((m + kRowsPerBlock - 1) / kRowsPerBlock) * Groups));
  ::gufo::hip::SmallBatchKQuantExactFp32GEMMKernel<16, Batch, kRows, Type, 1,
                                                   12, Groups, true>
      <<<grid, 512, 0, stream>>>(w, x, y, m, k);
}

template<GgmlType Type>
void LaunchExactGroups(const void* w, const float* x, float* y,
                       std::uint32_t batch, std::size_t m, std::size_t k,
                       hipStream_t stream) {
  // Full eight-row groups in one grid, then an exact-width tail. Keeping the
  // tail width equal to the remaining rows avoids staging unused tokens.
  const std::uint32_t groups = batch / 8;
  if (groups != 0) {
    switch (groups) {
      case 1:
        LaunchExactRows<Type, 8, 1>(w, x, y, m, k, stream);
        break;
      case 2:
        LaunchExactRows<Type, 8, 2>(w, x, y, m, k, stream);
        break;
      case 3:
        LaunchExactRows<Type, 8, 3>(w, x, y, m, k, stream);
        break;
      case 4:
        LaunchExactRows<Type, 8, 4>(w, x, y, m, k, stream);
        break;
      case 5:
        LaunchExactRows<Type, 8, 5>(w, x, y, m, k, stream);
        break;
      case 6:
        LaunchExactRows<Type, 8, 6>(w, x, y, m, k, stream);
        break;
      case 7:
        LaunchExactRows<Type, 8, 7>(w, x, y, m, k, stream);
        break;
      default:
        LaunchExactRows<Type, 8, 8>(w, x, y, m, k, stream);
        break;
    }
  }
  const std::uint32_t tail = batch % 8;
  if (tail == 0) {
    return;
  }
  const std::size_t offset = static_cast<std::size_t>(groups) * 8;
  const float* tail_x = x + offset * k;
  float* tail_y = y + offset * m;
  switch (tail) {
    case 1:
      LaunchExactRows<Type, 1, 1>(w, tail_x, tail_y, m, k, stream);
      break;
    case 2:
      LaunchExactRows<Type, 2, 1>(w, tail_x, tail_y, m, k, stream);
      break;
    case 3:
      LaunchExactRows<Type, 3, 1>(w, tail_x, tail_y, m, k, stream);
      break;
    case 4:
      LaunchExactRows<Type, 4, 1>(w, tail_x, tail_y, m, k, stream);
      break;
    case 5:
      LaunchExactRows<Type, 5, 1>(w, tail_x, tail_y, m, k, stream);
      break;
    case 6:
      LaunchExactRows<Type, 6, 1>(w, tail_x, tail_y, m, k, stream);
      break;
    default:
      LaunchExactRows<Type, 7, 1>(w, tail_x, tail_y, m, k, stream);
      break;
  }
}

template<GgmlType Type, unsigned Rows, unsigned Groups>
void LaunchExactSixteenLanes(const void* w, const float* x, float* y,
                             std::size_t m, std::size_t k, hipStream_t stream) {
  constexpr std::size_t kRowsPerBlock = 16 * Rows;
  const dim3 grid(static_cast<unsigned>(
      ((m + kRowsPerBlock - 1) / kRowsPerBlock) * Groups));
  ::gufo::hip::SmallBatchKQuantExactFp32GEMMKernel<16, 16, Rows, Type, 1, 12,
                                                   Groups, true, 16, 32, 32>
      <<<grid, 512, 0, stream>>>(w, x, y, m, k);
}

template<GgmlType Type, unsigned Rows>
void LaunchExactSixteenLanesGroups(const void* w, const float* x, float* y,
                                   std::uint32_t batch, std::size_t m,
                                   std::size_t k, hipStream_t stream) {
  const unsigned groups = std::min<std::uint32_t>(4, batch / 16);
  std::uint32_t done = 0;
  if (groups != 0) {
    switch (groups) {
      case 1:
        LaunchExactSixteenLanes<Type, Rows, 1>(w, x, y, m, k, stream);
        break;
      case 2:
        LaunchExactSixteenLanes<Type, Rows, 2>(w, x, y, m, k, stream);
        break;
      case 3:
        LaunchExactSixteenLanes<Type, Rows, 3>(w, x, y, m, k, stream);
        break;
      default:
        LaunchExactSixteenLanes<Type, Rows, 4>(w, x, y, m, k, stream);
        break;
    }
    done = groups * 16;
  }
  if (batch > done && batch <= 64) {
    LaunchExactGroups<Type>(w, x + done * k, y + done * m, batch - done, m, k,
                            stream);
  }
}

bool FitsExactIndices(std::uint32_t batch, std::uint32_t out_dim,
                      std::uint32_t in_dim, GgmlType type) {
  constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
  const std::size_t row_bytes = RowBytes(type, in_dim);
  if (row_bytes == 0 || in_dim % 16 != 0 ||
      (in_dim % 256 != 0 && type != GgmlType::kQ4_K &&
       type != GgmlType::kQ6_K)) {
    return false;
  }
  return batch <= limit / out_dim && in_dim <= limit / batch &&
         out_dim <= limit / row_bytes &&
         std::uint64_t(out_dim) * row_bytes <= limit &&
         std::uint64_t(in_dim) * sizeof(float) <= limit;
}

}  // namespace

void LaunchLingTiledExpertsGateUp(const LingTensor& gate, const LingTensor& up,
                                  const float* x, float* y_act,
                                  const unsigned* indices, const unsigned* plan,
                                  unsigned count, unsigned input_divisor,
                                  float limit, unsigned experts) {
  const auto launch = [&]<GgmlType Type, unsigned Rows>() {
    const unsigned rows_per_block = 16 * Rows;
    const dim3 grid((gate.ne[1] + rows_per_block - 1) / rows_per_block,
                    LingExpertPlanGroups(count, experts));
    TiledExpertsGateUpExactKernel<Type, Rows>
        <<<grid, 512>>>(gate.data, up.data, x, y_act, indices, plan, gate.ne[1],
                        gate.ne[0], count, input_divisor, limit);
  };
  if (gate.type == GgmlType::kQ4_K && up.type == GgmlType::kQ4_K) {
    launch.template operator()<GgmlType::kQ4_K, 4>();
  } else if (gate.type == GgmlType::kQ6_K && up.type == GgmlType::kQ6_K) {
    launch.template operator()<GgmlType::kQ6_K, 2>();
  } else {
    throw std::invalid_argument("fused expert gate/up type mismatch");
  }
}

bool LaunchLingTiledExpertsSweep(int variant, const LingTensor& matrix,
                                 const float* x, float* y,
                                 const unsigned* indices, const unsigned* plan,
                                 unsigned count, unsigned input_divisor,
                                 unsigned experts) {
  const auto launch = [&]<GgmlType Type, unsigned Rows>() {
    const unsigned rows_per_block = 16 * Rows;
    const dim3 grid((matrix.ne[1] + rows_per_block - 1) / rows_per_block,
                    LingExpertPlanGroups(count, experts));
    TiledExpertsExactKernel<Type, Rows>
        <<<grid, 512>>>(matrix.data, x, y, indices, plan, matrix.ne[1],
                        matrix.ne[0], count, input_divisor);
  };
  const auto dispatch = [&]<GgmlType Type>() {
    switch (variant) {
      case 0:
        launch.template operator()<Type, 2>();
        return true;
      case 1:
        launch.template operator()<Type, 3>();
        return true;
      case 2:
        launch.template operator()<Type, 4>();
        return true;
      case 3:
        launch.template operator()<Type, 5>();
        return true;
      case 4:
        launch.template operator()<Type, 6>();
        return true;
      default:
        return false;
    }
  };
  return matrix.type == GgmlType::kQ4_K
             ? dispatch.template operator()<GgmlType::kQ4_K>()
             : dispatch.template operator()<GgmlType::kQ6_K>();
}

bool LaunchLingTiledExpertsGateUpSweep(int variant, const LingTensor& gate,
                                       const LingTensor& up, const float* x,
                                       float* y_act, const unsigned* indices,
                                       const unsigned* plan, unsigned count,
                                       unsigned input_divisor, float limit,
                                       unsigned experts) {
  const auto launch = [&]<GgmlType Type, unsigned Rows>() {
    const unsigned rows_per_block = 16 * Rows;
    const dim3 grid((gate.ne[1] + rows_per_block - 1) / rows_per_block,
                    LingExpertPlanGroups(count, experts));
    TiledExpertsGateUpExactKernel<Type, Rows>
        <<<grid, 512>>>(gate.data, up.data, x, y_act, indices, plan, gate.ne[1],
                        gate.ne[0], count, input_divisor, limit);
  };
  const auto dispatch = [&]<GgmlType Type>() {
    switch (variant) {
      case 0:
        launch.template operator()<Type, 1>();
        return true;
      case 1:
        launch.template operator()<Type, 2>();
        return true;
      case 2:
        launch.template operator()<Type, 3>();
        return true;
      case 3:
        launch.template operator()<Type, 4>();
        return true;
      default:
        return false;
    }
  };
  if (gate.type != up.type)
    return false;
  return gate.type == GgmlType::kQ4_K
             ? dispatch.template operator()<GgmlType::kQ4_K>()
             : dispatch.template operator()<GgmlType::kQ6_K>();
}

// Small batches and the quant benchmark's original-kernel control.
void LaunchLingRouterOriginal(const float* matrix, const float* x, float* y,
                              unsigned batch) {
  for (unsigned offset = 0; offset < batch; offset += 1024) {
    const unsigned n = std::min(1024u, batch - offset);
    LingRouterBatchKernel<<<512, 256, 8 * n * sizeof(float)>>>(
        matrix, x + offset * 2560, y + offset * 512, 512, 2560, n);
  }
}

void LaunchLingProjection(const LingTensor& matrix, const float* x, float* y,
                          std::uint32_t batch, std::uint32_t in_dim,
                          std::uint32_t out_dim) {
  if ((matrix.type == GgmlType::kQ4_K || matrix.type == GgmlType::kQ6_K) &&
      FitsExactIndices(batch, out_dim, in_dim, matrix.type)) {
    // Shared expert Gate/Up: the usual 16 waves x 4 outputs leave just 12
    // blocks for a short batch. Use 48 blocks, still staging all tokens in
    // one pass and keeping each output's 32-lane dot and reduction intact.
    // Check the original batch here, not a tail of a larger projection.
    if (matrix.type == GgmlType::kQ4_K && in_dim == 2560 && out_dim == 768 &&
        batch >= 2 && batch <= 8) {
      const auto launch = [&]<unsigned Batch>() {
        constexpr unsigned kWaves = 8;
        constexpr unsigned kRows = 2;
        const dim3 grid(out_dim / (kWaves * kRows));
        ::gufo::hip::SmallBatchKQuantExactFp32GEMMKernel<
            kWaves, Batch, kRows, GgmlType::kQ4_K, 1, 12, 1, true>
            <<<grid, kWaves * 32>>>(matrix.data, x, y, out_dim, in_dim);
      };
      switch (batch) {
        case 2:
          return launch.template operator()<2>();
        case 3:
          return launch.template operator()<3>();
        case 4:
          return launch.template operator()<4>();
        case 5:
          return launch.template operator()<5>();
        case 6:
          return launch.template operator()<6>();
        case 7:
          return launch.template operator()<7>();
        case 8:
          return launch.template operator()<8>();
      }
    }
    // The exact kernel supports up to eight eight-row groups (64 rows);
    // slice larger logical chunks without changing any token's arithmetic.
    for (std::uint32_t offset = 0; offset < batch; offset += 64) {
      const std::uint32_t slice = std::min<std::uint32_t>(64, batch - offset);
      const float* slice_x = x + static_cast<std::size_t>(offset) * in_dim;
      float* slice_y = y + static_cast<std::size_t>(offset) * out_dim;
      if (matrix.type == GgmlType::kQ4_K) {
        LaunchExactGroups<GgmlType::kQ4_K>(matrix.data, slice_x, slice_y, slice,
                                           out_dim, in_dim, nullptr);
      } else if (slice >= 16) {
        LaunchExactSixteenLanesGroups<GgmlType::kQ6_K, 2>(
            matrix.data, slice_x, slice_y, slice, out_dim, in_dim, nullptr);
      } else {
        LaunchExactGroups<GgmlType::kQ6_K>(matrix.data, slice_x, slice_y, slice,
                                           out_dim, in_dim, nullptr);
      }
    }
    return;
  }
  if (matrix.type == GgmlType::kF32 && in_dim == 2560 && out_dim == 512) {
    const auto* w = static_cast<const float*>(matrix.data);
    if (batch < 512)
      return LaunchLingRouterOriginal(w, x, y, batch);
    const dim3 grid(out_dim / kRouterRows,
                    (batch + kRouterTokens - 1) / kRouterTokens);
    LingRouterTiledKernel<<<grid, 256>>>(w, x, y, batch);
    return;
  }
  for (unsigned i = 0; i < batch; ++i) {
    ::gufo::hip::LaunchGEMV(matrix.data, matrix.type, x + i * in_dim,
                            y + i * out_dim, out_dim, in_dim);
  }
}

void LaunchLingHeads(const LingTensor& matrix, const float* x, float* y,
                     std::uint32_t batch, std::uint32_t heads,
                     std::uint32_t in_dim, std::uint32_t out_dim,
                     std::uint32_t input_stride) {
  const dim3 grid(out_dim, heads, batch);
  const dim3 batch_grid(out_dim, heads);
  const auto* data = static_cast<const float*>(matrix.data);
  if (matrix.type == GgmlType::kF32 && in_dim == 128) {
    if (batch == 1) {
      LingHeadDotKernel<128><<<grid, 32>>>(data, x, y, out_dim, input_stride);
    } else if (out_dim % 8 == 0) {
      const dim3 grouped(out_dim / 8, heads);
      LingHeadBatchKernel<128, 8>
          <<<grouped, 32>>>(data, x, y, out_dim, heads, input_stride, batch);
    } else if (out_dim % 4 == 0) {
      const dim3 grouped(out_dim / 4, heads);
      LingHeadBatchKernel<128, 4>
          <<<grouped, 32>>>(data, x, y, out_dim, heads, input_stride, batch);
    } else {
      LingHeadBatchKernel<128, 1>
          <<<batch_grid, 32>>>(data, x, y, out_dim, heads, input_stride, batch);
    }
  } else if (matrix.type == GgmlType::kF32 && in_dim == 512) {
    if (batch == 1) {
      LingHeadDotKernel<512><<<grid, 128>>>(data, x, y, out_dim, input_stride);
    } else {
      // Four waves x four output rows need 64 KiB of LDS at 1024 tokens.
      for (unsigned offset = 0; offset < batch; offset += 1024) {
        const unsigned n = std::min(1024u, batch - offset);
        const std::size_t bh = static_cast<std::size_t>(offset) * heads;
        const float* in = x + bh * input_stride;
        float* out = y + bh * out_dim;
        if (out_dim % 4 == 0) {
          const dim3 grouped(out_dim / 4, heads);
          LingHeadBatchKernel<512, 4><<<grouped, 128, 16 * n * sizeof(float)>>>(
              data, in, out, out_dim, heads, input_stride, n);
        } else {
          LingHeadBatchKernel<512, 1>
              <<<batch_grid, 128, 4 * n * sizeof(float)>>>(
                  data, in, out, out_dim, heads, input_stride, n);
        }
      }
    }
  } else {
    for (unsigned i = 0; i < batch * heads; ++i) {
      ::gufo::hip::LaunchGEMV(matrix.Row(i % heads, 0), matrix.type,
                              x + i * input_stride, y + i * out_dim, out_dim,
                              in_dim);
    }
  }
}

void LaunchLingNorm(const float* x, const float* weight, float* y,
                    std::uint32_t batch, std::uint32_t dim, float eps,
                    std::uint32_t stride) {
  LingNormKernel<<<batch, 256>>>(x, weight, y, dim, eps, stride);
}

void LaunchLingArgmax(const float* logits, std::uint32_t rows,
                      std::uint32_t vocab, std::uint32_t* out_ids,
                      hipStream_t stream) {
  if (rows == 0 || vocab == 0) {
    return;
  }
  LingArgmaxKernel<<<rows, 256, 0, stream>>>(logits, vocab, out_ids);
}

void LaunchLingConcat2(const float* a, const float* b, float* out,
                       std::uint32_t rows, std::uint32_t dim) {
  if (rows == 0 || dim == 0) {
    return;
  }
  const std::uint32_t n = rows * 2 * dim;
  LingConcat2Kernel<<<(n + 255) / 256, 256>>>(a, b, out, rows, dim);
}
namespace {

struct LingGemvDesc {
  const void* data;
  float* out;
  std::uint32_t rows;
  std::uint32_t type;
};
struct LingGemvBatch {
  LingGemvDesc desc[8];
  std::uint32_t count;
};

__global__ void LingFusedGemvKernel(LingGemvBatch batch, const float* x,
                                    std::uint32_t in_dim,
                                    std::uint32_t total_rows) {
  const std::uint32_t row = blockIdx.x * 4 + (threadIdx.x >> 5u);
  if (row >= total_rows)
    return;
  std::uint32_t m = row;
  std::uint32_t index = 0;
  while (index + 1 < batch.count && m >= batch.desc[index].rows) {
    m -= batch.desc[index].rows;
    ++index;
  }
  const auto& d = batch.desc[index];
  const unsigned lane = threadIdx.x & 31u;
  const float dot = ::gufo::hip::QuantWarpBlockDot(
      static_cast<GgmlType>(d.type), d.data, m, x, in_dim, lane, 0, 1);
  if (lane == 0)
    d.out[m] = dot;
}

__global__ void LingFusedSwiGluGemvKernel(const void* gate_w,
                                          std::uint32_t gate_type,
                                          const void* up_w,
                                          std::uint32_t up_type, const float* x,
                                          float* out, std::uint32_t rows,
                                          std::uint32_t in_dim, float limit) {
  const std::uint32_t row = blockIdx.x * 4 + (threadIdx.x >> 5u);
  if (row >= rows)
    return;
  const unsigned lane = threadIdx.x & 31u;
  const float g = ::gufo::hip::QuantWarpBlockDot(
      static_cast<GgmlType>(gate_type), gate_w, row, x, in_dim, lane, 0, 1);
  const float u = ::gufo::hip::QuantWarpBlockDot(
      static_cast<GgmlType>(up_type), up_w, row, x, in_dim, lane, 0, 1);
  if (lane == 0) {
    float gv = g * (1.0F / (1.0F + expf(-g)));
    float uv = u;
    if (limit > 1e-6F) {
      gv = fminf(gv, limit);
      uv = fminf(fmaxf(uv, -limit), limit);
    }
    out[row] = gv * uv;
  }
}

bool FusedGemvType(GgmlType type) {
  return type == GgmlType::kQ4_K || type == GgmlType::kQ6_K;
}

}  // namespace

bool LaunchLingFusedGemv(const LingFusedGemvMatrix* matrices,
                         std::uint32_t count, const float* x,
                         std::uint32_t in_dim) {
  if (count == 0 || count > 8 || x == nullptr)
    return false;
  LingGemvBatch batch{};
  std::uint32_t total = 0;
  std::uint32_t used = 0;
  for (std::uint32_t i = 0; i < count; ++i) {
    if (!FusedGemvType(matrices[i].type))
      return false;
    if (matrices[i].rows == 0)
      continue;
    batch.desc[used++] = {matrices[i].data, matrices[i].out, matrices[i].rows,
                          static_cast<std::uint32_t>(matrices[i].type)};
    total += matrices[i].rows;
  }
  if (total == 0)
    return true;
  batch.count = used;
  const std::uint32_t grid = (total + 3) / 4;
  LingFusedGemvKernel<<<grid, 128>>>(batch, x, in_dim, total);
  return true;
}

bool LaunchLingExactSweep(int variant, GgmlType type, const void* w,
                          const float* x, float* y, std::uint32_t m,
                          std::uint32_t k) {
  const auto launch =
      [&]<std::size_t Batch, std::size_t Rows, std::size_t Tiles,
          std::uint32_t MinWaves, std::size_t Groups, std::size_t TokensPerStep,
          std::uint32_t HardwareWave, std::uint32_t LL>() {
        constexpr std::size_t kPhases = 32 / LL;
        constexpr std::size_t kRowsPerBlock = 16 * kPhases * Rows;
        const dim3 grid(static_cast<unsigned>(
            ((static_cast<std::size_t>(m) + kRowsPerBlock - 1) /
             kRowsPerBlock) *
            Groups));
        const auto wtype = type;
        if (wtype == GgmlType::kQ4_K) {
          ::gufo::hip::SmallBatchKQuantExactFp32GEMMKernel<
              16, Batch, Rows, GgmlType::kQ4_K, Tiles, MinWaves, Groups, true,
              TokensPerStep, HardwareWave, LL><<<grid, 512>>>(w, x, y, m, k);
        } else {
          ::gufo::hip::SmallBatchKQuantExactFp32GEMMKernel<
              16, Batch, Rows, GgmlType::kQ6_K, Tiles, MinWaves, Groups, true,
              TokensPerStep, HardwareWave, LL><<<grid, 512>>>(w, x, y, m, k);
        }
      };
  if (type == GgmlType::kQ4_K) {
    switch (variant) {
      case 0:
        launch.template operator()<8, 3, 1, 12, 8, 8, 32, 32>();
        return true;
      case 1:
        launch.template operator()<8, 3, 1, 6, 8, 8, 32, 32>();
        return true;
      case 2:
        launch.template operator()<8, 4, 1, 12, 8, 8, 32, 32>();
        return true;
      case 3:
        launch.template operator()<8, 4, 1, 6, 8, 8, 32, 32>();
        return true;
      case 4:
        launch.template operator()<8, 6, 1, 4, 8, 8, 32, 32>();
        return true;
      case 5:
        launch.template operator()<8, 3, 2, 12, 8, 8, 32, 32>();
        return true;
      case 6:
        launch.template operator()<8, 4, 2, 8, 8, 8, 32, 32>();
        return true;
      case 7:
        launch.template operator()<16, 1, 1, 12, 4, 8, 32, 32>();
        return true;
      case 8:
        launch.template operator()<16, 2, 1, 12, 4, 8, 32, 32>();
        return true;
      case 9:
        launch.template operator()<16, 1, 1, 12, 4, 8, 32, 16>();
        return true;
      case 10:
        launch.template operator()<16, 2, 1, 12, 4, 8, 32, 16>();
        return true;
      case 11:
        launch.template operator()<16, 1, 1, 6, 4, 8, 32, 16>();
        return true;
      case 12:
        launch.template operator()<32, 1, 1, 8, 2, 8, 32, 16>();
        return true;
      default:
        return false;
    }
  }
  switch (variant) {
    case 0:
      launch.template operator()<16, 2, 1, 12, 4, 16, 32, 16>();
      return true;
    case 1:
      launch.template operator()<16, 2, 1, 6, 4, 16, 32, 16>();
      return true;
    case 2:
      launch.template operator()<16, 1, 1, 12, 4, 16, 32, 16>();
      return true;
    case 3:
      launch.template operator()<16, 2, 1, 12, 4, 16, 32, 32>();
      return true;
    case 4:
      launch.template operator()<8, 2, 1, 12, 8, 8, 32, 32>();
      return true;
    case 5:
      launch.template operator()<8, 3, 1, 12, 8, 8, 32, 32>();
      return true;
    case 6:
      launch.template operator()<8, 4, 1, 8, 8, 8, 32, 32>();
      return true;
    case 7:
      launch.template operator()<8, 2, 2, 12, 8, 8, 32, 32>();
      return true;
    case 8:
      launch.template operator()<32, 1, 1, 8, 2, 8, 32, 16>();
      return true;
    default:
      return false;
  }
}

bool LaunchLingFusedSwiGluGemv(const LingTensor& gate, const LingTensor& up,
                               const float* x, float* out, std::uint32_t in_dim,
                               std::uint32_t out_dim, float limit) {
  if (!FusedGemvType(gate.type) || !FusedGemvType(up.type) || x == nullptr)
    return false;
  if (in_dim == 0 || out_dim == 0)
    return false;
  const std::uint32_t grid = (out_dim + 3) / 4;
  LingFusedSwiGluGemvKernel<<<grid, 128>>>(
      gate.data, static_cast<std::uint32_t>(gate.type), up.data,
      static_cast<std::uint32_t>(up.type), x, out, out_dim, in_dim, limit);
  return true;
}

}  // namespace gufo::models::ling32_air::hip
#endif
