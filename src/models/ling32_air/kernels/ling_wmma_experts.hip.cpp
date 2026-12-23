// Grouped expert WMMA kernels. The Gate/Up prototype is benchmark-only;
// production keeps exact Gate/Up even with FP16 Expert Down enabled.
#if defined(ENGINE_ENABLE_HIP)
#include "src/models/ling32_air/kernels/ling_wmma_experts.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/families/qwen/hip_common/quant_ops.hpp"
#include "src/families/qwen/kernels/ops/prefill_fp16.hpp"
#include "src/families/qwen/kernels/prefill_quant_gemm.hpp"
#include "src/models/ling32_air/kernels/ling_batch.hpp"

namespace gufo::models::ling32_air::hip {
namespace {

constexpr unsigned kWideSlots = kExpertTileWide;

struct ColdPlan {
  unsigned* plan;
  unsigned capacity;
  unsigned min_hot;
};

template<unsigned Slots, bool Split>
__device__ __forceinline__ void PlanExpertsWide(const unsigned* indices,
                                                unsigned count,
                                                unsigned experts,
                                                unsigned max_groups,
                                                unsigned* plan, ColdPlan cold) {
  __shared__ unsigned count_e[kMaxWideExperts];
  __shared__ unsigned offsets[kMaxWideExperts + 1];
  __shared__ unsigned cursor[kMaxWideExperts + 1];
  __shared__ unsigned sorted[kLdsRoutes];
  __shared__ unsigned total_groups;
  const unsigned tid = threadIdx.x;
  if (experts == 0 || experts > kMaxWideExperts) {
    for (unsigned g = tid; g < max_groups; g += blockDim.x) {
      auto* slots = plan + static_cast<std::size_t>(g) * Slots;
      for (unsigned s = 0; s < Slots; ++s)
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
    if constexpr (Split)
      total_groups = 0;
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
  if constexpr (Split) {
    // Each cold expert fits one exact tile. Keep the original sorted offsets
    // but zero its count before compacting the remaining experts below.
    if (tid < experts && count_e[tid] && count_e[tid] < cold.min_hot) {
      const unsigned g = atomicAdd(&total_groups, 1u);
      for (unsigned s = 0; s < kExpertTile; ++s)
        cold.plan[g * kExpertTile + s] =
            s < count_e[tid] ? sorted[offsets[tid] + s] : count;
      count_e[tid] = 0;
    }
    __syncthreads();
    for (unsigned g = total_groups + tid; g < cold.capacity; g += blockDim.x)
      cold.plan[g * kExpertTile] = count;  // Exact checks slot zero first.
    __syncthreads();
  }
  if (tid == 0) {
    unsigned acc = 0;
    for (unsigned e = 0; e < experts; ++e) {
      cursor[e] = acc;
      acc += (count_e[e] + Slots - 1) / Slots;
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
    const unsigned base = offsets[e] + local_group * Slots;
    auto* slots = plan + static_cast<std::size_t>(g) * Slots;
    for (unsigned s = 0; s < Slots; ++s) {
      const unsigned index = local_group * Slots + s;
      slots[s] = index < count_e[e] ? sorted[base + s] : count;
    }
  }
  for (unsigned g = groups + tid; g < max_groups; g += blockDim.x) {
    auto* slots = plan + static_cast<std::size_t>(g) * Slots;
    for (unsigned s = 0; s < Slots; ++s)
      slots[s] = count;
  }
}

template<unsigned Slots>
__global__ __launch_bounds__(1024) void PlanExpertsWideKernel(
    const unsigned* indices, unsigned count, unsigned experts,
    unsigned max_groups, unsigned* plan) {
  PlanExpertsWide<Slots, false>(indices, count, experts, max_groups, plan, {});
}

__global__ __launch_bounds__(1024) void PlanGateUpKernel(
    const unsigned* indices, unsigned count, unsigned experts,
    unsigned max_groups, unsigned* plan, ColdPlan cold) {
  PlanExpertsWide<kWideSlots, true>(indices, count, experts, max_groups, plan,
                                    cold);
}

// One block per wide expert group. Eight warps (256 threads) quantize the
// sixteen route slots of the group; inactive slots become exact zero blocks.
__global__ __launch_bounds__(256) void PrepareExpertDownWmmaKernel(
    const float* __restrict__ x, const unsigned* __restrict__ plan,
    unsigned count, unsigned num_blocks, void* __restrict__ q8,
    float* __restrict__ sums) {
  const unsigned group = blockIdx.x;
  const unsigned* slots = plan + static_cast<std::size_t>(group) * kWideSlots;
  if (slots[0] == count)
    return;
  const unsigned warp = threadIdx.x >> 5u;
  const unsigned lane = threadIdx.x & 31u;
  const unsigned total_blocks = kWideSlots * num_blocks;
  const std::size_t group_tile_stride =
      static_cast<std::size_t>(num_blocks) * ::gufo::hip::kQ8ActTileBytes;
  auto* tiles = static_cast<std::int8_t*>(q8) + group * group_tile_stride;
  float* group_sums = sums + static_cast<std::size_t>(group) * num_blocks * 16;
  for (unsigned flat = warp; flat < total_blocks; flat += 8) {
    const unsigned t = flat / num_blocks;
    const unsigned kb = flat % num_blocks;
    const unsigned route = slots[t];
    const bool live = route != count;
    const unsigned safe_route = live ? route : 0;
    const float val =
        live ? x[(static_cast<std::size_t>(safe_route) * num_blocks * 32) +
                 kb * 32 + lane]
             : 0.0F;
    float max_abs = fabsf(val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      max_abs = fmaxf(max_abs, __shfl_xor(max_abs, off));
    const float d = max_abs / 127.0F;
    const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
    const std::int8_t q = static_cast<std::int8_t>(roundf(val * id));
    std::int8_t* tile =
        tiles + static_cast<std::size_t>(kb) * ::gufo::hip::kQ8ActTileBytes;
    const std::size_t half = lane >> 4u;
    const std::size_t pos = lane & 15u;
    tile[(half * 256) + (static_cast<std::size_t>(t) * 16) + pos] = q;
    if (lane == 0) {
      *reinterpret_cast<float*>(tile + ::gufo::hip::kQ8ActScaleOffset +
                                (static_cast<std::size_t>(t) * sizeof(float))) =
          d;
    }
    int qsum = static_cast<int>(q);
    for (int off = 16; off > 0; off >>= 1)
      qsum += __shfl_xor(qsum, off);
    if (lane == 0) {
      group_sums[static_cast<std::size_t>(kb) * 16 + t] =
          d * static_cast<float>(qsum);
    }
  }
}

template<::gufo::core::GgmlType WType>
__launch_bounds__(256) __global__
    void TiledExpertsDownWmmaKernel(const void* __restrict__ w,
                                    const void* __restrict__ q8,
                                    const float* __restrict__ sums,
                                    const unsigned* __restrict__ indices,
                                    const unsigned* __restrict__ plan,
                                    float* __restrict__ y, unsigned count,
                                    unsigned m, unsigned k) {
  using ::gufo::hip::int32x4_t;
  using ::gufo::hip::int32x8_t;
  constexpr bool PerHalfScale = WType == ::gufo::core::GgmlType::kQ6_K;
  constexpr bool HasOffset = WType == ::gufo::core::GgmlType::kQ4_K;
  constexpr int BM = 128;
  constexpr int BK = 2;
  constexpr int kRowTiles = BM / 16;  // 8 waves, one 16-row tile per wave
  constexpr int kAccumulatorElements = 8;

  __shared__ int32x4_t s_a[BK][kRowTiles][32];
  __shared__ float s_dw[BK][PerHalfScale ? 2 : 1][kRowTiles][16];
  __shared__ float s_off[BK][HasOffset ? kRowTiles : 1][16];
  __shared__ int32x4_t s_b[BK][32];
  __shared__ float s_dx[BK][16];
  __shared__ float s_sx[HasOffset ? BK : 1][16];
  __shared__ unsigned s_slots[kWideSlots];

  const unsigned tid = threadIdx.x;
  const unsigned wave_id = tid >> 5u;
  const unsigned lane_id = tid & 31u;
  const unsigned sub_lane = lane_id & 15u;
  const unsigned half_id = lane_id >> 4u;
  const unsigned group = blockIdx.y;
  if (tid < kWideSlots)
    s_slots[tid] = plan[static_cast<std::size_t>(group) * kWideSlots + tid];
  __syncthreads();
  if (s_slots[0] == count)
    return;

  const unsigned expert = indices[s_slots[0]];
  const std::size_t num_blocks = k / 32;
  const std::size_t row_bytes = ::gufo::hip::QuantRowBytes(WType, k);
  const char* w_expert = static_cast<const char*>(w) +
                         static_cast<std::size_t>(expert) * m * row_bytes;
  const std::size_t r_block = static_cast<std::size_t>(blockIdx.x) * BM;
  const int num_kb = static_cast<int>(num_blocks);
  const int m_i = static_cast<int>(m);
  const std::size_t group_tile_stride =
      num_blocks * ::gufo::hip::kQ8ActTileBytes;
  const auto* group_tiles =
      static_cast<const std::int8_t*>(q8) + group * group_tile_stride;
  const float* group_sums =
      sums + static_cast<std::size_t>(group) * num_blocks * 16;

  float acc[kAccumulatorElements];
#pragma unroll
  for (int l = 0; l < kAccumulatorElements; ++l)
    acc[l] = 0.0F;

  int32x4_t r_q0{};
  int32x4_t r_q1{};
  float r_dw0 = 0.0F;
  float r_dw1 = 0.0F;
  float r_off = 0.0F;
  int32x4_t r_b[BK];
  float r_dx[BK];
  float r_sx[BK];

  const auto fetch_stage = [&](int kb0) {
    const int rr = static_cast<int>(tid) / BK;
    const int kk = static_cast<int>(tid) % BK;
    const int row = static_cast<int>(r_block) + rr;
    const int row_clamped = row < m_i ? row : (m_i - 1);
    const bool row_live = row < m_i;
    const int kb = kb0 + kk;
    const int kb_clamped = kb < num_kb ? kb : (num_kb - 1);
    ::gufo::hip::QuantSub16 lo;
    ::gufo::hip::QuantSub16 hi;
    ::gufo::hip::DecodeQuantSub16<false>(
        WType, w_expert + static_cast<std::size_t>(row_clamped) * row_bytes,
        static_cast<std::size_t>(kb_clamped) * 2, lo);
    ::gufo::hip::DecodeQuantSub16<false>(
        WType, w_expert + static_cast<std::size_t>(row_clamped) * row_bytes,
        static_cast<std::size_t>(kb_clamped) * 2 + 1, hi);
    const float live = (row_live && kb < num_kb) ? 1.0F : 0.0F;
    __builtin_memcpy(&r_q0, lo.q, 16);
    __builtin_memcpy(&r_q1, hi.q, 16);
    r_dw0 = lo.scale * live;
    r_dw1 = hi.scale * live;
    if constexpr (HasOffset)
      r_off = lo.offset * live;
    if (wave_id == 0) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        const int kb_i = kb0 + i;
        const int kb_i_clamped = kb_i < num_kb ? kb_i : (num_kb - 1);
        if (kb_i < num_kb) {
          const auto* tile =
              group_tiles + static_cast<std::size_t>(kb_i_clamped) *
                                ::gufo::hip::kQ8ActTileBytes;
          r_b[i] = reinterpret_cast<const int32x4_t*>(tile)[lane_id];
          r_dx[i] = reinterpret_cast<const float*>(
              tile + ::gufo::hip::kQ8ActScaleOffset)[sub_lane];
          if constexpr (HasOffset) {
            r_sx[i] = group_sums[static_cast<std::size_t>(kb_i_clamped) * 16 +
                                 sub_lane];
          }
        } else {
          r_b[i] = int32x4_t{0, 0, 0, 0};
          r_dx[i] = 0.0F;
          if constexpr (HasOffset)
            r_sx[i] = 0.0F;
        }
      }
    }
  };

  const auto commit_stage = [&]() {
    const int rr = static_cast<int>(tid) / BK;
    const int kk = static_cast<int>(tid) % BK;
    const int rs = rr / 16;
    const int rl = rr % 16;
    const int slot = (rl % 2 == 0) ? (rl / 2) : (8 + (rl / 2));
    s_a[kk][rs][rl] = r_q0;
    s_a[kk][rs][16 + rl] = r_q1;
    s_dw[kk][0][rs][slot] = r_dw0;
    if constexpr (PerHalfScale)
      s_dw[kk][1][rs][slot] = r_dw1;
    if constexpr (HasOffset)
      s_off[kk][rs][slot] = r_off;
    if (wave_id == 0) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        s_b[i][lane_id] = r_b[i];
        if (lane_id < 16) {
          s_dx[i][lane_id] = r_dx[i];
          if constexpr (HasOffset)
            s_sx[i][lane_id] = r_sx[i];
        }
      }
    }
  };

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb)
      fetch_stage(kb0 + BK);
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      const int rs = static_cast<int>(wave_id);
      const int32x4_t a0 = s_a[kb][rs][sub_lane];
      const int32x4_t a1 = s_a[kb][rs][16 + sub_lane];
      float dw0[kAccumulatorElements];
      const float4 lo = *reinterpret_cast<const float4*>(
          &s_dw[kb][0][rs][half_id * kAccumulatorElements]);
      const float4 up = *reinterpret_cast<const float4*>(
          &s_dw[kb][0][rs][(half_id * kAccumulatorElements) + 4]);
      dw0[0] = lo.x;
      dw0[1] = lo.y;
      dw0[2] = lo.z;
      dw0[3] = lo.w;
      dw0[4] = up.x;
      dw0[5] = up.y;
      dw0[6] = up.z;
      dw0[7] = up.w;
      float dw1[PerHalfScale ? kAccumulatorElements : 1];
      float off[HasOffset ? kAccumulatorElements : 1];
      if constexpr (PerHalfScale) {
        const float4 hlo = *reinterpret_cast<const float4*>(
            &s_dw[kb][1][rs][half_id * kAccumulatorElements]);
        const float4 hup = *reinterpret_cast<const float4*>(
            &s_dw[kb][1][rs][(half_id * kAccumulatorElements) + 4]);
        dw1[0] = hlo.x;
        dw1[1] = hlo.y;
        dw1[2] = hlo.z;
        dw1[3] = hlo.w;
        dw1[4] = hup.x;
        dw1[5] = hup.y;
        dw1[6] = hup.z;
        dw1[7] = hup.w;
      }
      if constexpr (HasOffset) {
        const float4 olo = *reinterpret_cast<const float4*>(
            &s_off[kb][rs][half_id * kAccumulatorElements]);
        const float4 oup = *reinterpret_cast<const float4*>(
            &s_off[kb][rs][(half_id * kAccumulatorElements) + 4]);
        off[0] = olo.x;
        off[1] = olo.y;
        off[2] = olo.z;
        off[3] = olo.w;
        off[4] = oup.x;
        off[5] = oup.y;
        off[6] = oup.z;
        off[7] = oup.w;
      }
      const int32x4_t b0 = s_b[kb][sub_lane];
      const int32x4_t b1 = s_b[kb][16 + sub_lane];
      const float dx = s_dx[kb][sub_lane];
      float sx = 0.0F;
      if constexpr (HasOffset)
        sx = s_sx[kb][sub_lane];
      if constexpr (PerHalfScale) {
        int32x8_t c0{};
        int32x8_t c1{};
        c0 = ::gufo::hip::WmmaQuant<32>(a0, b0, c0);
        c1 = ::gufo::hip::WmmaQuant<32>(a1, b1, c1);
#pragma unroll
        for (int l = 0; l < kAccumulatorElements; ++l) {
          acc[l] += (dw0[l] * dx) * static_cast<float>(c0[l]) +
                    (dw1[l] * dx) * static_cast<float>(c1[l]);
        }
      } else {
        int32x8_t c{};
        c = ::gufo::hip::WmmaQuant<32>(a0, b0, c);
        c = ::gufo::hip::WmmaQuant<32>(a1, b1, c);
#pragma unroll
        for (int l = 0; l < kAccumulatorElements; ++l) {
          acc[l] += (dw0[l] * dx) * static_cast<float>(c[l]);
          if constexpr (HasOffset)
            acc[l] -= off[l] * sx;
        }
      }
    }
    __syncthreads();
  }

  // Transpose the 16x16 accumulator tile through the dead weight-stage LDS
  // bytes (8 KiB == 8 waves * 256 floats) before writing live route rows.
  float* tile_scratch = reinterpret_cast<float*>(&s_a[0][0][0]) + wave_id * 256;
#pragma unroll
  for (int l = 0; l < kAccumulatorElements; ++l) {
    tile_scratch[(sub_lane * 16) + (2 * l) + half_id] = acc[l];
  }
  __builtin_amdgcn_wave_barrier();
  const int r0 = static_cast<int>(r_block) + static_cast<int>(wave_id) * 16;
#pragma unroll
  for (int st = 0; st < kAccumulatorElements; ++st) {
    const int flat = st * 32 + static_cast<int>(lane_id);
    const int slot = flat >> 4;
    const int r = r0 + (flat & 15);
    const unsigned route = s_slots[slot];
    if (route != count && r < m_i) {
      y[static_cast<std::size_t>(route) * m + r] = tile_scratch[flat];
    }
  }
  __builtin_amdgcn_wave_barrier();
}

using v16half =
    __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8float = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8float WmmaHalfF16(v16half a, v16half b,
                                               v8float c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

__device__ __forceinline__ v16half LoadSwizzledHalf(const short* p) {
  union {
    v16half f;
    uint4 q[2];
  } bits;
  const unsigned row = threadIdx.x & 15, shift = (row ^ (row >> 2)) & 1;
  bits.q[0] = reinterpret_cast<const uint4*>(p)[shift];
  bits.q[1] = reinterpret_cast<const uint4*>(p)[shift ^ 1];
  return bits.f;
}

__device__ __forceinline__ void StoreSwizzledHalf(short* p, uint4 lo, uint4 hi,
                                                  unsigned row) {
  const unsigned shift = (row ^ (row >> 2)) & 1;
  reinterpret_cast<uint4*>(p)[shift] = lo;
  reinterpret_cast<uint4*>(p)[shift ^ 1] = hi;
}

__global__ __launch_bounds__(256) void PrepareExpertDownFp16Kernel(
    const float* __restrict__ x, const unsigned* __restrict__ plan,
    unsigned count, unsigned k, __half* __restrict__ out) {
  const unsigned group = blockIdx.x;
  const unsigned* slots = plan + static_cast<std::size_t>(group) * kWideSlots;
  if (slots[0] == count)
    return;
  const unsigned total = kWideSlots * k;
  __half* dst = out + static_cast<std::size_t>(group) * total;
  for (unsigned idx = threadIdx.x; idx < total; idx += blockDim.x) {
    const unsigned slot = idx / k;
    const unsigned j = idx % k;
    const unsigned route = slots[slot];
    const float v =
        route != count ? x[static_cast<std::size_t>(route) * k + j] : 0.0F;
    dst[idx] = __float2half_rn(v);
  }
}

template<::gufo::core::GgmlType WType>
__launch_bounds__(256) __global__
    void TiledExpertsDownFp16Kernel(const void* __restrict__ w,
                                    const __half* __restrict__ xhalf,
                                    float* __restrict__ y,
                                    const unsigned* __restrict__ indices,
                                    const unsigned* __restrict__ plan,
                                    unsigned count, unsigned m, unsigned k) {
  constexpr unsigned BM = 128;
  constexpr unsigned BK = 4;
  constexpr unsigned kRowTiles = BM / 16;
  const unsigned tid = threadIdx.x;
  const unsigned warp = tid >> 5;
  const unsigned lane = tid & 31;
  const unsigned sl = lane & 15;
  const unsigned hi = lane >> 4;
  const unsigned group = blockIdx.y;
  __shared__ unsigned s_slots[kWideSlots];
  if (tid < kWideSlots)
    s_slots[tid] = plan[static_cast<std::size_t>(group) * kWideSlots + tid];
  __shared__ short s_a[BK][kRowTiles][16][16];
  __shared__ short s_b[BK][16][16];
  __syncthreads();
  if (s_slots[0] == count)
    return;

  const unsigned expert = indices[s_slots[0]];
  const std::size_t row_bytes = ::gufo::hip::QuantRowBytes(WType, k);
  const char* w_expert = static_cast<const char*>(w) +
                         static_cast<std::size_t>(expert) * m * row_bytes;
  const std::size_t r_block = static_cast<std::size_t>(blockIdx.x) * BM;
  const int ksteps = static_cast<int>(k / 16);
  const __half* group_x =
      xhalf + static_cast<std::size_t>(group) * kWideSlots * k;

  v8float acc = {};
  for (int ks0 = 0; ks0 < ksteps; ks0 += static_cast<int>(BK)) {
    // Decode weights for BM rows x BK sub16 slices.
    for (unsigned idx = tid; idx < BM * BK; idx += blockDim.x) {
      const unsigned row = idx / BK;
      const unsigned ks = idx % BK;
      const unsigned r = static_cast<unsigned>(r_block) + row;
      const unsigned placed = row ^ (ks & 3U);
      short* dst = &s_a[ks][placed / 16][placed % 16][0];
      const int kk = ks0 + static_cast<int>(ks);
      if (r < m && kk < ksteps) {
        ::gufo::hip::QuantSub16 q;
        ::gufo::hip::DecodeQuantSub16<false>(
            WType, w_expert + static_cast<std::size_t>(r) * row_bytes,
            static_cast<std::size_t>(kk), q);
        union {
          v16half f;
          uint4 u[2];
        } packed;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          packed.f[j] = static_cast<_Float16>(__fsub_rn(
              __fmul_rn(q.scale, static_cast<float>(q.q[j])), q.offset));
        }
        StoreSwizzledHalf(dst, packed.u[0], packed.u[1], row);
      } else {
        StoreSwizzledHalf(dst, make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0),
                          row);
      }
    }
    // Stage 16 activation rows x BK sub16 slices (FP16 already prepared).
    if (tid < kWideSlots * BK) {
      const unsigned slot = tid / BK;
      const unsigned ks = tid % BK;
      const unsigned placed = slot ^ (ks & 3U);
      short* dst = &s_b[ks][placed][0];
      const int kk = ks0 + static_cast<int>(ks);
      const unsigned route = s_slots[slot];
      if (route != count && kk < ksteps) {
        const __half* src = group_x + static_cast<std::size_t>(slot) * k +
                            static_cast<std::size_t>(kk) * 16;
        const uint4 lo = *reinterpret_cast<const uint4*>(src);
        const uint4 hi_bits = *reinterpret_cast<const uint4*>(src + 8);
        StoreSwizzledHalf(dst, lo, hi_bits, slot);
      } else {
        StoreSwizzledHalf(dst, make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0),
                          slot);
      }
    }
    __syncthreads();
#pragma unroll
    for (unsigned ks = 0; ks < BK; ++ks) {
      const unsigned ks_index = ks & 3U;
      const v16half a = LoadSwizzledHalf(&s_a[ks][warp][sl ^ ks_index][0]);
      const v16half b = LoadSwizzledHalf(&s_b[ks][sl ^ ks_index][0]);
      acc = WmmaHalfF16(b, a, acc);
    }
    __syncthreads();
  }
  const unsigned r0 = static_cast<unsigned>(r_block) + warp * 16;
#pragma unroll
  for (unsigned l = 0; l < 8; ++l) {
    const unsigned slot = 2 * l + hi;
    const unsigned route = s_slots[slot];
    const unsigned r = r0 + sl;
    if (route != count && r < m) {
      y[static_cast<std::size_t>(route) * m + r] = acc[l];
    }
  }
}

// One 64-channel x 16-route tile. Four waves compute Gate and four Up;
// both reuse the same LDS activation tile. K is a whole number of GGML
// superblocks. Each thread decodes the two nibbles from the same Q4_K load
// (or two Q6_K subblocks with independent scales).
template<::gufo::core::GgmlType Type>
__global__ __launch_bounds__(256) void GroupedGateUpFp16Kernel(
    const char* gate, const char* up, const __half* x, float* y,
    const unsigned* indices, const unsigned* plan, unsigned count,
    unsigned routes, unsigned m, unsigned k, float limit) {
  constexpr unsigned BM = 64, BK = 4;
  const unsigned tid = threadIdx.x;
  const unsigned wave = tid / 32;
  const unsigned lane = tid % 32;
  const unsigned sl = lane % 16;
  const unsigned* slots = plan + blockIdx.y * kWideSlots;
  if (slots[0] == count)
    return;
  const unsigned expert = indices[slots[0]];
  const unsigned base = blockIdx.x * BM;
  const unsigned row = (tid / 2) % BM;
  const unsigned plane = tid / (BM * 2);
  const std::size_t stride = ::gufo::hip::QuantRowBytes(Type, k);
  const char* weights =
      (plane ? up : gate) +
      (static_cast<std::size_t>(expert) * m + base + row) * stride;
  __shared__ short a[BK][8][16][16];
  __shared__ short b[BK][16][16];
  __shared__ unsigned route[kWideSlots];
  if (tid < kWideSlots)
    route[tid] = slots[tid];
  __syncthreads();
  const unsigned src = route[(tid / BK) % kWideSlots];
  const __half* token = x + (src == count ? 0 : src / routes) * k;
  v8float acc{};
  for (unsigned ks0 = 0; ks0 < k / 16; ks0 += BK) {
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
      const unsigned ks = (tid & 1) + i * 2;
      ::gufo::hip::QuantSub16 q;
      ::gufo::hip::DecodeQuantSub16<false>(Type, weights, ks0 + ks, q);
      union {
        v16half f;
        uint4 u[2];
      } packed;
#pragma unroll
      for (int j = 0; j < 16; ++j)
        packed.f[j] = static_cast<_Float16>(__fsub_rn(
            __fmul_rn(q.scale, static_cast<float>(q.q[j])), q.offset));
      StoreSwizzledHalf(&a[ks][wave][(row % 16) ^ ks][0], packed.u[0],
                        packed.u[1], row);
    }
    if (tid < kWideSlots * BK) {
      const unsigned slot = tid / BK, ks = tid % BK;
      const auto* p = reinterpret_cast<const uint4*>(token + (ks0 + ks) * 16);
      // Padding reads token zero; the corresponding outputs are suppressed.
      StoreSwizzledHalf(&b[ks][slot ^ ks][0], p[0], p[1], slot);
    }
    __syncthreads();
#pragma unroll
    for (unsigned ks = 0; ks < BK; ++ks) {
      const auto w = LoadSwizzledHalf(&a[ks][wave][sl ^ ks][0]);
      const auto v = LoadSwizzledHalf(&b[ks][sl ^ ks][0]);
      acc = WmmaHalfF16(v, w, acc);
    }
    __syncthreads();
  }
  // Reuse the dead weight stage for the Up fragment exchange.
  float* exchange = reinterpret_cast<float*>(&a[0][0][0][0]);
  if (plane) {
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
      exchange[i * 128 + tid - 128] = acc[i];
  }
  __syncthreads();
  if (plane)
    return;
  const unsigned channel = base + wave * 16 + sl;
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    const unsigned r = route[2 * i + lane / 16];
    if (r != count) {
      float g = acc[i] * (1.0F / (1.0F + expf(-acc[i])));
      float u = exchange[i * 128 + tid];
      if (limit > 1e-6F) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
      }
      y[static_cast<std::size_t>(r) * m + channel] = g * u;
    }
  }
}

}  // namespace

void LaunchLingGroupedGateUpFp16(const LingTensor& gate, const LingTensor& up,
                                 const float* x, float* y,
                                 const unsigned* indices, unsigned count,
                                 unsigned routes, float limit, unsigned min_hot,
                                 unsigned* hot_plan, unsigned* cold_plan,
                                 void* half_scratch, unsigned* plan_scratch) {
  using ::gufo::core::GgmlType;
  if (!count)
    return;
  if (gate.type != up.type || gate.ne != up.ne ||
      (gate.type != GgmlType::kQ4_K && gate.type != GgmlType::kQ6_K) ||
      !gate.ne[0] || gate.ne[0] % 256 || !gate.ne[1] || gate.ne[1] % 64 ||
      !gate.ne[2] || gate.ne[2] > kMaxWideExperts || count > kMaxRoutes ||
      !routes || count % routes || !min_hot || min_hot > kExpertTile + 1)
    throw std::invalid_argument(
        "unsupported grouped FP16 gate/up shape or policy");
  const unsigned experts = gate.ne[2], m = gate.ne[1], k = gate.ne[0];
  const unsigned groups = LingExpertPlanGroupsWide(count, experts);
  if (min_hot == 1) {
    PlanLingExpertsWide(indices, count, hot_plan, experts, plan_scratch);
  } else {
    if (count > kLdsRoutes) {
      PlanLingExpertShards(indices, count, experts, plan_scratch, kWideSlots,
                           hot_plan, cold_plan, min_hot);
    } else {
      const ColdPlan cold{cold_plan, LingExpertPlanGroups(count, experts),
                          min_hot};
      PlanGateUpKernel<<<1, 1024>>>(indices, count, experts, groups, hot_plan,
                                    cold);
    }
    LaunchLingTiledExpertsGateUp(gate, up, x, y, indices, cold_plan, count,
                                 routes, limit, experts);
  }
  ::gufo::hip::LaunchFloatToFp16(x, half_scratch, (count / routes) * k,
                                 nullptr);
  const dim3 grid(m / 64, groups);
  const auto launch = [&]<GgmlType Type>() {
    GroupedGateUpFp16Kernel<Type><<<grid, 256>>>(
        static_cast<const char*>(gate.data), static_cast<const char*>(up.data),
        static_cast<const __half*>(half_scratch), y, indices, hot_plan, count,
        routes, m, k, limit);
  };
  if (gate.type == GgmlType::kQ4_K)
    launch.template operator()<GgmlType::kQ4_K>();
  else
    launch.template operator()<GgmlType::kQ6_K>();
}

void PlanLingExpertsWide(const unsigned* indices, unsigned count,
                         unsigned* plan, unsigned experts, unsigned* scratch) {
  if (count == 0 || experts == 0 || experts > kMaxWideExperts)
    return;
  if (count > kLdsRoutes)
    return PlanLingExpertShards(indices, count, experts, scratch, kWideSlots,
                                plan);
  const unsigned groups = LingExpertPlanGroupsWide(count, experts);
  PlanExpertsWideKernel<kWideSlots>
      <<<1, 1024>>>(indices, count, experts, groups, plan);
}

std::size_t LingExpertDownWmmaScratchBytes(unsigned groups, unsigned k) {
  const std::size_t num_blocks = k / 32;
  return static_cast<std::size_t>(groups) * num_blocks *
         (::gufo::hip::kQ8ActTileBytes + 16 * sizeof(float));
}

void LaunchLingTiledExpertsDownWmma(const LingTensor& matrix, const float* x,
                                    float* y, const unsigned* indices,
                                    const unsigned* wide_plan, unsigned count,
                                    unsigned groups, void* q8_scratch,
                                    float* sums_scratch, unsigned experts) {
  if (matrix.type != ::gufo::core::GgmlType::kQ4_K &&
      matrix.type != ::gufo::core::GgmlType::kQ6_K) {
    throw std::invalid_argument("expert-down WMMA requires Q4_K/Q6_K");
  }
  if (matrix.ne[0] % 256 != 0 || matrix.ne[0] == 0 || matrix.ne[1] == 0) {
    throw std::invalid_argument("expert-down WMMA requires K divisible by 256");
  }
  if (count == 0 || groups == 0)
    return;
  const unsigned num_blocks = static_cast<unsigned>(matrix.ne[0] / 32);
  const unsigned plan_groups =
      LingExpertPlanGroupsWide(count, experts == 0 ? kMaxWideExperts : experts);
  const unsigned launch_groups = std::min(groups, plan_groups);
  const auto* tiles = static_cast<const std::int8_t*>(q8_scratch);
  const std::size_t q8_bytes = static_cast<std::size_t>(groups) * num_blocks *
                               ::gufo::hip::kQ8ActTileBytes;
  (void)tiles;
  PrepareExpertDownWmmaKernel<<<launch_groups, 256>>>(
      x, wide_plan, count, num_blocks, q8_scratch, sums_scratch);
  const dim3 grid(static_cast<unsigned>((matrix.ne[1] + 127) / 128),
                  launch_groups);
  const auto launch = [&]<::gufo::core::GgmlType Type>() {
    TiledExpertsDownWmmaKernel<Type><<<grid, 256>>>(
        matrix.data, q8_scratch, sums_scratch, indices, wide_plan, y, count,
        static_cast<unsigned>(matrix.ne[1]),
        static_cast<unsigned>(matrix.ne[0]));
  };
  if (matrix.type == ::gufo::core::GgmlType::kQ4_K)
    launch.template operator()<::gufo::core::GgmlType::kQ4_K>();
  else
    launch.template operator()<::gufo::core::GgmlType::kQ6_K>();
  (void)q8_bytes;
}

std::size_t LingExpertDownFp16ScratchBytes(unsigned groups, unsigned k) {
  return static_cast<std::size_t>(groups) * kWideSlots * k * sizeof(__half);
}

void LaunchLingTiledExpertsDownFp16(const LingTensor& matrix, const float* x,
                                    float* y, const unsigned* indices,
                                    const unsigned* wide_plan, unsigned count,
                                    unsigned groups, void* half_scratch,
                                    unsigned experts) {
  if (matrix.type != ::gufo::core::GgmlType::kQ4_K &&
      matrix.type != ::gufo::core::GgmlType::kQ6_K) {
    throw std::invalid_argument("expert-down FP16 WMMA requires Q4_K/Q6_K");
  }
  if (matrix.ne[0] % 256 != 0 || matrix.ne[0] == 0 || matrix.ne[1] == 0) {
    throw std::invalid_argument("expert-down FP16 WMMA requires K%256==0");
  }
  if (count == 0 || groups == 0)
    return;
  const unsigned k = static_cast<unsigned>(matrix.ne[0]);
  const unsigned m = static_cast<unsigned>(matrix.ne[1]);
  const unsigned plan_groups =
      LingExpertPlanGroupsWide(count, experts == 0 ? kMaxWideExperts : experts);
  const unsigned launch_groups = std::min(groups, plan_groups);
  auto* half = static_cast<__half*>(half_scratch);
  PrepareExpertDownFp16Kernel<<<launch_groups, 256>>>(x, wide_plan, count, k,
                                                      half);
  const dim3 grid(static_cast<unsigned>((m + 127) / 128), launch_groups);
  const auto launch = [&]<::gufo::core::GgmlType Type>() {
    TiledExpertsDownFp16Kernel<Type>
        <<<grid, 256>>>(matrix.data, half, y, indices, wide_plan, count, m, k);
  };
  if (matrix.type == ::gufo::core::GgmlType::kQ4_K)
    launch.template operator()<::gufo::core::GgmlType::kQ4_K>();
  else
    launch.template operator()<::gufo::core::GgmlType::kQ6_K>();
}

}  // namespace gufo::models::ling32_air::hip
#endif
