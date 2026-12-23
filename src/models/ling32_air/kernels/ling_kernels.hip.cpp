#if defined(ENGINE_ENABLE_HIP)
#include "src/models/ling32_air/kernels/ling_kernels.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "src/families/qwen/hip_common/quant_ops.hpp"
#include "src/models/ling32_air/kernels/ling_warp.hpp"

namespace gufo::models::ling32_air::hip {
namespace {

__device__ inline float SigmoidF(float x) {
  return 1.0F / (1.0F + expf(-x));
}

__device__ inline float SiLUF(float x) {
  return x * SigmoidF(x);
}

// Canonical MLA 576-dim dot product for one query lane. Each lane owns the
// 18 dimensions (two latent halves per w plus the two rope pairs); four
// independent FP32 chains feed a 32-lane XOR reduction. All MLA attention
// kernels use this helper so prefill rows and single-row paths stay bitwise
// identical for the same query. The accumulation grouping differs from the
// Phase 4 eight-partial tree (documented numerical change).
template<typename Q0, typename Q1>
__device__ __forceinline__ float MlaDot576Score(const Q0& q0, const Q1& q1,
                                                float qp0, float qp1,
                                                const float (&r0)[8],
                                                const float (&r1)[8], float rp0,
                                                float rp1) {
  float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (unsigned w = 0; w < 8; ++w) {
    acc[w & 3u] = __fmaf_rn(q0[w], r0[w], acc[w & 3u]);
    acc[(w + 2u) & 3u] = __fmaf_rn(q1[w], r1[w], acc[(w + 2u) & 3u]);
    if (w < 2) {
      const float qp = w == 0 ? qp0 : qp1;
      const float rp = w == 0 ? rp0 : rp1;
      acc[(w + 1u) & 3u] = __fmaf_rn(qp, rp, acc[(w + 1u) & 3u]);
    }
  }
  float total = (acc[0] + acc[1]) + (acc[2] + acc[3]);
  total = WarpSum(total);
  return total * rsqrtf(192.0F);
}

__global__ void LingConvSiLUKernel(
    const float* __restrict__ raw_q, const float* __restrict__ raw_k,
    const float* __restrict__ raw_v, const float* __restrict__ conv_q,
    const float* __restrict__ conv_k, const float* __restrict__ conv_v,
    float* __restrict__ history, float* __restrict__ q_out,
    float* __restrict__ k_out, float* __restrict__ v_out, std::uint32_t inner,
    std::uint32_t d_conv) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= inner) {
    return;
  }
  const std::uint32_t hist_range = (d_conv - 1) * inner;
  float* hist_q = history + c;
  float* hist_k = history + hist_range + c;
  float* hist_v = history + 2 * hist_range + c;
  const float* raw_ptr[3] = {raw_q + c, raw_k + c, raw_v + c};
  const float* w_ptr[3] = {conv_q + c * d_conv, conv_k + c * d_conv,
                           conv_v + c * d_conv};
  float* h_ptr[3] = {hist_q, hist_k, hist_v};
  float* o_ptr[3] = {q_out + c, k_out + c, v_out + c};
#pragma unroll
  for (int t = 0; t < 3; ++t) {
    float acc = 0.0F;
    for (std::uint32_t k = 0; k + 1 < d_conv; ++k) {
      acc += h_ptr[t][k * inner] * w_ptr[t][k];
    }
    acc += *raw_ptr[t] * w_ptr[t][d_conv - 1];
    for (std::uint32_t k = 0; k + 2 < d_conv; ++k) {
      h_ptr[t][k * inner] = h_ptr[t][(k + 1) * inner];
    }
    h_ptr[t][(d_conv - 2) * inner] = *raw_ptr[t];
    *o_ptr[t] = SiLUF(acc);
  }
}

// Token-major batch variant parallel over (token, channel): every output
// reads its previous d_conv-1 raw inputs (or the incoming history for the
// first tokens) with the same accumulation order as the scalar kernel.
__device__ __forceinline__ float LingConvOne(
    const float* __restrict__ raw, const float* __restrict__ weight,
    const float* __restrict__ old_history, std::uint32_t batch_token,
    std::uint32_t inner, std::uint32_t d_conv, std::uint32_t c,
    std::size_t stream_history) {
  float acc = 0.0F;
#pragma unroll
  for (std::uint32_t k = 0; k + 1 < d_conv; ++k) {
    const std::int32_t p = static_cast<std::int32_t>(batch_token) -
                           static_cast<std::int32_t>(d_conv - 1) +
                           static_cast<std::int32_t>(k);
    const float x =
        p >= 0 ? raw[static_cast<std::size_t>(p) * inner + c]
               : old_history[stream_history +
                             static_cast<std::size_t>(
                                 p + static_cast<std::int32_t>(d_conv - 1)) *
                                 inner +
                             c];
    acc += x * weight[k];
  }
  acc += raw[static_cast<std::size_t>(batch_token) * inner + c] *
         weight[d_conv - 1];
  return SiLUF(acc);
}

__global__ void LingConvSiLUBatchKernel(
    const float* __restrict__ raw_q, const float* __restrict__ raw_k,
    const float* __restrict__ raw_v, const float* __restrict__ conv_q,
    const float* __restrict__ conv_k, const float* __restrict__ conv_v,
    float* __restrict__ history, float* __restrict__ q_out,
    float* __restrict__ k_out, float* __restrict__ v_out, std::uint32_t inner,
    std::uint32_t d_conv, std::uint32_t batch) {
  const std::uint64_t total = static_cast<std::uint64_t>(batch) * inner;
  const std::uint64_t idx =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const std::uint32_t b = static_cast<std::uint32_t>(idx / inner);
  const std::uint32_t c = static_cast<std::uint32_t>(idx % inner);
  const std::uint32_t hist_range = (d_conv - 1) * inner;
  const std::size_t off = static_cast<std::size_t>(b) * inner + c;
  const std::size_t woff = static_cast<std::size_t>(c) * d_conv;
  q_out[off] =
      LingConvOne(raw_q, conv_q + woff, history, b, inner, d_conv, c, 0);
  k_out[off] = LingConvOne(raw_k, conv_k + woff, history, b, inner, d_conv, c,
                           hist_range);
  v_out[off] = LingConvOne(raw_v, conv_v + woff, history, b, inner, d_conv, c,
                           2 * hist_range);
}

__global__ void LingConvStateUpdateKernel(
    const float* __restrict__ raw_q, const float* __restrict__ raw_k,
    const float* __restrict__ raw_v, float* __restrict__ history,
    std::uint32_t inner, std::uint32_t d_conv, std::uint32_t batch) {
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= inner || t >= 3) {
    return;
  }
  const std::uint32_t hist_range = (d_conv - 1) * inner;
  float* h = history + t * hist_range + c;
  const float* raw = (t == 0 ? raw_q : t == 1 ? raw_k : raw_v);
  float old[4];
#pragma unroll
  for (std::uint32_t k = 0; k + 1 < d_conv; ++k) {
    old[k] = h[k * inner];
  }
#pragma unroll
  for (std::uint32_t k = 0; k + 1 < d_conv; ++k) {
    const std::int32_t p = static_cast<std::int32_t>(batch) -
                           static_cast<std::int32_t>(d_conv - 1) +
                           static_cast<std::int32_t>(k);
    const float value = p >= 0
                            ? raw[static_cast<std::size_t>(p) * inner + c]
                            : old[static_cast<std::uint32_t>(
                                  p + static_cast<std::int32_t>(d_conv - 1))];
    h[k * inner] = value;
  }
}

__global__ __launch_bounds__(1024, 1) void LingKdaRecurrenceKernel(
    const float* __restrict__ q_in, const float* __restrict__ k_in,
    const float* __restrict__ v_in, const float* __restrict__ f_raw,
    const float* __restrict__ dt, const float* __restrict__ ssm_a,
    const float* __restrict__ beta_logits, float* __restrict__ state,
    float* __restrict__ out, std::uint32_t n_head, std::uint32_t head_dim,
    float gate_lower_bound, float eps) {
  const std::uint32_t h = blockIdx.x;
  if (h >= n_head) {
    return;
  }
  const std::uint32_t tid = threadIdx.x;
  __shared__ __align__(16) float s_q[128];
  __shared__ __align__(16) float s_k[128];
  __shared__ float s_v[128];
  __shared__ __align__(16) float s_decay[128];
  __shared__ float s_beta;
  __shared__ float s_qscale;
  __shared__ float s_kscale;

  const std::uint32_t base = h * head_dim;
  if (tid < head_dim) {
    s_q[tid] = q_in[base + tid];
    s_k[tid] = k_in[base + tid];
    s_v[tid] = v_in[base + tid];
    const float pre = (f_raw[base + tid] + dt[base + tid]) * ssm_a[h];
    s_decay[tid] = expf(gate_lower_bound * SigmoidF(pre));
  }
  if (tid == 0) {
    s_beta = SigmoidF(beta_logits[h]);
  }
  __syncthreads();
  if (tid == 0) {
    float q_sq = 0.0F;
    float k_sq = 0.0F;
    for (std::uint32_t i = 0; i < head_dim; ++i) {
      q_sq += s_q[i] * s_q[i];
      k_sq += s_k[i] * s_k[i];
    }
    s_qscale = 1.0F / sqrtf(q_sq + eps);
    s_kscale = 1.0F / sqrtf(k_sq + eps);
  }
  __syncthreads();
  if (tid < head_dim) {
    s_q[tid] *= s_qscale;
    s_k[tid] *= s_kscale;
  }
  __syncthreads();

  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31;
  float* state_h = state + static_cast<std::size_t>(h) * head_dim * head_dim;
  const float rsqrt_head = rsqrtf(static_cast<float>(head_dim));
  for (std::uint32_t row = warp; row < head_dim; row += 32) {
    const std::uint32_t i0 = lane * 4;
    const float4 decay4 = *reinterpret_cast<const float4*>(s_decay + i0);
    const float4 k4 = *reinterpret_cast<const float4*>(s_k + i0);
    const float4 q4 = *reinterpret_cast<const float4*>(s_q + i0);
    float4* row_ptr =
        reinterpret_cast<float4*>(state_h + row * head_dim) + lane;
    float4 m = *row_ptr;
    m.x *= decay4.x;
    m.y *= decay4.y;
    m.z *= decay4.z;
    m.w *= decay4.w;
    float dot = m.x * k4.x + m.y * k4.y + m.z * k4.z + m.w * k4.w;
    dot = WarpSum(dot);
    const float delta = (s_v[row] - dot) * s_beta;
    m.x += k4.x * delta;
    m.y += k4.y * delta;
    m.z += k4.z * delta;
    m.w += k4.w * delta;
    *row_ptr = m;
    float o = m.x * q4.x + m.y * q4.y + m.z * q4.z + m.w * q4.w;
    o = WarpSum(o);
    if (lane == 0) {
      out[base + row] = o * rsqrt_head;
    }
  }
}

// Token-major batch variant: one block per head replays the recurrence over
// the tokens in order, keeping the transposed state in the same rows so each
// step is bit-identical to the scalar kernel.
__global__ __launch_bounds__(1024, 1) void LingKdaRecurrenceBatchKernel(
    const float* __restrict__ q_in, const float* __restrict__ k_in,
    const float* __restrict__ v_in, const float* __restrict__ f_raw,
    const float* __restrict__ dt, const float* __restrict__ ssm_a,
    const float* __restrict__ beta_logits, float* __restrict__ state,
    float* __restrict__ out, std::uint32_t n_head, std::uint32_t head_dim,
    float gate_lower_bound, float eps, std::uint32_t batch) {
  const std::uint32_t h = blockIdx.x;
  if (h >= n_head) {
    return;
  }
  const std::uint32_t tid = threadIdx.x;
  __shared__ __align__(16) float s_q[128];
  __shared__ __align__(16) float s_k[128];
  __shared__ float s_v[128];
  __shared__ __align__(16) float s_decay[128];
  __shared__ float s_beta;
  __shared__ float s_qscale;
  __shared__ float s_kscale;

  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31;
  float* state_h = state + static_cast<std::size_t>(h) * head_dim * head_dim;
  const float rsqrt_head = rsqrtf(static_cast<float>(head_dim));
  // Keep the 128x128 transposed state resident in registers across the
  // whole batch: each warp owns up to four rows (16 floats per lane),
  // loaded once and written back once. Arithmetic per token is unchanged.
  constexpr std::uint32_t kRowsPerWarp = 4;
  float4 m[kRowsPerWarp];
#pragma unroll
  for (std::uint32_t r = 0; r < kRowsPerWarp; ++r) {
    const std::uint32_t row = warp + r * 32;
    if (row < head_dim) {
      m[r] = reinterpret_cast<const float4*>(state_h + row * head_dim)[lane];
    }
  }
  for (std::uint32_t b = 0; b < batch; ++b) {
    const std::size_t base =
        (static_cast<std::size_t>(b) * n_head + h) * head_dim;
    if (tid < head_dim) {
      s_q[tid] = q_in[base + tid];
      s_k[tid] = k_in[base + tid];
      s_v[tid] = v_in[base + tid];
      const float pre = (f_raw[base + tid] + dt[h * head_dim + tid]) * ssm_a[h];
      s_decay[tid] = expf(gate_lower_bound * SigmoidF(pre));
    }
    if (tid == 0) {
      s_beta = SigmoidF(beta_logits[static_cast<std::size_t>(b) * n_head + h]);
    }
    __syncthreads();
    if (tid == 0) {
      float q_sq = 0.0F;
      float k_sq = 0.0F;
      for (std::uint32_t i = 0; i < head_dim; ++i) {
        q_sq += s_q[i] * s_q[i];
        k_sq += s_k[i] * s_k[i];
      }
      s_qscale = 1.0F / sqrtf(q_sq + eps);
      s_kscale = 1.0F / sqrtf(k_sq + eps);
    }
    __syncthreads();
    if (tid < head_dim) {
      s_q[tid] *= s_qscale;
      s_k[tid] *= s_kscale;
    }
    __syncthreads();

    const std::uint32_t i0 = lane * 4;
    const float4 decay4 = *reinterpret_cast<const float4*>(s_decay + i0);
    const float4 k4 = *reinterpret_cast<const float4*>(s_k + i0);
    const float4 q4 = *reinterpret_cast<const float4*>(s_q + i0);
#pragma unroll
    for (std::uint32_t r = 0; r < kRowsPerWarp; ++r) {
      const std::uint32_t row = warp + r * 32;
      if (row >= head_dim)
        continue;
      m[r].x *= decay4.x;
      m[r].y *= decay4.y;
      m[r].z *= decay4.z;
      m[r].w *= decay4.w;
      float dot = m[r].x * k4.x + m[r].y * k4.y + m[r].z * k4.z + m[r].w * k4.w;
      dot = WarpSum(dot);
      const float delta = (s_v[row] - dot) * s_beta;
      m[r].x += k4.x * delta;
      m[r].y += k4.y * delta;
      m[r].z += k4.z * delta;
      m[r].w += k4.w * delta;
      float o = m[r].x * q4.x + m[r].y * q4.y + m[r].z * q4.z + m[r].w * q4.w;
      o = WarpSum(o);
      if (lane == 0) {
        out[base + row] = o * rsqrt_head;
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (std::uint32_t r = 0; r < kRowsPerWarp; ++r) {
    const std::uint32_t row = warp + r * 32;
    if (row < head_dim) {
      reinterpret_cast<float4*>(state_h + row * head_dim)[lane] = m[r];
    }
  }
}

__global__ void LingGateMulKernel(const float* __restrict__ o,
                                  const float* __restrict__ gate,
                                  float* __restrict__ out, std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = o[i] * SigmoidF(gate[i]);
  }
}

__global__ void LingNormGateMulKernel(const float* __restrict__ x,
                                      const float* __restrict__ weight,
                                      const float* __restrict__ gate,
                                      float* __restrict__ out,
                                      std::uint32_t head_dim, float eps) {
  const std::uint32_t h = blockIdx.x;
  const float* x_head = x + static_cast<std::size_t>(h) * head_dim;
  const float* g_head = gate + static_cast<std::size_t>(h) * head_dim;
  float* out_head = out + static_cast<std::size_t>(h) * head_dim;
  __shared__ float s_sum[256];
  const std::size_t tid = threadIdx.x;
  float sum_sq = 0.0F;
  for (std::size_t i = tid; i < head_dim; i += blockDim.x) {
    const float val = x_head[i];
    sum_sq += val * val;
  }
  s_sum[tid] = sum_sq;
  __syncthreads();
  for (std::size_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
    }
    __syncthreads();
  }
  const float mean_sq = s_sum[0] / static_cast<float>(head_dim);
  const float inv_rms = rsqrtf(mean_sq + eps);
  for (std::size_t i = tid; i < head_dim; i += blockDim.x) {
    const float w = weight[i];
    const float normed = (x_head[i] * inv_rms) * w;
    out_head[i] = normed * SigmoidF(g_head[i]);
  }
}

__global__ void LingRopeKernel(
    const float* __restrict__ cos_t, const float* __restrict__ sin_t,
    float* __restrict__ q_all, float* __restrict__ k_pe, std::uint32_t n_head,
    std::uint32_t qk_head_dim, std::uint32_t qk_nope_dim,
    std::uint32_t rope_dim, bool mrope, std::uint32_t kv_dim) {
  const std::uint32_t pairs = rope_dim / 2;
  cos_t += blockIdx.y * pairs;
  sin_t += blockIdx.y * pairs;
  q_all += blockIdx.y * n_head * qk_head_dim;
  k_pe += blockIdx.y * kv_dim;
  const std::uint32_t i = threadIdx.x;
  if (i >= pairs) {
    return;
  }
  float* base = k_pe;
  if (blockIdx.x < n_head) {
    base = q_all + static_cast<std::size_t>(blockIdx.x) * qk_head_dim +
           qk_nope_dim;
  }
  const float c = cos_t[i];
  const float s = sin_t[i];
  if (mrope) {
    const float x0 = base[i];
    const float x1 = base[i + pairs];
    base[i] = x0 * c - x1 * s;
    base[i + pairs] = x0 * s + x1 * c;
  } else {
    const float x0 = base[2 * i];
    const float x1 = base[2 * i + 1];
    base[2 * i] = x0 * c - x1 * s;
    base[2 * i + 1] = x0 * s + x1 * c;
  }
}

__global__ void LingKvWriteKernel(float* __restrict__ cache_row,
                                  const float* __restrict__ kv_norm,
                                  const float* __restrict__ k_pe,
                                  std::uint32_t kv_dim, std::uint32_t kv_rank) {
  cache_row += blockIdx.y * kv_dim;
  kv_norm += blockIdx.y * kv_rank;
  k_pe += blockIdx.y * kv_dim;
  for (std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x; d < kv_dim;
       d += blockDim.x * gridDim.x) {
    cache_row[d] = d < kv_rank ? kv_norm[d] : k_pe[d - kv_rank];
  }
}

__global__ void LingMlaAttentionKernel(
    const float* __restrict__ q_latent, const float* __restrict__ q_pe_all,
    std::uint32_t qk_head_dim, std::uint32_t qk_nope_dim,
    std::uint32_t rope_dim, const float* __restrict__ kv_cache,
    std::uint32_t pos, std::uint32_t kv_rank, float* __restrict__ ctx_out) {
  const std::uint32_t h = blockIdx.y * gridDim.x + blockIdx.x;
  pos += blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t kv_dim = kv_rank + rope_dim;
  __shared__ float s_q[1024];
  __shared__ float s_warp[8];
  __shared__ float s_ctx[512];
  const float* q_lat = q_latent + static_cast<std::size_t>(h) * kv_rank;
  const float* q_pe =
      q_pe_all + static_cast<std::size_t>(h) * qk_head_dim + qk_nope_dim;
  for (std::uint32_t d = tid; d < kv_dim; d += blockDim.x) {
    s_q[d] = d < kv_rank ? q_lat[d] : q_pe[d - kv_rank];
  }
  if (tid < kv_rank) {
    s_ctx[tid] = 0.0F;
  }
  __syncthreads();

  const float scale = rsqrtf(static_cast<float>(qk_head_dim));
  float max_score = -1.0e30F;
  float sum = 0.0F;
  for (std::uint32_t p = 0; p <= pos; ++p) {
    const float* row = kv_cache + static_cast<std::size_t>(p) * kv_dim;
    float dot = 0.0F;
    for (std::uint32_t d = tid; d < kv_dim; d += blockDim.x) {
      dot = __fmaf_rn(s_q[d], row[d], dot);
    }
    dot = WarpSum(dot);
    if ((tid & 31) == 0) {
      s_warp[tid >> 5] = dot;
    }
    __syncthreads();
    if (tid == 0) {
      float total = 0.0F;
      for (int w = 0; w < 8; ++w) {
        total += s_warp[w];
      }
      s_warp[0] = total * scale;
    }
    __syncthreads();
    const float score = s_warp[0];
    if (p == 0) {
      max_score = score;
      sum = 1.0F;
      for (std::uint32_t d = tid; d < kv_rank; d += blockDim.x) {
        s_ctx[d] = row[d];
      }
    } else if (score > max_score) {
      const float corr = expf(max_score - score);
      sum = sum * corr + 1.0F;
      max_score = score;
      for (std::uint32_t d = tid; d < kv_rank; d += blockDim.x) {
        s_ctx[d] = s_ctx[d] * corr + row[d];
      }
    } else {
      const float alpha = expf(score - max_score);
      sum += alpha;
      for (std::uint32_t d = tid; d < kv_rank; d += blockDim.x) {
        s_ctx[d] += alpha * row[d];
      }
    }
    __syncthreads();
  }
  const float inv_sum = 1.0F / sum;
  for (std::uint32_t d = tid; d < kv_rank; d += blockDim.x) {
    ctx_out[static_cast<std::size_t>(h) * kv_rank + d] = s_ctx[d] * inv_sum;
  }
}

// Head-grouped exact MLA attention. One warp owns one head and RowsPerWarp
// query rows; every warp in a block shares the same KV tile staged once in
// LDS. Every query row uses the canonical MlaDot576Score reduction and the
// same online-softmax/value recurrence, so prefill row grouping does not
// change a row's result.
template<unsigned HeadsPerBlock, unsigned RowsPerWarp>
__global__ __launch_bounds__(HeadsPerBlock * 32) void LingMlaHeadGroupedKernel(
    const float* __restrict__ q_latent, const float* __restrict__ q_all,
    const float* __restrict__ cache, unsigned pos, unsigned total_rows,
    float* __restrict__ out) {
  constexpr unsigned kTile = 8;
  constexpr unsigned kKvDim = 576;
  __shared__ __align__(16) float s_kv[kTile * kKvDim];
  const unsigned tid = threadIdx.x;
  const unsigned warp = tid >> 5u;
  const unsigned lane = tid & 31u;
  const unsigned n_head = gridDim.x * HeadsPerBlock;
  const unsigned head = blockIdx.x * HeadsPerBlock + warp;
  const bool head_live = head < n_head;
  const unsigned row0 = blockIdx.y * RowsPerWarp;
  const unsigned group_rows =
      min(RowsPerWarp, total_rows > row0 ? total_rows - row0 : 0U);
  const unsigned end_last = pos + row0 + group_rows;

  float q0[RowsPerWarp][8];
  float q1[RowsPerWarp][8];
  float qp[RowsPerWarp][2];
  float a0[RowsPerWarp][8];
  float a1[RowsPerWarp][8];
  float maximum[RowsPerWarp];
  float sum[RowsPerWarp];
#pragma unroll
  for (unsigned r = 0; r < RowsPerWarp; ++r) {
    maximum[r] = -1.0e30F;
    sum[r] = 0.0F;
#pragma unroll
    for (unsigned w = 0; w < 8; ++w) {
      q0[r][w] = 0.0F;
      q1[r][w] = 0.0F;
      a0[r][w] = 0.0F;
      a1[r][w] = 0.0F;
    }
    qp[r][0] = 0.0F;
    qp[r][1] = 0.0F;
    if (head_live && r < group_rows) {
      const unsigned h = (row0 + r) * n_head + head;
      const float* ql = q_latent + static_cast<std::size_t>(h) * 512;
      const float* qr = q_all + static_cast<std::size_t>(h) * 192 + 128;
#pragma unroll
      for (unsigned w = 0; w < 8; ++w) {
        q0[r][w] = ql[lane + 32 * w];
        q1[r][w] = ql[lane + 256 + 32 * w];
      }
      qp[r][0] = qr[lane];
      qp[r][1] = qr[32 + lane];
    }
  }

  for (unsigned base = 0; base < end_last; base += kTile) {
    const unsigned limit = min(kTile, end_last - base);
    const unsigned vecs = limit * (kKvDim / 4);
    for (unsigned i = tid; i < vecs; i += blockDim.x) {
      const unsigned key = i / (kKvDim / 4);
      const unsigned col = (i % (kKvDim / 4)) * 4;
      const float4 v = *reinterpret_cast<const float4*>(
          cache + static_cast<std::size_t>(base + key) * kKvDim + col);
      *reinterpret_cast<float4*>(s_kv + key * kKvDim + col) = v;
    }
    __syncthreads();
    if (head_live && group_rows != 0) {
#pragma unroll
      for (unsigned i = 0; i < kTile; ++i) {
        if (base + i >= end_last)
          break;
        const unsigned key = base + i;
        const float* row = s_kv + i * kKvDim;
        // Stage the KV row values once in registers and use them for both
        // the score dot and the value accumulation of every query row.
        float r0[8], r1[8], rp[2];
#pragma unroll
        for (unsigned w = 0; w < 8; ++w) {
          r0[w] = row[lane + 32 * w];
          r1[w] = row[256 + lane + 32 * w];
        }
        rp[0] = row[512 + lane];
        rp[1] = row[544 + lane];
#pragma unroll
        for (unsigned r = 0; r < RowsPerWarp; ++r) {
          if (r >= group_rows || key >= pos + row0 + r + 1)
            continue;
          const float score = MlaDot576Score(q0[r], q1[r], qp[r][0], qp[r][1],
                                             r0, r1, rp[0], rp[1]);
          if (key == 0) {
            maximum[r] = score;
            sum[r] = 1.0F;
#pragma unroll
            for (unsigned w = 0; w < 8; ++w) {
              a0[r][w] = r0[w];
              a1[r][w] = r1[w];
            }
          } else if (score > maximum[r]) {
            const float corr = expf(maximum[r] - score);
            sum[r] = sum[r] * corr + 1.0F;
            maximum[r] = score;
#pragma unroll
            for (unsigned w = 0; w < 8; ++w) {
              a0[r][w] = a0[r][w] * corr + r0[w];
              a1[r][w] = a1[r][w] * corr + r1[w];
            }
          } else {
            const float alpha = expf(score - maximum[r]);
            sum[r] += alpha;
#pragma unroll
            for (unsigned w = 0; w < 8; ++w) {
              a0[r][w] += alpha * r0[w];
              a1[r][w] += alpha * r1[w];
            }
          }
        }
      }
    }
    __syncthreads();
  }
  if (head_live && group_rows != 0) {
#pragma unroll
    for (unsigned r = 0; r < RowsPerWarp; ++r) {
      if (r >= group_rows)
        continue;
      const unsigned h = (row0 + r) * n_head + head;
      float* dst = out + static_cast<std::size_t>(h) * 512;
      const float inv_sum = 1.0F / sum[r];
#pragma unroll
      for (unsigned w = 0; w < 8; ++w) {
        dst[lane + 32 * w] = a0[r][w] * inv_sum;
        dst[lane + 256 + 32 * w] = a1[r][w] * inv_sum;
      }
    }
  }
}

// --- Exact two-phase MLA attention for a single decode row ---
//
// Phase 1: parallel per-key scores. One block owns eight consecutive keys
// and all heads; each warp emulates the scalar kernel's 256-thread reduction
// mapping for its head, and the KV tile is staged once in LDS for all heads.
__global__ __launch_bounds__(1024) void LingMlaScoreKernel(
    const float* __restrict__ q_latent, const float* __restrict__ q_all,
    const float* __restrict__ cache, unsigned end, unsigned n_head,
    unsigned stride, float* __restrict__ scores) {
  constexpr unsigned kTile = 8;
  constexpr unsigned kKvDim = 576;
  __shared__ __align__(16) float s_kv[kTile * kKvDim];
  const unsigned tid = threadIdx.x;
  const unsigned warp = tid >> 5u;
  const unsigned lane = tid & 31u;
  const unsigned base = blockIdx.x * kTile;
  const unsigned limit = min(kTile, end > base ? end - base : 0U);
  const unsigned vecs = limit * (kKvDim / 4);
  for (unsigned i = tid; i < vecs; i += blockDim.x) {
    const unsigned key = i / (kKvDim / 4);
    const unsigned col = (i % (kKvDim / 4)) * 4;
    const float4 v = *reinterpret_cast<const float4*>(
        cache + static_cast<std::size_t>(base + key) * kKvDim + col);
    *reinterpret_cast<float4*>(s_kv + key * kKvDim + col) = v;
  }
  __syncthreads();
  if (warp >= n_head)
    return;
  const float* ql = q_latent + static_cast<std::size_t>(warp) * 512;
  const float* qr = q_all + static_cast<std::size_t>(warp) * 192 + 128;
  float q0[8], q1[8];
#pragma unroll
  for (unsigned w = 0; w < 8; ++w) {
    q0[w] = ql[lane + 32 * w];
    q1[w] = ql[lane + 256 + 32 * w];
  }
  const float qp0 = qr[lane];
  const float qp1 = qr[32 + lane];
#pragma unroll
  for (unsigned i = 0; i < kTile; ++i) {
    if (i >= limit)
      break;
    const float* row = s_kv + i * kKvDim;
    float r0[8], r1[8];
#pragma unroll
    for (unsigned w = 0; w < 8; ++w) {
      r0[w] = row[lane + 32 * w];
      r1[w] = row[256 + lane + 32 * w];
    }
    const float rp0 = row[512 + lane];
    const float rp1 = row[544 + lane];
    const float score = MlaDot576Score(q0, q1, qp0, qp1, r0, r1, rp0, rp1);
    if (lane == 0)
      scores[static_cast<std::size_t>(warp) * stride + base + i] = score;
  }
}

// Phase 2: per-head sequential max/sum factors. Prefix maxima are computed in
// parallel with a block scan; the encoded factor keeps the exact branch and
// expf operand of the scalar recurrence, and one thread replays the scalar
// sum in key order.
__global__ __launch_bounds__(256) void LingMlaSoftmaxKernel(
    float* __restrict__ scores, float* __restrict__ inv_sum, unsigned n_head,
    unsigned end, unsigned stride) {
  (void)inv_sum;
  constexpr unsigned kChunk = 2048;
  constexpr unsigned kPerThread = 8;
  const unsigned head = blockIdx.x;
  if (head >= n_head)
    return;
  const unsigned tid = threadIdx.x;
  __shared__ float s_scores[kChunk];
  __shared__ float s_pref[kChunk];
  __shared__ float s_tmax[256];
  __shared__ float s_carry_max;
  float* row = scores + static_cast<std::size_t>(head) * stride;
  if (tid == 0) {
    s_carry_max = -INFINITY;
  }
  __syncthreads();
  for (unsigned base = 0; base < end; base += kChunk) {
    const unsigned limit = min(kChunk, end - base);
    for (unsigned idx = tid; idx < kChunk; idx += blockDim.x) {
      s_scores[idx] = idx < limit ? row[base + idx] : -INFINITY;
    }
    __syncthreads();
    const unsigned start = tid * kPerThread;
    float running = s_scores[start];
    s_pref[start] = running;
#pragma unroll
    for (unsigned j = 1; j < kPerThread; ++j) {
      const float v = s_scores[start + j];
      if (v > running)
        running = v;
      s_pref[start + j] = running;
    }
    s_tmax[tid] = running;
    __syncthreads();
    for (unsigned offset = 1; offset < 256; offset <<= 1) {
      const float prev = tid >= offset ? s_tmax[tid - offset] : -INFINITY;
      __syncthreads();
      if (prev > s_tmax[tid])
        s_tmax[tid] = prev;
      __syncthreads();
    }
    const float carry = s_carry_max;
    const float before_thread = tid > 0 ? s_tmax[tid - 1] : carry;
    float before = before_thread > carry ? before_thread : carry;
#pragma unroll
    for (unsigned j = 0; j < kPerThread; ++j) {
      const unsigned idx = start + j;
      if (idx >= limit)
        continue;
      const float score = s_scores[idx];
      float factor;
      if (base == 0 && idx == 0) {
        factor = 0.0F;
      } else {
        float mprev;
        if (j == 0) {
          mprev = before;
        } else {
          const float local_prev = s_pref[idx - 1];
          mprev = local_prev > before ? local_prev : before;
        }
        if (score > mprev)
          factor = expf(mprev - score);
        else
          factor = -expf(score - mprev);
      }
      s_scores[idx] = factor;
      row[base + idx] = factor;
    }
    __syncthreads();
    if (tid == 0) {
      const float chunk_max = s_tmax[255];
      if (base == 0) {
        s_carry_max = chunk_max;
      } else if (chunk_max > s_carry_max) {
        s_carry_max = chunk_max;
      }
    }
    __syncthreads();
  }
}

// Phase 3: dimension-parallel value accumulation. Each thread owns one
// (head, output-dimension) chain and replays the scalar branch order over
// keys; V rows are staged once per dim group and factors once per head.
template<unsigned HeadsPerBlock>
__global__ __launch_bounds__(HeadsPerBlock * 32) void LingMlaValueKernel(
    const float* __restrict__ cache, const float* __restrict__ factors,
    const float* __restrict__ inv_sum, unsigned end, unsigned n_head,
    unsigned stride, float* __restrict__ out) {
  (void)inv_sum;
  constexpr unsigned kTile = 32;
  constexpr unsigned kKvDim = 576;
  const unsigned tid = threadIdx.x;
  const unsigned warp = tid >> 5u;
  const unsigned lane = tid & 31u;
  const unsigned head = blockIdx.y * HeadsPerBlock + warp;
  const bool live = head < n_head;
  const unsigned dim_base = blockIdx.x * 32;
  float a = 0.0F;
  float sum = 1.0F;
  if constexpr (HeadsPerBlock == 32) {
    // Double-buffer the 32-key V/factor tile: issue the next tile's global
    // loads before computing the current recurrence, then commit them to the
    // other LDS buffer. Arithmetic order per key is unchanged.
    __shared__ float s_v[2][kTile][32];
    __shared__ float s_f[2][kTile][HeadsPerBlock];
    const unsigned load_key = tid >> 5u;
    const unsigned load_dim = tid & 31u;
    const unsigned factor_key = lane;
    s_v[0][load_key][load_dim] =
        (load_key < end) ? cache[static_cast<std::size_t>(load_key) * kKvDim +
                                 dim_base + load_dim]
                         : 0.0F;
    if (live) {
      s_f[0][factor_key][warp] =
          (factor_key < end)
              ? factors[static_cast<std::size_t>(head) * stride + factor_key]
              : 0.0F;
    }
    __syncthreads();
    unsigned buf = 0;
    for (unsigned base = 0; base < end; base += kTile) {
      const unsigned next = base + kTile;
      float next_v = 0.0F;
      float next_f = 0.0F;
      if (next < end) {
        if (next + load_key < end) {
          next_v = cache[static_cast<std::size_t>(next + load_key) * kKvDim +
                         dim_base + load_dim];
        }
        if (live && next + factor_key < end) {
          next_f = factors[static_cast<std::size_t>(head) * stride + next +
                           factor_key];
        }
      }
      if (live) {
#pragma unroll
        for (unsigned key = 0; key < kTile; ++key) {
          if (base + key >= end)
            break;
          const float v = s_v[buf][key][lane];
          const float f = s_f[buf][key][warp];
          if (base + key == 0) {
            a = v;
          } else if (f > 0.0F) {
            a = a * f + v;
            sum = sum * f + 1.0F;
          } else {
            const float alpha = -f;
            a += alpha * v;
            sum += alpha;
          }
        }
      }
      if (next < end) {
        s_v[buf ^ 1][load_key][load_dim] = next_v;
        if (live) {
          s_f[buf ^ 1][factor_key][warp] = next_f;
        }
      }
      __syncthreads();
      buf ^= 1;
    }
    if (live) {
      const float inv = 1.0F / sum;
      out[static_cast<std::size_t>(head) * 512 + dim_base + lane] = a * inv;
    }
    return;
  }
  __shared__ float s_v[kTile][32];
  __shared__ float s_f[kTile][HeadsPerBlock];
  for (unsigned base = 0; base < end; base += kTile) {
    for (unsigned flat = tid; flat < kTile * 32; flat += blockDim.x) {
      const unsigned key = flat >> 5u;
      const unsigned d = flat & 31u;
      if (base + key < end) {
        s_v[key][d] =
            cache[static_cast<std::size_t>(base + key) * kKvDim + dim_base + d];
      } else {
        s_v[key][d] = 0.0F;
      }
    }
    for (unsigned key = lane; key < kTile; key += 32) {
      if (live && base + key < end) {
        s_f[key][warp] =
            factors[static_cast<std::size_t>(head) * stride + base + key];
      } else if (live) {
        s_f[key][warp] = 0.0F;
      }
    }
    __syncthreads();
    if (live) {
#pragma unroll
      for (unsigned key = 0; key < kTile; ++key) {
        if (base + key >= end)
          break;
        const float v = s_v[key][lane];
        const float f = s_f[key][warp];
        if (base + key == 0) {
          a = v;
        } else if (f > 0.0F) {
          a = a * f + v;
          sum = sum * f + 1.0F;
        } else {
          const float alpha = -f;
          a += alpha * v;
          sum += alpha;
        }
      }
    }
    __syncthreads();
  }
  if (live) {
    const float inv = 1.0F / sum;
    out[static_cast<std::size_t>(head) * 512 + dim_base + lane] = a * inv;
  }
}

// Isolated split-KV experiment: compute local prefix-max factors per
// contiguous key slice, then accumulate each split in parallel without any
// per-dimension expf work; the deterministic reduce kernel merges splits in
// ascending order.
__global__ __launch_bounds__(256) void LingMlaSplitSoftmaxKernel(
    float* __restrict__ scores, float* __restrict__ partial, unsigned n_head,
    unsigned end, unsigned stride, unsigned splits) {
  const unsigned head = blockIdx.x;
  const unsigned split = blockIdx.y;
  if (head >= n_head || split >= splits)
    return;
  constexpr unsigned kChunk = 2048;
  constexpr unsigned kPerThread = 8;
  constexpr unsigned kStateStride = 514;
  const unsigned begin =
      static_cast<unsigned>((static_cast<std::uint64_t>(end) * split) / splits);
  const unsigned finish = static_cast<unsigned>(
      (static_cast<std::uint64_t>(end) * (split + 1)) / splits);
  const unsigned tid = threadIdx.x;
  __shared__ float s_scores[kChunk];
  __shared__ float s_pref[kChunk];
  __shared__ float s_tmax[256];
  __shared__ float s_carry_max;
  float* row = scores + static_cast<std::size_t>(head) * stride;
  if (tid == 0) {
    s_carry_max = -INFINITY;
  }
  __syncthreads();
  for (unsigned base = begin; base < finish; base += kChunk) {
    const unsigned limit = min(kChunk, finish - base);
    for (unsigned idx = tid; idx < kChunk; idx += blockDim.x) {
      s_scores[idx] = idx < limit ? row[base + idx] : -INFINITY;
    }
    __syncthreads();
    const unsigned start = tid * kPerThread;
    float running = s_scores[start];
    s_pref[start] = running;
#pragma unroll
    for (unsigned j = 1; j < kPerThread; ++j) {
      const float v = s_scores[start + j];
      if (v > running)
        running = v;
      s_pref[start + j] = running;
    }
    s_tmax[tid] = running;
    __syncthreads();
    for (unsigned offset = 1; offset < 256; offset <<= 1) {
      const float prev = tid >= offset ? s_tmax[tid - offset] : -INFINITY;
      __syncthreads();
      if (prev > s_tmax[tid])
        s_tmax[tid] = prev;
      __syncthreads();
    }
    const float carry = s_carry_max;
    const float before_thread = tid > 0 ? s_tmax[tid - 1] : carry;
    float before = before_thread > carry ? before_thread : carry;
#pragma unroll
    for (unsigned j = 0; j < kPerThread; ++j) {
      const unsigned idx = start + j;
      if (idx >= limit)
        continue;
      const float score = s_scores[idx];
      float factor;
      if (base + idx == begin) {
        factor = 0.0F;
      } else {
        float mprev;
        if (j == 0) {
          mprev = before;
        } else {
          const float local_prev = s_pref[idx - 1];
          mprev = local_prev > before ? local_prev : before;
        }
        if (score > mprev)
          factor = expf(mprev - score);
        else
          factor = -expf(score - mprev);
      }
      row[base + idx] = factor;
    }
    __syncthreads();
    if (tid == 0) {
      const float chunk_max = s_tmax[255];
      if (chunk_max > s_carry_max)
        s_carry_max = chunk_max;
    }
    __syncthreads();
  }
  if (tid == 0) {
    partial[(static_cast<std::size_t>(head) * splits + split) * kStateStride +
            513] = finish > begin ? s_carry_max : -INFINITY;
  }
}

template<unsigned HeadsPerBlock>
__global__ __launch_bounds__(HeadsPerBlock * 32) void LingMlaSplitValueKernel(
    const float* __restrict__ cache, const float* __restrict__ factors,
    unsigned end, unsigned n_head, unsigned stride, unsigned splits,
    float* __restrict__ partial) {
  constexpr unsigned kTile = 32;
  constexpr unsigned kKvDim = 576;
  constexpr unsigned kStateStride = 512 + 2;
  __shared__ float s_v[kTile][32];
  __shared__ float s_f[kTile][HeadsPerBlock];
  const unsigned tid = threadIdx.x;
  const unsigned warp = tid >> 5u;
  const unsigned lane = tid & 31u;
  const unsigned head = blockIdx.y * HeadsPerBlock + warp;
  const unsigned split = blockIdx.z;
  const unsigned dim_base = blockIdx.x * 32;
  if (head >= n_head)
    return;
  const unsigned begin =
      static_cast<unsigned>((static_cast<std::uint64_t>(end) * split) / splits);
  const unsigned finish = static_cast<unsigned>(
      (static_cast<std::uint64_t>(end) * (split + 1)) / splits);
  float* dst = partial +
               (static_cast<std::size_t>(head) * splits + split) * kStateStride;
  float a = 0.0F;
  float sum = 1.0F;
  const bool live = head < n_head;
  for (unsigned base = begin; base < finish; base += kTile) {
    if constexpr (HeadsPerBlock == 32) {
      const unsigned key = tid >> 5u;
      const unsigned d = tid & 31u;
      s_v[key][d] = (base + key < finish)
                        ? cache[static_cast<std::size_t>(base + key) * kKvDim +
                                dim_base + d]
                        : 0.0F;
    } else {
      for (unsigned flat = tid; flat < kTile * 32; flat += blockDim.x) {
        const unsigned key = flat >> 5u;
        const unsigned d = flat & 31u;
        s_v[key][d] =
            (base + key < finish)
                ? cache[static_cast<std::size_t>(base + key) * kKvDim +
                        dim_base + d]
                : 0.0F;
      }
    }
    for (unsigned key = lane; key < kTile; key += 32) {
      if (live && base + key < finish) {
        s_f[key][warp] =
            factors[static_cast<std::size_t>(head) * stride + base + key];
      } else if (live) {
        s_f[key][warp] = 0.0F;
      }
    }
    __syncthreads();
    if (live) {
#pragma unroll
      for (unsigned key = 0; key < kTile; ++key) {
        const unsigned at = base + key;
        if (at >= finish)
          break;
        const float v = s_v[key][lane];
        const float f = s_f[key][warp];
        if (at == begin) {
          a = v;
          sum = 1.0F;
        } else if (f > 0.0F) {
          a = a * f + v;
          sum = sum * f + 1.0F;
        } else {
          const float alpha = -f;
          a += alpha * v;
          sum += alpha;
        }
      }
    }
    __syncthreads();
  }
  dst[dim_base + lane] = a;
  // All 16 dimension blocks replay the same sum; give it a single writer.
  if (dim_base == 0 && lane == 0) {
    dst[512] = finish > begin ? sum : 0.0F;
  }
}

// One block per contiguous split; a wave owns a head. Seven 576-element
// keys fit in one four-element load per thread (1008 of 1024 threads).
// Widen once on the way to LDS, shared by all 32 heads for both QK and V.
template<LingMlaKvFormat Format, bool Batched = false>
__global__ __launch_bounds__(1024) void LingMlaFusedSplitKvKernel(
    const float* __restrict__ q_latent, const float* __restrict__ q_all,
    const void* __restrict__ cache, unsigned first_end,
    float* __restrict__ partial) {
  constexpr unsigned kTile = 7;
  constexpr unsigned kDim = 576;
  constexpr unsigned kVectors = kDim / 4;
  __shared__ __align__(16) float tile[kTile * kDim];
  const unsigned tid = threadIdx.x;
  // Flatten [query][head] for Q, partials and the unchanged ordered merge.
  // Only the causal frontier advances; every query reads the same KV base.
  const unsigned query = Batched ? blockIdx.y : 0;
  const unsigned end = first_end + query;
  const unsigned head = query * 32 + tid / 32;
  const unsigned lane = tid % 32;
  const unsigned split = blockIdx.x;
  const unsigned splits = gridDim.x;
  const auto boundary = [&](unsigned i) {
    return static_cast<unsigned>((static_cast<std::uint64_t>(end) * i) /
                                 splits);
  };
  const unsigned begin = boundary(split);
  const unsigned finish = boundary(split + 1);
  const float* ql = q_latent + head * 512 + lane;
  const float* qr = q_all + head * 192 + 128 + lane;
  float q0[8], q1[8], a0[8] = {}, a1[8] = {};
#pragma unroll
  for (unsigned w = 0; w < 8; ++w) {
    q0[w] = ql[32 * w];
    q1[w] = ql[256 + 32 * w];
  }
  const float qp0 = qr[0], qp1 = qr[32];
  float maximum = -INFINITY;
  float sum = 0.0F;
  const auto load = [&](unsigned base) {
    if (tid >= kTile * kVectors || base + tid / kVectors >= finish)
      return float4{};
    const auto index = static_cast<std::size_t>(base) * kVectors + tid;
    if constexpr (Format == LingMlaKvFormat::Fp32) {
      return static_cast<const float4*>(cache)[index];
    } else if constexpr (Format == LingMlaKvFormat::Bf16) {
      const ushort4 v = static_cast<const ushort4*>(cache)[index];
      return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.y << 16),
                         __uint_as_float(v.z << 16),
                         __uint_as_float(v.w << 16));
    } else {
      using Half4 = _Float16 __attribute__((ext_vector_type(4)));
      const auto* data = static_cast<const Half4*>(cache);
      auto offset = index;
      if constexpr (Format == LingMlaKvFormat::Fp16Latent) {
        // Each FP32 RoPE vector occupies two Half4 slots.
        const auto* row = data + (index / kVectors) * (128 + 2 * 16);
        offset = index % kVectors;
        if (offset >= 128)
          return reinterpret_cast<const float4*>(row + 128)[offset - 128];
        data = row;
      }
      const Half4 v = data[offset];
      return make_float4(v.x, v.y, v.z, v.w);
    }
  };
  float4 next = load(begin);
  for (unsigned base = begin; base < finish; base += kTile) {
    if (tid < kTile * kVectors)
      reinterpret_cast<float4*>(tile)[tid] = next;
    __syncthreads();
    // Prefetch into registers while processing the current LDS tile.
    next = load(base + kTile);
#pragma unroll
    for (unsigned i = 0; i < kTile; ++i) {
      if (base + i >= finish)
        break;
      const float* row = tile + i * kDim + lane;
      float r0[8], r1[8];
#pragma unroll
      for (unsigned w = 0; w < 8; ++w) {
        r0[w] = row[32 * w];
        r1[w] = row[256 + 32 * w];
      }
      const float score =
          MlaDot576Score(q0, q1, qp0, qp1, r0, r1, row[512], row[544]);
      if (score > maximum) {
        const float corr = expf(maximum - score);
        maximum = score;
        sum = sum * corr + 1.0F;
#pragma unroll
        for (unsigned w = 0; w < 8; ++w) {
          a0[w] = a0[w] * corr + r0[w];
          a1[w] = a1[w] * corr + r1[w];
        }
      } else {
        const float alpha = expf(score - maximum);
        sum += alpha;
#pragma unroll
        for (unsigned w = 0; w < 8; ++w) {
          a0[w] += alpha * r0[w];
          a1[w] += alpha * r1[w];
        }
      }
    }
    __syncthreads();
  }
  // Empty splits carry the neutral state (0, 0, -inf).
  float* dst =
      partial + (static_cast<std::size_t>(head) * splits + split) * 514;
#pragma unroll
  for (unsigned w = 0; w < 8; ++w) {
    dst[32 * w + lane] = a0[w];
    dst[256 + 32 * w + lane] = a1[w];
  }
  if (lane == 0) {
    dst[512] = sum;
    dst[513] = maximum;
  }
}

__global__ __launch_bounds__(256) void LingMlaSplitReduceKernel(
    const float* __restrict__ partial, float* __restrict__ out, unsigned n_head,
    unsigned splits) {
  constexpr unsigned kStateStride = 514;
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= n_head * 512)
    return;
  const unsigned head = index / 512;
  const unsigned dim = index % 512;
  float best_m = -INFINITY;
  float l = 0.0F;
  float a = 0.0F;
  for (unsigned s = 0; s < splits; ++s) {
    const float* src =
        partial + (static_cast<std::size_t>(head) * splits + s) * kStateStride;
    const float ls = src[512];
    const float ms = src[513];
    if (!(ls > 0.0F))
      continue;
    const float as = src[dim];
    if (!(l > 0.0F)) {
      best_m = ms;
      l = ls;
      a = as;
    } else if (ms > best_m) {
      const float corr = expf(best_m - ms);
      a = a * corr + as;
      l = l * corr + ls;
      best_m = ms;
    } else {
      const float alpha = expf(ms - best_m);
      a += alpha * as;
      l += alpha * ls;
    }
  }
  out[index] = l > 0.0F ? a * (1.0F / l) : 0.0F;
}

__global__ void LingMlaGateScaleKernel(const float* __restrict__ v_out,
                                       const float* __restrict__ gate_logits,
                                       float* __restrict__ out,
                                       std::uint32_t n_head,
                                       std::uint32_t v_head) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_head * v_head) {
    out[i] = v_out[i] * SigmoidF(gate_logits[i / v_head]);
  }
}

__global__ void LingSwiGluClampKernel(const float* __restrict__ gate,
                                      const float* __restrict__ up,
                                      float* __restrict__ out, std::uint32_t n,
                                      float limit) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  float g = SiLUF(gate[i]);
  float u = up[i];
  if (limit > 1e-6F) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
  }
  out[i] = g * u;
}

__global__ void LingVaxpyKernel(float* __restrict__ y,
                                const float* __restrict__ x, float scale,
                                std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    y[i] += scale * x[i];
  }
}

// Match the one-row-per-wave K-quant LaunchGEMV dispatch. GGUF experts
// are contiguous stacks of rows; only the row base depends on the route.
template<GgmlType Type>
__global__ void LingExpertGemvKernel(const void* matrix, const float* input,
                                     const std::uint32_t* indices,
                                     std::size_t rows, std::size_t cols,
                                     std::size_t input_stride,
                                     std::uint32_t routes, float* output) {
  const std::size_t row = blockIdx.x * 4 + threadIdx.x / 32;
  if (row >= rows) {
    return;
  }
  const std::size_t token = blockIdx.y / routes;
  const std::size_t route = blockIdx.y - token * routes;
  const unsigned lane = threadIdx.x % 32;
  const std::size_t in_off = input_stride == 0
                                 ? token * cols
                                 : (token * routes + route) * input_stride;
  const float dot = ::gufo::hip::QuantWarpBlockDot(
      Type, matrix, indices[token * routes + route] * rows + row,
      input + in_off, cols, lane, 0, 1);
  if (lane == 0) {
    output[(token * routes + route) * rows + row] = dot;
  }
}

template<GgmlType GateType, GgmlType UpType>
__global__ void LingExpertGateUpSwiGluKernel(
    const void* gate_matrix, const void* up_matrix, const float* input,
    const std::uint32_t* indices, std::size_t rows, std::size_t cols,
    std::uint32_t routes, float* output, float limit) {
  const std::size_t row = blockIdx.x * 4 + threadIdx.x / 32;
  if (row >= rows) {
    return;
  }
  const std::size_t token = blockIdx.y / routes;
  const std::size_t route = blockIdx.y - token * routes;
  const unsigned lane = threadIdx.x % 32;
  const std::uint32_t expert = indices[token * routes + route];
  const float* x = input + token * cols;
  const std::size_t weight_row = static_cast<std::size_t>(expert) * rows + row;
  float g = 0.0F, u = 0.0F;
  if constexpr (GateType == GgmlType::kQ4_K && UpType == GateType) {
    // Decode both planes against the same activation slice and affine sum.
    // Keep QuantWarpSub16Dot's sub-block and reduction order for both dots.
    const auto offset =
        weight_row * (cols / 256 * ::gufo::hip::QuantBlockBytes(GateType));
    const auto* gate = static_cast<const char*>(gate_matrix) + offset;
    const auto* up = static_cast<const char*>(up_matrix) + offset;
    for (unsigned sb = lane; sb < cols / 16; sb += 32) {
      ::gufo::hip::QuantSub16 a, b;
      ::gufo::hip::DecodeQuantSub16(GateType, gate, sb, a);
      ::gufo::hip::DecodeQuantSub16(UpType, up, sb, b);
      float ga = 0, ub = 0, sum = 0;
#pragma unroll
      for (unsigned i = 0; i < 16; ++i) {
        const float v = x[sb * 16 + i];
        ga += a.q[i] * v;
        ub += b.q[i] * v;
        sum += v;
      }
      g += a.scale * ga - a.offset * sum;
      u += b.scale * ub - b.offset * sum;
    }
    for (int off = 16; off; off >>= 1) {
      g += __shfl_xor(g, off);
      u += __shfl_xor(u, off);
    }
  } else {
    g = ::gufo::hip::QuantWarpBlockDot(GateType, gate_matrix, weight_row, x,
                                       cols, lane, 0, 1);
    u = ::gufo::hip::QuantWarpBlockDot(UpType, up_matrix, weight_row, x, cols,
                                       lane, 0, 1);
  }
  if (lane == 0) {
    float gv = g * SigmoidF(g);
    float uv = u;
    if (limit > 1e-6F) {
      gv = fminf(gv, limit);
      uv = fminf(fmaxf(u, -limit), limit);
    }
    output[(token * routes + route) * rows + row] = gv * uv;
  }
}

__global__ void LingExpertSumKernel(const float* rows, const float* weights,
                                    std::uint32_t routes, std::uint32_t hidden,
                                    float* out) {
  const std::uint32_t token = blockIdx.y;
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < hidden) {
    const float* my_rows =
        rows + static_cast<std::size_t>(token) * routes * hidden;
    const float* my_w = weights + static_cast<std::size_t>(token) * routes;
    // Same sequence of FP32 VAXPYs, not a parallel reduction over routes.
    float sum = 0.0F;
    for (unsigned j = 0; j < routes; ++j) {
      sum += my_w[j] * my_rows[static_cast<std::size_t>(j) * hidden + i];
    }
    out[static_cast<std::size_t>(token) * hidden + i] = sum;
  }
}

__global__ void LingMoeRouteKernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    std::uint32_t n_expert, std::uint32_t n_group, std::uint32_t n_group_used,
    std::uint32_t n_expert_used, float scale,
    std::uint32_t* __restrict__ out_indices, float* __restrict__ out_weights) {
  __shared__ float s_probs[1024];
  __shared__ float s_sel[1024];
  __shared__ unsigned char s_kept[128];
  __shared__ float group_score[128];
  __shared__ int s_idx[32];
  __shared__ float s_raw[32];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t token = blockIdx.x;
  const float* __restrict__ my_logits =
      logits + static_cast<std::size_t>(token) * n_expert;
  std::uint32_t* __restrict__ my_indices =
      out_indices + static_cast<std::size_t>(token) * n_expert_used;
  float* __restrict__ my_weights =
      out_weights + static_cast<std::size_t>(token) * n_expert_used;
  for (std::uint32_t e = tid; e < n_expert; e += blockDim.x) {
    const float p = SigmoidF(my_logits[e]);
    s_probs[e] = p;
    s_sel[e] = p + bias[e];
  }
  __syncthreads();
  const std::uint32_t per = n_expert / n_group;
  // Independent groups, retaining the original two-max scan within each.
  for (std::uint32_t g = tid; g < n_group; g += blockDim.x) {
    float first = -std::numeric_limits<float>::infinity();
    float second = -std::numeric_limits<float>::infinity();
    for (std::uint32_t i = 0; i < per; ++i) {
      const float v = s_sel[g * per + i];
      if (v > first) {
        second = first;
        first = v;
      } else if (v > second) {
        second = v;
      }
    }
    group_score[g] = first + second;
    s_kept[g] = 0;
  }
  __syncthreads();
  if (tid == 0) {
    for (std::uint32_t j = 0; j < n_group_used; ++j) {
      int best = -1;
      for (std::uint32_t g = 0; g < n_group; ++g) {
        if (s_kept[g]) {
          continue;
        }
        if (best < 0 || group_score[g] > group_score[best]) {
          best = static_cast<int>(g);
        }
      }
      s_kept[best] = 1;
    }
  }
  __syncthreads();
  // One wave owns the whole route. Bit i in lane l names expert 32*i+l
  // (at most 1024 experts). Never mask by changing a selection score.
  std::uint32_t eligible = 0;
  for (std::uint32_t e = tid; e < n_expert; e += 32) {
    if (s_kept[e / per]) {
      eligible |= 1u << (e / 32);
    }
  }
  for (std::uint32_t j = 0; j < n_expert_used; ++j) {
    int best = 1024;
    float score = -std::numeric_limits<float>::infinity();
    for (auto bits = eligible; bits; bits &= bits - 1) {
      const int e = __builtin_ctz(bits) * 32 + tid;
      if (best == 1024 || s_sel[e] > score) {
        best = e;
        score = s_sel[e];
      }
    }
    // Match the ascending serial scan on ties, including across lanes.
    for (int offset = 16; offset; offset >>= 1) {
      const float other = __shfl_xor(score, offset, 32);
      const int index = __shfl_xor(best, offset, 32);
      if (other > score || (other == score && index < best)) {
        score = other;
        best = index;
      }
    }
    if (tid == static_cast<std::uint32_t>(best) % 32) {
      eligible &= ~(1u << (best / 32));
    }
    if (tid == 0) {
      s_idx[j] = best;
      s_raw[j] = s_probs[best];
    }
  }
  if (tid == 0) {
    float sum = 0.0F;
    for (std::uint32_t j = 0; j < n_expert_used; ++j) {
      sum += s_raw[j];
    }
    sum = fmaxf(sum, 6.103515625e-5F);
    for (std::uint32_t j = 0; j < n_expert_used; ++j) {
      my_indices[j] = static_cast<std::uint32_t>(s_idx[j]);
      my_weights[j] = s_raw[j] / sum * scale;
    }
  }
}

__global__ __launch_bounds__(32) void LingMoeRouteForcedWeightsKernel(
    const float* __restrict__ logits,
    const std::uint32_t* __restrict__ forced_indices, std::uint32_t n_expert,
    std::uint32_t n_expert_used, float scale, float* __restrict__ out_weights) {
  __shared__ float s_raw[32];
  const std::uint32_t lane = threadIdx.x;
  const std::uint32_t token = blockIdx.x;
  const float* __restrict__ my_logits =
      logits + static_cast<std::size_t>(token) * n_expert;
  const std::uint32_t* __restrict__ my_indices =
      forced_indices + static_cast<std::size_t>(token) * n_expert_used;
  float* __restrict__ my_weights =
      out_weights + static_cast<std::size_t>(token) * n_expert_used;
  if (lane < n_expert_used) {
    s_raw[lane] = SigmoidF(my_logits[my_indices[lane]]);
  }
  __syncthreads();
  if (lane == 0) {
    float sum = 0.0F;
    for (std::uint32_t j = 0; j < n_expert_used; ++j) {
      sum += s_raw[j];
    }
    sum = fmaxf(sum, 6.103515625e-5F);
    for (std::uint32_t j = 0; j < n_expert_used; ++j) {
      my_weights[j] = s_raw[j] / sum * scale;
    }
  }
}

}  // namespace

void LaunchLingConvSiLU(const float* raw_q, const float* raw_k,
                        const float* raw_v, const float* conv_q,
                        const float* conv_k, const float* conv_v,
                        float* history, float* q_out, float* k_out,
                        float* v_out, std::uint32_t inner, std::uint32_t d_conv,
                        hipStream_t stream, std::uint32_t batch) {
  constexpr std::uint32_t kBlock = 256;
  const std::uint32_t grid = (inner + kBlock - 1) / kBlock;
  if (batch == 1) {
    LingConvSiLUKernel<<<grid, kBlock, 0, stream>>>(
        raw_q, raw_k, raw_v, conv_q, conv_k, conv_v, history, q_out, k_out,
        v_out, inner, d_conv);
  } else {
    const std::uint64_t total = static_cast<std::uint64_t>(batch) * inner;
    const dim3 batch_grid(static_cast<unsigned>((total + kBlock - 1) / kBlock));
    LingConvSiLUBatchKernel<<<batch_grid, kBlock, 0, stream>>>(
        raw_q, raw_k, raw_v, conv_q, conv_k, conv_v, history, q_out, k_out,
        v_out, inner, d_conv, batch);
    LingConvStateUpdateKernel<<<dim3(grid, 3), kBlock, 0, stream>>>(
        raw_q, raw_k, raw_v, history, inner, d_conv, batch);
  }
}

void LaunchLingKdaRecurrence(const float* q, const float* k, const float* v,
                             const float* f_raw, const float* dt,
                             const float* ssm_a, const float* beta_logits,
                             float* state, float* out, std::uint32_t n_head,
                             std::uint32_t head_dim, float gate_lower_bound,
                             float eps, hipStream_t stream,
                             std::uint32_t batch) {
  if (batch == 1) {
    LingKdaRecurrenceKernel<<<n_head, 1024, 0, stream>>>(
        q, k, v, f_raw, dt, ssm_a, beta_logits, state, out, n_head, head_dim,
        gate_lower_bound, eps);
  } else {
    LingKdaRecurrenceBatchKernel<<<n_head, 1024, 0, stream>>>(
        q, k, v, f_raw, dt, ssm_a, beta_logits, state, out, n_head, head_dim,
        gate_lower_bound, eps, batch);
  }
}

void LaunchLingGateMul(const float* o, const float* gate, float* out,
                       std::uint32_t n, hipStream_t stream) {
  constexpr std::uint32_t kBlock = 256;
  LingGateMulKernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream>>>(o, gate,
                                                                      out, n);
}

void LaunchLingNormGateMul(const float* x, const float* weight,
                           const float* gate, float* out, std::uint32_t heads,
                           std::uint32_t head_dim, float eps,
                           hipStream_t stream) {
  if (heads == 0 || head_dim == 0)
    return;
  LingNormGateMulKernel<<<heads, 256, 0, stream>>>(x, weight, gate, out,
                                                   head_dim, eps);
}

void LaunchLingRope(const float* cos, const float* sin, float* q_all,
                    float* k_pe, std::uint32_t n_head,
                    std::uint32_t qk_head_dim, std::uint32_t qk_nope_dim,
                    std::uint32_t rope_dim, bool mrope, std::uint32_t kv_dim,
                    std::uint32_t rows, hipStream_t stream) {
  const std::uint32_t pairs = rope_dim / 2;
  LingRopeKernel<<<dim3(n_head + 1, rows), pairs, 0, stream>>>(
      cos, sin, q_all, k_pe, n_head, qk_head_dim, qk_nope_dim, rope_dim, mrope,
      kv_dim);
}

void LaunchLingRopeKv(const float* cos, const float* sin, float* k_pe,
                      std::uint32_t qk_nope_dim, std::uint32_t rope_dim,
                      bool mrope, std::uint32_t kv_dim, std::uint32_t rows,
                      hipStream_t stream) {
  const std::uint32_t pairs = rope_dim / 2;
  LingRopeKernel<<<dim3(1, rows), pairs, 0, stream>>>(
      cos, sin, nullptr, k_pe, 0, qk_nope_dim + rope_dim, qk_nope_dim, rope_dim,
      mrope, kv_dim);
}

void LaunchLingKvWrite(float* cache_row, const float* kv_norm,
                       const float* k_pe, std::uint32_t kv_rank,
                       std::uint32_t rope_dim, std::uint32_t rows,
                       hipStream_t stream) {
  const std::uint32_t kv_dim = kv_rank + rope_dim;
  LingKvWriteKernel<<<dim3((kv_dim + 255) / 256, rows), 256, 0, stream>>>(
      cache_row, kv_norm, k_pe, kv_dim, kv_rank);
}

void LaunchLingMlaAttentionVariant(
    const float* q_latent, const float* q_pe_all, std::uint32_t qk_head_dim,
    std::uint32_t qk_nope_dim, std::uint32_t rope_dim, const float* kv_cache,
    std::uint32_t pos, std::uint32_t kv_rank, std::uint32_t n_head,
    float* ctx_out, std::uint32_t rows, int variant, hipStream_t stream) {
  if (kv_rank == 512 && rope_dim == 64 && qk_nope_dim == 128 &&
      qk_head_dim == 192) {
    const auto grouped = [&]<unsigned Heads, unsigned RowsPerWarp>() {
      const dim3 grid(n_head / Heads, (rows + RowsPerWarp - 1) / RowsPerWarp);
      LingMlaHeadGroupedKernel<Heads, RowsPerWarp>
          <<<grid, Heads * 32, 0, stream>>>(q_latent, q_pe_all, kv_cache, pos,
                                            rows, ctx_out);
    };
    if (variant != 0 && n_head % 4 == 0) {
      if (rows == 1) {
        switch (variant) {
          case 1:
            grouped.template operator()<4, 1>();
            return;
          case 2:
            grouped.template operator()<8, 1>();
            return;
          case 3:
            grouped.template operator()<2, 1>();
            return;
          case 4:
            grouped.template operator()<16, 1>();
            return;
          case 8:
            if (n_head % 32 == 0) {
              grouped.template operator()<32, 1>();
              return;
            }
            break;
          default:
            break;
        }
      } else {
        switch (variant) {
          case 1:
            grouped.template operator()<8, 2>();
            return;
          case 2:
            grouped.template operator()<8, 4>();
            return;
          case 3:
            grouped.template operator()<4, 2>();
            return;
          case 4:
            grouped.template operator()<16, 2>();
            return;
          case 7:
            if (n_head % 16 == 0) {
              grouped.template operator()<16, 4>();
              return;
            }
            break;
          case 8:
            if (n_head % 32 == 0) {
              grouped.template operator()<32, 1>();
              return;
            }
            break;
          case 9:
            if (n_head % 16 == 0) {
              grouped.template operator()<16, 1>();
              return;
            }
            break;
          case 10:
            if (n_head % 8 == 0) {
              grouped.template operator()<8, 1>();
              return;
            }
            break;
          case 11:
            if (n_head % 4 == 0) {
              grouped.template operator()<4, 1>();
              return;
            }
            break;
          case 12:
            if (n_head % 32 == 0) {
              grouped.template operator()<32, 2>();
              return;
            }
            break;
          default:
            break;
        }
      }
    }
    // All standard MLA shapes share the head-grouped kernel so every path
    // computes the same per-row reduction and arithmetic.
    if (n_head % 32 == 0) {
      grouped.template operator()<32, 1>();
    } else if (n_head % 16 == 0) {
      grouped.template operator()<16, 1>();
    } else {
      grouped.template operator()<8, 1>();
    }
    return;
  }
  LingMlaAttentionKernel<<<dim3(n_head, rows), 256, 0, stream>>>(
      q_latent, q_pe_all, qk_head_dim, qk_nope_dim, rope_dim, kv_cache, pos,
      kv_rank, ctx_out);
}

void LaunchLingMlaTwoPhase(const float* q_latent, const float* q_pe_all,
                           const float* cache, std::uint32_t pos,
                           std::uint32_t n_head, float* out, float* scores,
                           float* inv_sum, std::uint32_t score_stride,
                           std::uint32_t value_heads, hipStream_t stream) {
  if (n_head == 0 || scores == nullptr || inv_sum == nullptr || out == nullptr)
    return;
  if (score_stride < pos + 1)
    throw std::invalid_argument("Ling MLA score stride is smaller than end");
  const unsigned end = pos + 1;
  const unsigned tiles = (end + 7) / 8;
  LingMlaScoreKernel<<<tiles, 1024, 0, stream>>>(q_latent, q_pe_all, cache, end,
                                                 n_head, score_stride, scores);
  LingMlaSoftmaxKernel<<<n_head, 256, 0, stream>>>(scores, inv_sum, n_head, end,
                                                   score_stride);
  if (value_heads == 16 && n_head % 16 == 0) {
    LingMlaValueKernel<16><<<dim3(16, n_head / 16), 16 * 32, 0, stream>>>(
        cache, scores, inv_sum, end, n_head, score_stride, out);
  } else if (value_heads == 8 && n_head % 8 == 0) {
    LingMlaValueKernel<8><<<dim3(16, n_head / 8), 8 * 32, 0, stream>>>(
        cache, scores, inv_sum, end, n_head, score_stride, out);
  } else if (value_heads == 4 && n_head % 4 == 0) {
    LingMlaValueKernel<4><<<dim3(16, n_head / 4), 4 * 32, 0, stream>>>(
        cache, scores, inv_sum, end, n_head, score_stride, out);
  } else {
    LingMlaValueKernel<32>
        <<<dim3(16, (n_head + 31) / 32), 32 * 32, 0, stream>>>(
            cache, scores, inv_sum, end, n_head, score_stride, out);
  }
}

void LaunchLingMlaTwoPhaseSplitKv(const float* q_latent, const float* q_pe_all,
                                  const float* cache, std::uint32_t pos,
                                  std::uint32_t n_head, float* out,
                                  float* scores, float* inv_sum,
                                  std::uint32_t score_stride, float* scratch,
                                  std::uint32_t split_count,
                                  hipStream_t stream) {
  if (n_head == 0 || scores == nullptr || inv_sum == nullptr ||
      out == nullptr || scratch == nullptr)
    return;
  if (split_count <= 1) {
    LaunchLingMlaTwoPhase(q_latent, q_pe_all, cache, pos, n_head, out, scores,
                          inv_sum, score_stride, 32, stream);
    return;
  }
  if (score_stride < pos + 1)
    throw std::invalid_argument("Ling MLA score stride is smaller than end");
  const unsigned end = pos + 1;
  const unsigned tiles = (end + 7) / 8;
  LingMlaScoreKernel<<<tiles, 1024, 0, stream>>>(q_latent, q_pe_all, cache, end,
                                                 n_head, score_stride, scores);
  LingMlaSplitSoftmaxKernel<<<dim3(n_head, split_count), 256, 0, stream>>>(
      scores, scratch, n_head, end, score_stride, split_count);
  LingMlaSplitValueKernel<32>
      <<<dim3(16, (n_head + 31) / 32, split_count), 1024, 0, stream>>>(
          cache, scores, end, n_head, score_stride, split_count, scratch);
  const unsigned total = n_head * 512;
  LingMlaSplitReduceKernel<<<(total + 255) / 256, 256, 0, stream>>>(
      scratch, out, n_head, split_count);
}

void LaunchLingMlaFusedSplitKv(const float* q_latent, const float* q_pe_all,
                               const float* cache, std::uint32_t pos,
                               float* out, float* scratch,
                               std::uint32_t split_count, hipStream_t stream) {
  LaunchLingMlaFusedSplitKvBench(q_latent, q_pe_all, cache,
                                 LingMlaKvFormat::Fp32, pos, out, scratch,
                                 split_count, stream);
}

void LaunchLingMlaFusedSplitKvRows(const float* q_latent, const float* q_all,
                                   const float* cache, unsigned pos, float* ctx,
                                   float* scratch, unsigned splits,
                                   unsigned rows) {
  if (rows == 0 || rows > 64)
    throw std::invalid_argument("Ling fused split-KV requires 1..64 rows");
  if (splits == 0 || scratch == nullptr)
    throw std::invalid_argument("Ling fused split-KV requires split scratch");
  constexpr unsigned kHeads = 32;
  LingMlaFusedSplitKvKernel<LingMlaKvFormat::Fp32, true>
      <<<dim3(splits, rows), kHeads * 32>>>(q_latent, q_all, cache, pos + 1,
                                            scratch);
  const unsigned heads = rows * kHeads;
  LingMlaSplitReduceKernel<<<heads * 512 / 256, 256>>>(scratch, ctx, heads,
                                                       splits);
}

void LaunchLingMlaFusedSplitKvBench(const float* q_latent,
                                    const float* q_pe_all, const void* cache,
                                    LingMlaKvFormat format, std::uint32_t pos,
                                    float* out, float* scratch,
                                    std::uint32_t split_count,
                                    hipStream_t stream) {
  if (split_count == 0 || scratch == nullptr)
    throw std::invalid_argument("Ling fused split-KV requires split scratch");
  constexpr unsigned kHeads = 32;
  const auto launch = [&]<LingMlaKvFormat F>() {
    LingMlaFusedSplitKvKernel<F><<<split_count, kHeads * 32, 0, stream>>>(
        q_latent, q_pe_all, cache, pos + 1, scratch);
  };
  switch (format) {
    case LingMlaKvFormat::Fp32:
      launch.operator()<LingMlaKvFormat::Fp32>();
      break;
    case LingMlaKvFormat::Fp16Latent:
      launch.operator()<LingMlaKvFormat::Fp16Latent>();
      break;
    case LingMlaKvFormat::Fp16:
      launch.operator()<LingMlaKvFormat::Fp16>();
      break;
    case LingMlaKvFormat::Bf16:
      launch.operator()<LingMlaKvFormat::Bf16>();
      break;
    default:
      throw std::invalid_argument("Unknown Ling MLA KV format");
  }
  LingMlaSplitReduceKernel<<<kHeads * 512 / 256, 256, 0, stream>>>(
      scratch, out, kHeads, split_count);
}

void LaunchLingMlaAttention(const float* q_latent, const float* q_pe_all,
                            std::uint32_t qk_head_dim,
                            std::uint32_t qk_nope_dim, std::uint32_t rope_dim,
                            const float* kv_cache, std::uint32_t pos,
                            std::uint32_t kv_rank, std::uint32_t n_head,
                            float* ctx_out, std::uint32_t rows,
                            hipStream_t stream) {
  // Small row groups use more head blocks for occupancy; wider groups keep
  // RowsPerWarp=4 to reuse each staged KV row across query rows.
  const int variant = rows == 1 ? 0 : rows <= 8 ? 9 : rows <= 32 ? 8 : 2;
  LaunchLingMlaAttentionVariant(q_latent, q_pe_all, qk_head_dim, qk_nope_dim,
                                rope_dim, kv_cache, pos, kv_rank, n_head,
                                ctx_out, rows, variant, stream);
}

void LaunchLingMlaGateScale(const float* v_out, const float* gate_logits,
                            float* out, std::uint32_t n_head,
                            std::uint32_t v_head, hipStream_t stream) {
  const std::uint32_t n = n_head * v_head;
  LingMlaGateScaleKernel<<<(n + 255) / 256, 256, 0, stream>>>(
      v_out, gate_logits, out, n_head, v_head);
}

void LaunchLingSwiGluClamp(const float* gate, const float* up, float* out,
                           std::uint32_t n, float limit, hipStream_t stream) {
  LingSwiGluClampKernel<<<(n + 255) / 256, 256, 0, stream>>>(gate, up, out, n,
                                                             limit);
}

void LaunchLingVaxpy(float* y, const float* x, float scale, std::uint32_t n,
                     hipStream_t stream) {
  LingVaxpyKernel<<<(n + 255) / 256, 256, 0, stream>>>(y, x, scale, n);
}

void LaunchLingExpertGemv(const LingTensor& matrix, const float* input,
                          const std::uint32_t* indices, std::uint32_t routes,
                          bool shared_input, float* output, hipStream_t stream,
                          std::uint32_t batch) {
  if (batch == 0) {
    return;
  }
  const auto launch = [&]<GgmlType Type>() {
    const dim3 grid((matrix.ne[1] + 3) / 4,
                    static_cast<unsigned>(routes) * batch);
    LingExpertGemvKernel<Type><<<grid, 128, 0, stream>>>(
        matrix.data, input, indices, matrix.ne[1], matrix.ne[0],
        shared_input ? 0 : matrix.ne[0], routes, output);
  };
  if (matrix.type == GgmlType::kQ4_K) {
    launch.template operator()<GgmlType::kQ4_K>();
  } else if (matrix.type == GgmlType::kQ6_K) {
    launch.template operator()<GgmlType::kQ6_K>();
  } else {
    throw std::invalid_argument("Ling MoE: unsupported grouped GEMV type");
  }
}

bool LaunchLingExpertGateUpSwiGlu(const LingTensor& gate, const LingTensor& up,
                                  const float* input,
                                  const std::uint32_t* indices,
                                  std::uint32_t routes, std::uint32_t n_ff,
                                  std::uint32_t hidden, float* output,
                                  float limit, std::uint32_t batch,
                                  hipStream_t stream) {
  const auto supported = [](GgmlType t) {
    return t == GgmlType::kQ4_K || t == GgmlType::kQ6_K;
  };
  if (batch == 0 || routes == 0 || n_ff == 0 || hidden == 0 ||
      !supported(gate.type) || !supported(up.type) || input == nullptr) {
    return false;
  }
  const dim3 grid((n_ff + 3) / 4, routes * batch);
  const auto launch = [&]<GgmlType GateType, GgmlType UpType>() {
    LingExpertGateUpSwiGluKernel<GateType, UpType>
        <<<grid, 128, 0, stream>>>(gate.data, up.data, input, indices, n_ff,
                                   hidden, routes, output, limit);
  };
  if (gate.type == GgmlType::kQ4_K && up.type == GgmlType::kQ4_K) {
    launch.template operator()<GgmlType::kQ4_K, GgmlType::kQ4_K>();
  } else if (gate.type == GgmlType::kQ6_K && up.type == GgmlType::kQ6_K) {
    launch.template operator()<GgmlType::kQ6_K, GgmlType::kQ6_K>();
  } else if (gate.type == GgmlType::kQ4_K && up.type == GgmlType::kQ6_K) {
    launch.template operator()<GgmlType::kQ4_K, GgmlType::kQ6_K>();
  } else if (gate.type == GgmlType::kQ6_K && up.type == GgmlType::kQ4_K) {
    launch.template operator()<GgmlType::kQ6_K, GgmlType::kQ4_K>();
  } else {
    return false;
  }
  return true;
}

void LaunchLingExpertSum(const float* rows, const float* weights,
                         std::uint32_t routes, std::uint32_t hidden, float* out,
                         hipStream_t stream, std::uint32_t batch) {
  if (batch == 0) {
    return;
  }
  const dim3 grid((hidden + 255) / 256, batch);
  LingExpertSumKernel<<<grid, 256, 0, stream>>>(rows, weights, routes, hidden,
                                                out);
}

void LaunchLingMoeRoute(const float* logits, const float* bias,
                        std::uint32_t n_expert, std::uint32_t n_group,
                        std::uint32_t n_group_used, std::uint32_t n_expert_used,
                        float scale, std::uint32_t* out_indices,
                        float* out_weights, hipStream_t stream,
                        std::uint32_t batch) {
  if (n_expert > 1024 || n_group == 0 || n_group > 128 ||
      n_expert % n_group != 0 || n_group_used > n_group || n_expert_used == 0 ||
      n_expert_used > 32 ||
      n_expert_used > n_group_used * (n_expert / n_group) || batch == 0) {
    throw std::invalid_argument("Ling MoE: invalid grouped route dimensions");
  }
  LingMoeRouteKernel<<<batch, 32, 0, stream>>>(logits, bias, n_expert, n_group,
                                               n_group_used, n_expert_used,
                                               scale, out_indices, out_weights);
}

void LaunchLingMoeRouteForcedWeights(const float* logits,
                                     const std::uint32_t* forced_indices,
                                     std::uint32_t n_expert,
                                     std::uint32_t n_expert_used, float scale,
                                     float* out_weights, hipStream_t stream,
                                     std::uint32_t batch) {
  if (batch == 0 || n_expert_used == 0 || n_expert_used > 32 || n_expert == 0) {
    throw std::invalid_argument("Ling MoE forced weights: invalid dimensions");
  }
  LingMoeRouteForcedWeightsKernel<<<batch, 32, 0, stream>>>(
      logits, forced_indices, n_expert, n_expert_used, scale, out_weights);
}

}  // namespace gufo::models::ling32_air::hip
#endif
