#pragma once

#include <cstdint>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/models/ling32_air/ling_tensor.hpp"

namespace gufo::models::ling32_air::hip {

/// Route slots per expert tile. Empty slots use the total route count as
/// sentinel. The plan is shared by gate, up and down.
inline constexpr unsigned kExpertTile = 8;
inline constexpr unsigned kMaxPlanExperts = 512;
inline constexpr unsigned kMaxChunkRows = 4096;
inline constexpr unsigned kMaxRoutes = kMaxChunkRows * 8;
inline constexpr unsigned kLdsRoutes = 8192;
inline constexpr unsigned kRoutesPerShard = 1024;

/// One device histogram per shard, reused for offsets by the scatter pass.
/// Narrow and wide planners on the same stream can share this allocation.
[[nodiscard]] constexpr unsigned LingExpertPlanScratchWords(unsigned count,
                                                            unsigned experts) {
  return count <= kLdsRoutes
             ? 0
             : ((count + kRoutesPerShard - 1) / kRoutesPerShard) * experts;
}

/// Upper bound on compacted expert tile groups for `count` routes over
/// `experts` experts (each expert needs at most `tile - 1` padding slots).
[[nodiscard]] constexpr unsigned LingExpertPlanGroups(
    unsigned count, unsigned experts, unsigned tile = kExpertTile) {
  if (experts == 0 || count <= experts)
    return count;
  return (count + (tile - 1) * experts) / tile;
}

/// Internal large-batch path shared by exact, WMMA and split Gate/Up plans.
void PlanLingExpertShards(const unsigned* indices, unsigned count,
                          unsigned experts, unsigned* scratch, unsigned tile,
                          unsigned* plan, unsigned* cold_plan = nullptr,
                          unsigned min_hot = 1);

/// `scratch` needs LingExpertPlanScratchWords(count, experts) unsigneds.
void PlanLingExperts(const unsigned* indices, unsigned count, unsigned* plan,
                     unsigned experts = kMaxPlanExperts,
                     unsigned* scratch = nullptr);
void LaunchLingTiledExperts(const LingTensor& matrix, const float* x, float* y,
                            const unsigned* indices, const unsigned* plan,
                            unsigned count, unsigned input_divisor,
                            unsigned experts = kMaxPlanExperts);
void LaunchLingTiledExpertsGateUp(const LingTensor& gate, const LingTensor& up,
                                  const float* x, float* y_act,
                                  const unsigned* indices, const unsigned* plan,
                                  unsigned count, unsigned input_divisor,
                                  float limit,
                                  unsigned experts = kMaxPlanExperts);

/// Fused exact single-row projections over several matrices sharing `x`.
/// Each matrix descriptor owns `[rows][in_dim]` Q4_K/Q6_K weights and writes
/// `[rows]` contiguous outputs. Preserves LaunchGEMV's one-warp-per-row
/// QuantWarpBlockDot order. Returns false when a format is unsupported.
struct LingFusedGemvMatrix {
  const void* data;
  GgmlType type;
  float* out;
  std::uint32_t rows;
};
bool LaunchLingFusedGemv(const LingFusedGemvMatrix* matrices,
                         std::uint32_t count, const float* x,
                         std::uint32_t in_dim);

/// Fused exact single-row gate/up GEMV plus SwiGLU clamp into `out[rows]`.
/// Returns false when either weight format is unsupported.
bool LaunchLingFusedSwiGluGemv(const LingTensor& gate, const LingTensor& up,
                               const float* x, float* out, std::uint32_t in_dim,
                               std::uint32_t out_dim, float limit);

/// Isolated dense exact-projection template sweep (benchmark tool only).
bool LaunchLingExactSweep(int variant, GgmlType type, const void* w,
                          const float* x, float* y, std::uint32_t m,
                          std::uint32_t k);

/// Isolated grouped-expert Rows sweep (benchmark tool only).
bool LaunchLingTiledExpertsSweep(int variant, const LingTensor& matrix,
                                 const float* x, float* y,
                                 const unsigned* indices, const unsigned* plan,
                                 unsigned count, unsigned input_divisor,
                                 unsigned experts);
bool LaunchLingTiledExpertsGateUpSweep(int variant, const LingTensor& gate,
                                       const LingTensor& up, const float* x,
                                       float* y_act, const unsigned* indices,
                                       const unsigned* plan, unsigned count,
                                       unsigned input_divisor, float limit,
                                       unsigned experts);

/// Batched projection `y[b, o] = sum_k matrix[o, k] * x[b, k]` for one shared
/// `[out_dim, in_dim]` weight matrix applied to every batch row. `x` is
/// `[batch, in_dim]` and `y` is `[batch, out_dim]`, both row-contiguous.
/// Q4_K and Q6_K use the scalar packed dot across a grid of token rows;
/// F32 router rows use the scalar block reduction; other formats keep GEMV.
void LaunchLingProjection(const LingTensor& matrix, const float* x, float* y,
                          std::uint32_t batch, std::uint32_t in_dim,
                          std::uint32_t out_dim);

/// Grouped per-head GEMV for MLA `k_b`/`v_b`: `y[b, h, o] = sum_k
/// matrix[h, o, k] * x[b, h, k]`. `matrix` is `[heads][out_dim][in_dim]`
/// (one slice per head); `x` is `[batch, heads, input_stride]` where only the
/// first `in_dim` elements of each head stride are read; `y` is
/// `[batch, heads, out_dim]`, row-contiguous. Groups widened F32 heads.
void LaunchLingHeads(const LingTensor& matrix, const float* x, float* y,
                     std::uint32_t batch, std::uint32_t heads,
                     std::uint32_t in_dim, std::uint32_t out_dim,
                     std::uint32_t input_stride);

/// Strided RMSNorm: for each of `batch` rows, normalizes `x[b*stride ..]`
/// over `dim` elements with the shared `weight[dim]` and writes the result to
/// `y[b*dim ..]`. The per-row sum tree and `rsqrtf(mean_sq + eps)` match the
/// scalar LaunchRMSNorm arithmetic exactly.
void LaunchLingNorm(const float* x, const float* weight, float* y,
                    std::uint32_t batch, std::uint32_t dim, float eps,
                    std::uint32_t stride);

/// Deterministic greedy argmax over `rows` contiguous logits rows of `vocab`
/// floats: strictly-greater selection (lowest id wins ties), matching the
/// host Argmax loop. A NaN first logit keeps id 0 as the host loop does.
void LaunchLingArgmax(const float* logits, std::uint32_t rows,
                      std::uint32_t vocab, std::uint32_t* out_ids,
                      hipStream_t stream = nullptr);

/// out[row] = concat(a[row], b[row]) with rows of dim two; used by the
/// batched MTP catch-up projection input.
void LaunchLingConcat2(const float* a, const float* b, float* out,
                       std::uint32_t rows, std::uint32_t dim);

}  // namespace gufo::models::ling32_air::hip
#endif
