#pragma once

#include <cstdint>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/models/ling32_air/kernels/ling_batch.hpp"

namespace gufo::models::ling32_air::hip {

/// Grouped expert plan for the WMMA down projection. WMMA consumes token
/// tiles of 16, so planning groups of 16 routes per expert avoids the 8-slot
/// plan's duplicated weight reads for experts with more than eight routes.
inline constexpr unsigned kExpertTileWide = 16;
inline constexpr unsigned kMaxWideExperts = kMaxPlanExperts;

[[nodiscard]] constexpr unsigned LingExpertPlanGroupsWide(unsigned count,
                                                          unsigned experts) {
  return LingExpertPlanGroups(count, experts, kExpertTileWide);
}

/// Expert-grouping plan with 16 route slots per row. Empty slots and scratch
/// requirements match PlanLingExperts.
void PlanLingExpertsWide(const unsigned* indices, unsigned count,
                         unsigned* plan, unsigned experts = kMaxWideExperts,
                         unsigned* scratch = nullptr);

/// Benchmark only. Classify whole experts by load so a partial last tile
/// always uses the same arithmetic as the rest of its expert. min_hot=1
/// runs all FP16; 2..9 send smaller experts to the exact eight-slot kernel.
/// Plans need LingExpertPlanGroupsWide(count, gate.ne[2]) * 16 and
/// LingExpertPlanGroups(count, gate.ne[2]) * 8 unsigneds, respectively.
/// half_scratch holds (count / routes) * gate.ne[0] FP16 elements.
/// plan_scratch has the same size requirement as PlanLingExperts.
void LaunchLingGroupedGateUpFp16(const LingTensor& gate, const LingTensor& up,
                                 const float* x, float* y,
                                 const unsigned* indices, unsigned count,
                                 unsigned routes, float limit, unsigned min_hot,
                                 unsigned* hot_plan, unsigned* cold_plan,
                                 void* half_scratch,
                                 unsigned* plan_scratch = nullptr);

/// Only after grouped Gate/Up on the same routes and stream. A split hot
/// plan can omit cold experts, so both WMMA Down paths must then replan.
[[nodiscard]] constexpr bool CanReuseLingGateUpPlan(const LingTensor& gate,
                                                    const LingTensor& down,
                                                    unsigned min_hot) {
  return min_hot == 1 && gate.ne[0] == down.ne[1] && gate.ne[1] == down.ne[0] &&
         gate.ne[2] == down.ne[2];
}

/// Scratch byte/float counts for one expert-down WMMA launch. `groups` is the
/// plan group capacity; `k` is the expert input width (768 for Ling).
[[nodiscard]] std::size_t LingExpertDownWmmaScratchBytes(unsigned groups,
                                                         unsigned k);

/// Real grouped Expert Down WMMA: quantizes route activations into per-group
/// Q8_1 tiles matching the dense INT8 WMMA contract, then runs an INT8 WMMA
/// GEMM over the group's expert slice and writes route-major outputs into `y`
/// (indexed by `indices[r]`, matching LaunchLingTiledExperts). Only Q4_K and
/// Q6_K expert weights with K divisible by 256 are supported.
void LaunchLingTiledExpertsDownWmma(const LingTensor& matrix, const float* x,
                                    float* y, const unsigned* indices,
                                    const unsigned* wide_plan, unsigned count,
                                    unsigned groups, void* q8_scratch,
                                    float* sums_scratch,
                                    unsigned experts = kMaxWideExperts);

/// Scratch bytes for grouped Expert Down FP16 WMMA (FP16 activation tiles per
/// wide plan group, 16 slots per group). Only allocated when the opt-in
/// expert-down FP16 policy is active.
[[nodiscard]] std::size_t LingExpertDownFp16ScratchBytes(unsigned groups,
                                                         unsigned k);

/// Real grouped Expert Down FP16 WMMA: casts each group's 16 route
/// activations to IEEE FP16, decodes Q4_K/Q6_K expert weights to FP16 in
/// kernel (matching the dense FP16 WMMA contract), accumulates in FP32 via
/// WMMA 16x16x16, and writes route-major outputs into `y`. Only Q4_K/Q6_K
/// with K divisible by 256 are supported.
void LaunchLingTiledExpertsDownFp16(const LingTensor& matrix, const float* x,
                                    float* y, const unsigned* indices,
                                    const unsigned* wide_plan, unsigned count,
                                    unsigned groups, void* half_scratch,
                                    unsigned experts = kMaxWideExperts);

}  // namespace gufo::models::ling32_air::hip
#endif
