#pragma once

#include <cstdint>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/models/ling32_air/ling_tensor.hpp"

namespace gufo::models::ling32_air::hip {

/// Experimental scalar Q8_1-activation projection matching the Qwen W8A8
/// INT8 WMMA accumulation order. `q8` is the tiled activation buffer produced
/// by LaunchQuantizeActivationQ8_1FromFp32 for batch 1.
void LaunchLingQ8ScalarProjection(const LingTensor& matrix, const void* q8,
                                  float* y, std::uint32_t batch,
                                  std::uint32_t in_dim, std::uint32_t out_dim);

/// Single-row Q8_1 activation quantization for the scalar Unified path. Writes
/// the same token-0 tile and sum sidecar as the Qwen quantizer without the
/// unused 15-token tail clear.
void LaunchLingQuantizeActivationQ8_1Scalar(const float* x, void* q8,
                                            std::uint32_t in_dim);

/// Diagnostic marker for rocprof traces (experiment/test only).
void LaunchLingProfileMarker(int id);

}  // namespace gufo::models::ling32_air::hip
#endif
