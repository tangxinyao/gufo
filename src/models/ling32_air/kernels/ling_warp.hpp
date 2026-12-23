#pragma once

#include <cstdint>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace gufo::models::ling32_air::hip {

// Lane xor exchange with the same value as __shfl_xor across a wave32. On
// RDNA 3.5 (gfx1150/gfx1151) offsets below 16 are ALU DPP row_xmask moves
// and offset 16 is permlanex16, avoiding the LDS crossbar path that
// __shfl_xor lowers to (ds_bpermute_b32). Only the transport changes, so
// reductions keep their exact arithmetic order.
__device__ __forceinline__ int XorLaneInt(int v, int offset) {
#if defined(__gfx1150__) || defined(__gfx1151__)
  switch (offset) {
    case 1:
      return __builtin_amdgcn_update_dpp(0, v, 0x161, 0xF, 0xF, false);
    case 2:
      return __builtin_amdgcn_update_dpp(0, v, 0x162, 0xF, 0xF, false);
    case 4:
      return __builtin_amdgcn_update_dpp(0, v, 0x164, 0xF, 0xF, false);
    case 8:
      return __builtin_amdgcn_update_dpp(0, v, 0x168, 0xF, 0xF, false);
    case 16:
      return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false,
                                          false);
  }
#endif
  return __shfl_xor(v, offset);
}

__device__ __forceinline__ unsigned XorLaneInt(unsigned v, int offset) {
  return static_cast<unsigned>(XorLaneInt(static_cast<int>(v), offset));
}

__device__ __forceinline__ float XorLane(float v, int offset) {
  return __builtin_bit_cast(float,
                            XorLaneInt(__builtin_bit_cast(int, v), offset));
}

__device__ __forceinline__ float WarpSum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += XorLane(v, off);
  }
  return v;
}

}  // namespace gufo::models::ling32_air::hip
#endif
