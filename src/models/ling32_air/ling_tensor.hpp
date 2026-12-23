#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <string_view>

namespace gufo::models::ling32_air {

using core::GgmlType;

/// Storage types the CPU reference/engine can read. `quant::Dequantize` and
/// `quant::Dot` cover every one of them.
[[nodiscard]] constexpr bool IsSupportedStorageType(GgmlType type) {
  switch (type) {
    case GgmlType::kF32:
    case GgmlType::kF16:
    case GgmlType::kBF16:
    case GgmlType::kQ8_0:
    case GgmlType::kQ5_0:
    case GgmlType::kQ3_K:
    case GgmlType::kQ4_K:
    case GgmlType::kQ5_K:
    case GgmlType::kQ6_K:
    case GgmlType::kQ8_K:
      return true;
    default:
      return false;
  }
}

/// Bytes of one logical row of `elements` values in `type`.
[[nodiscard]] constexpr std::size_t RowBytes(GgmlType type,
                                             std::size_t elements) {
  switch (type) {
    case GgmlType::kF32:
      return elements * sizeof(float);
    case GgmlType::kF16:
    case GgmlType::kBF16:
      return elements * sizeof(std::uint16_t);
    default:
      return core::QuantizedRowBytes(type, elements);
  }
}

/// One mapped tensor, in ggml order: `ne[0]` is the contiguous input
/// dimension. Valid while the reader (or widened buffer) that produced it is
/// alive.
struct LingTensor {
  const void* data = nullptr;
  std::size_t size_bytes = 0;
  GgmlType type = GgmlType::kF32;
  std::array<std::uint64_t, 3> ne{1, 1, 1};
  std::uint32_t n_dims = 0;

  explicit operator bool() const noexcept { return data != nullptr; }
  [[nodiscard]] std::uint64_t Elements() const noexcept {
    return ne[0] * ne[1] * ne[2];
  }

  /// First byte of logical row `row` inside slice `slice` (0 for 2D tensors).
  [[nodiscard]] const void* Row(std::uint64_t slice,
                                std::uint64_t row) const noexcept {
    const std::size_t row_bytes =
        RowBytes(type, static_cast<std::size_t>(ne[0]));
    const std::size_t rows_per_slice = static_cast<std::size_t>(ne[1]);
    const std::size_t offset =
        (static_cast<std::size_t>(slice) * rows_per_slice +
         static_cast<std::size_t>(row)) *
        row_bytes;
    return static_cast<const std::uint8_t*>(data) + offset;
  }

  /// Reads one element of a dense float parameter tensor.
  [[nodiscard]] float Get(std::uint64_t index) const noexcept {
    if (type == GgmlType::kF32) {
      return static_cast<const float*>(data)[index];
    }
    if (type == GgmlType::kBF16) {
      const std::uint32_t bits =
          static_cast<std::uint32_t>(
              static_cast<const std::uint16_t*>(data)[index])
          << 16;
      float value = 0.0F;
      std::memcpy(&value, &bits, sizeof(value));
      return value;
    }
    if (type == GgmlType::kF16) {
      return quant::Fp16ToFloat(static_cast<const std::uint16_t*>(data)[index]);
    }
    return 0.0F;
  }
};

[[nodiscard]] inline std::string_view TypeName(GgmlType type) {
  return core::ToString(type);
}

}  // namespace gufo::models::ling32_air
