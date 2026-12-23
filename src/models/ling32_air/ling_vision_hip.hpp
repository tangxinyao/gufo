#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "src/models/ling32_air/ling_vision.hpp"

namespace gufo::models::ling32_air {

#if defined(ENGINE_ENABLE_HIP)

struct LingVisionEncoded {
  std::uint32_t rows{0};
  std::uint32_t width{0};
  std::vector<float> values;
};

/// HIP LING3VL vision tower and projector. It consumes the same resized F32
/// pixels as the CPU reference and keeps weights on device in F32 so both
/// paths perform the same arithmetic.
class LingHipVisionEncoder {
public:
  [[nodiscard]] static std::shared_ptr<LingHipVisionEncoder> Open(
      const std::string& mmproj_path, std::uint32_t output_width,
      std::string* error);
  ~LingHipVisionEncoder();
  LingHipVisionEncoder(const LingHipVisionEncoder&) = delete;
  LingHipVisionEncoder& operator=(const LingHipVisionEncoder&) = delete;

  [[nodiscard]] const LingVisionConfig& config() const noexcept;
  [[nodiscard]] const std::string& identity() const noexcept;
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;

  [[nodiscard]] std::shared_ptr<const LingVisionEncoded> Encode(
      const LingResizedImage& image, const LingVisionObserver& observer = {},
      const std::function<bool()>& cancelled = {}) const;

private:
  struct Impl;
  explicit LingHipVisionEncoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

#endif

}  // namespace gufo::models::ling32_air
