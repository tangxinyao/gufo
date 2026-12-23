#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/text.hpp"
#include "src/models/ling32_air/ling_tokenizer.hpp"
#include "src/models/ling32_air/ling_vision.hpp"

namespace gufo::models::ling32_air {

/// Ling-3.2-air image token ids in the model vocabulary.
inline constexpr std::uint32_t kLingImageToken = 157157;
inline constexpr std::uint32_t kLingVisionStart = 157158;
inline constexpr std::uint32_t kLingVisionEnd = 157159;
inline constexpr std::string_view kLingImagePadText = "<|image_pad|>";

struct LingImageGrid {
  std::uint32_t offset{0};  ///< physical first image-pad token
  std::uint32_t height{0};  ///< merged language-token grid height
  std::uint32_t width{0};
  bool operator==(const LingImageGrid&) const = default;
};

/// M-RoPE key positions for a prompt containing images. Text positions are
/// unchanged; an image's temporal axis stays at its start position while the
/// height/width axes advance by row/column, and following text resumes at
/// `offset + max(height, width)`.
struct LingRopeLayout {
  std::vector<LingImageGrid> images;
  [[nodiscard]] std::array<std::int32_t, 3> Position(
      std::uint32_t physical) const;
  [[nodiscard]] std::int32_t Delta() const;
  [[nodiscard]] std::uint32_t PrefixLength() const;
  [[nodiscard]] LingRopeLayout Prefix(std::uint32_t token_count) const;
  void Validate(std::uint32_t max_context) const;
  bool operator==(const LingRopeLayout&) const = default;
};

struct LingPreparedImage {
  std::shared_ptr<const LingResizedImage> pixels;
  LingImageGrid grid;
  std::array<std::uint8_t, 32> prefix_identity{};
};

struct LingVisionPrompt {
  std::vector<std::uint32_t> tokens;
  /// Frontier unchanged when an interrupted assistant is followed by a user.
  std::size_t stable_prefix_tokens{0};
  /// End of the leading system turns new conversations repeat, or 0.
  std::size_t shared_prefix_tokens{0};
  LingRopeLayout rope;
  std::vector<LingPreparedImage> images;
  /// SHA-256 over preprocessing version, encoder identity, every image grid
  /// placement and every resized image's pixels.
  std::vector<std::uint8_t> cache_identity;
  std::string encoder_identity;
  [[nodiscard]] std::span<const std::uint8_t> IdentityForPrefix(
      std::size_t token_count) const;
};

/// Expands `<|image_pad|>` markers in `rendered_text` into the model's merged
/// image token grid, preprocesses the decoded images and computes the M-RoPE
/// layout and cache identity. `image_pad_offsets` are the byte offsets in
/// `rendered_text` of each marker, in image order.
[[nodiscard]] LingVisionPrompt PrepareLingVisionPrompt(
    const LingTokenizer& tokenizer, std::string_view rendered_text,
    std::span<const std::size_t> image_pad_offsets,
    std::span<const std::shared_ptr<const std::vector<std::uint8_t>>>
        image_bytes,
    std::span<const ext::ChatMessage::ImageDetail> image_details,
    const LingVisionConfig& vision_config, std::string_view encoder_identity,
    std::uint32_t max_context);

/// Re-homes images after a tokenization change (`TextPromptContext::
/// Realigned`). Empty when an image straddles a boundary or its pad run is
/// missing.
[[nodiscard]] std::optional<LingVisionPrompt> RealignLingVisionPrompt(
    const LingVisionPrompt& prompt, std::span<const std::uint32_t> tokens,
    std::size_t common, std::size_t seam, std::size_t aligned_seam);

}  // namespace gufo::models::ling32_air
