#include "src/models/ling32_air/ling_vision_prompt.hpp"

#include <algorithm>
#include <cmath>
#include <gufo/ext/sha256.hpp>
#include <limits>
#include <stdexcept>
#include <utility>

#include "src/families/qwen/vision/image_cache.hpp"

namespace gufo::models::ling32_air {
namespace {

constexpr std::string_view kPreprocessingVersion =
    "ling32-vision-bicubic-rgb8-v1";

void HashU32(crypto::Sha256Hasher& hash, std::uint32_t value) {
  const std::array<std::uint8_t, 4> bytes{
      static_cast<std::uint8_t>(value), static_cast<std::uint8_t>(value >> 8),
      static_cast<std::uint8_t>(value >> 16),
      static_cast<std::uint8_t>(value >> 24)};
  hash.Update(bytes);
}

crypto::Sha256Hasher StartIdentity(std::string_view encoder_identity) {
  crypto::Sha256Hasher hash;
  hash.Update(
      {reinterpret_cast<const std::uint8_t*>(kPreprocessingVersion.data()),
       kPreprocessingVersion.size()});
  hash.Update({reinterpret_cast<const std::uint8_t*>(encoder_identity.data()),
               encoder_identity.size()});
  return hash;
}

void HashImage(crypto::Sha256Hasher& identity, const LingImageGrid& grid,
               const LingResizedImage& pixels) {
  HashU32(identity, grid.offset);
  HashU32(identity, grid.height);
  HashU32(identity, grid.width);
  identity.Update({reinterpret_cast<const std::uint8_t*>(pixels.rgb.data()),
                   pixels.rgb.size() * sizeof(float)});
}

std::optional<std::size_t> FindImagePadRun(
    std::span<const std::uint32_t> tokens, std::size_t from,
    std::size_t count) {
  for (std::size_t i = from; i + count <= tokens.size(); ++i) {
    if (tokens[i] != kLingImageToken ||
        (i != 0 && tokens[i - 1] == kLingImageToken)) {
      continue;
    }
    std::size_t end = i;
    while (end < tokens.size() && tokens[end] == kLingImageToken) {
      ++end;
    }
    if (end - i == count) {
      return i;
    }
    i = end;
  }
  return std::nullopt;
}

}  // namespace

std::array<std::int32_t, 3> LingRopeLayout::Position(
    std::uint32_t physical) const {
  std::int64_t delta = 0;
  for (const auto& image : images) {
    if (physical < image.offset) {
      break;
    }
    const std::uint64_t count = std::uint64_t{image.height} * image.width;
    if (physical - image.offset < count) {
      const auto start = static_cast<std::int32_t>(image.offset + delta);
      const auto index = physical - image.offset;
      return {start, start + static_cast<std::int32_t>(index / image.width),
              start + static_cast<std::int32_t>(index % image.width)};
    }
    delta += static_cast<std::int64_t>(std::max(image.height, image.width)) -
             static_cast<std::int64_t>(count);
  }
  const auto value = static_cast<std::int32_t>(physical + delta);
  return {value, value, value};
}

std::int32_t LingRopeLayout::Delta() const {
  const auto end = PrefixLength();
  return Position(end)[0] - static_cast<std::int32_t>(end);
}

std::uint32_t LingRopeLayout::PrefixLength() const {
  if (images.empty()) {
    return 0;
  }
  const auto& last = images.back();
  return last.offset + last.height * last.width;
}

LingRopeLayout LingRopeLayout::Prefix(std::uint32_t token_count) const {
  LingRopeLayout prefix;
  for (const auto& image : images) {
    if (image.offset >= token_count) {
      break;
    }
    prefix.images.push_back(image);
  }
  return prefix;
}

void LingRopeLayout::Validate(std::uint32_t max_context) const {
  if (images.size() > max_context) {
    throw std::invalid_argument("image grids exceed model context");
  }
  std::uint64_t previous_end = 0;
  for (const auto& image : images) {
    const std::uint64_t count = std::uint64_t{image.height} * image.width;
    if (image.height == 0 || image.width == 0 || image.offset < previous_end ||
        std::uint64_t{image.offset} + count > max_context ||
        max_context > static_cast<std::uint32_t>(
                          std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("invalid image position layout");
    }
    previous_end = image.offset + count;
  }
  if (!images.empty()) {
    const auto info = Position(PrefixLength() - 1);
    if (info[0] < 0 || info[1] < 0 || info[2] < 0 ||
        info[0] > std::numeric_limits<std::int32_t>::max() ||
        info[1] > std::numeric_limits<std::int32_t>::max() ||
        info[2] > std::numeric_limits<std::int32_t>::max()) {
      throw std::invalid_argument("invalid image M-RoPE positions");
    }
  }
}

std::span<const std::uint8_t> LingVisionPrompt::IdentityForPrefix(
    std::size_t token_count) const {
  for (auto image = images.rbegin(); image != images.rend(); ++image) {
    if (image->grid.offset < token_count) {
      return image->prefix_identity;
    }
  }
  return {};
}

LingVisionPrompt PrepareLingVisionPrompt(
    const LingTokenizer& tokenizer, std::string_view rendered_text,
    std::span<const std::size_t> image_pad_offsets,
    std::span<const std::shared_ptr<const std::vector<std::uint8_t>>>
        image_bytes,
    std::span<const ext::ChatMessage::ImageDetail> image_details,
    const LingVisionConfig& vision_config, std::string_view encoder_identity,
    std::uint32_t max_context) {
  if (image_pad_offsets.size() != image_bytes.size() ||
      image_pad_offsets.size() != image_details.size()) {
    throw std::invalid_argument("image marker count does not match images");
  }
  if (!image_pad_offsets.empty() && encoder_identity.empty()) {
    throw std::invalid_argument(
        "image input requires the model's matching mmproj");
  }
  LingVisionPrompt prompt;
  auto identity = StartIdentity(encoder_identity);
  std::size_t cursor = 0;
  const auto append_text = [&](std::size_t begin, std::size_t end) {
    if (end <= begin) {
      return;
    }
    const auto encoded =
        tokenizer.Encode(rendered_text.substr(begin, end - begin));
    prompt.tokens.insert(prompt.tokens.end(), encoded.begin(), encoded.end());
  };
  for (std::size_t index = 0; index < image_bytes.size(); ++index) {
    const std::size_t offset = image_pad_offsets[index];
    if (offset < cursor ||
        offset + kLingImagePadText.size() > rendered_text.size() ||
        rendered_text.substr(offset, kLingImagePadText.size()) !=
            kLingImagePadText) {
      throw std::invalid_argument("invalid image placeholder layout");
    }
    append_text(cursor, offset);
    const auto& bytes = image_bytes[index];
    if (!bytes || bytes->empty()) {
      throw std::invalid_argument("empty image input");
    }
    core::Image decoded;
    try {
      decoded = core::DecodeImage(*bytes);
    } catch (const std::exception& error) {
      throw std::invalid_argument(std::string("image decode failed: ") +
                                  error.what());
    }
    std::uint32_t max_side =
        image_details[index] == ext::ChatMessage::ImageDetail::kLow ? 512 : 0;
    std::string error;
    auto resized =
        LingPrepareVisionImage(vision_config, decoded.width, decoded.height,
                               decoded.pixels, &error, max_side);
    if (!resized.has_value()) {
      throw std::invalid_argument("image preprocessing failed: " + error);
    }
    const std::uint32_t factor =
        vision_config.patch_size * vision_config.merge_size;
    if (factor == 0 || resized->width % factor != 0 ||
        resized->height % factor != 0) {
      throw std::invalid_argument("resized image is not aligned");
    }
    const std::uint32_t grid_w = resized->width / factor;
    const std::uint32_t grid_h = resized->height / factor;
    const std::size_t count =
        static_cast<std::size_t>(grid_w) * static_cast<std::size_t>(grid_h);
    if (count == 0) {
      throw std::invalid_argument("image produced no tokens");
    }
    if (prompt.tokens.size() + count > max_context) {
      throw std::length_error("image tokens exceed model context");
    }
    const LingImageGrid grid{static_cast<std::uint32_t>(prompt.tokens.size()),
                             grid_h, grid_w};
    prompt.tokens.insert(prompt.tokens.end(), count, kLingImageToken);
    HashImage(identity, grid, *resized);
    LingPreparedImage prepared;
    prepared.pixels =
        std::make_shared<const LingResizedImage>(std::move(*resized));
    prepared.grid = grid;
    prepared.prefix_identity = identity.Digest();
    prompt.rope.images.push_back(grid);
    prompt.images.push_back(std::move(prepared));
    cursor = offset + kLingImagePadText.size();
  }
  append_text(cursor, rendered_text.size());
  if (prompt.tokens.size() > max_context) {
    throw std::length_error("prompt exceeds model context");
  }
  prompt.rope.Validate(max_context);
  if (!prompt.images.empty()) {
    const auto digest = identity.Finish();
    prompt.cache_identity.assign(digest.begin(), digest.end());
    prompt.encoder_identity = std::string(encoder_identity);
  }
  return prompt;
}

std::optional<LingVisionPrompt> RealignLingVisionPrompt(
    const LingVisionPrompt& prompt, std::span<const std::uint32_t> tokens,
    std::size_t common, std::size_t seam, std::size_t aligned_seam) {
  const auto move = [&](std::size_t position) {
    return position >= seam ? position - seam + aligned_seam : position;
  };
  LingVisionPrompt out;
  out.tokens.assign(tokens.begin(), tokens.end());
  out.stable_prefix_tokens = move(prompt.stable_prefix_tokens);
  out.shared_prefix_tokens =
      prompt.shared_prefix_tokens < seam ? prompt.shared_prefix_tokens : 0;
  out.encoder_identity = prompt.encoder_identity;
  auto identity = StartIdentity(prompt.encoder_identity);
  std::size_t from = common;
  for (const auto& image : prompt.images) {
    auto grid = image.grid;
    const auto count = std::size_t{grid.height} * grid.width;
    if (grid.offset + count > common && grid.offset < seam) {
      if (grid.offset < common || grid.offset + count > seam) {
        return std::nullopt;
      }
      const auto at = FindImagePadRun(tokens.first(aligned_seam), from, count);
      if (!at) {
        return std::nullopt;
      }
      grid.offset = static_cast<std::uint32_t>(*at);
      from = *at + count;
    } else {
      grid.offset = static_cast<std::uint32_t>(move(grid.offset));
    }
    HashImage(identity, grid, *image.pixels);
    out.rope.images.push_back(grid);
    out.images.push_back({image.pixels, grid, identity.Digest()});
  }
  if (!out.images.empty()) {
    const auto digest = identity.Finish();
    out.cache_identity.assign(digest.begin(), digest.end());
  }
  return out;
}

}  // namespace gufo::models::ling32_air
