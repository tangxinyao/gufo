#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::core {
class GgufReader;
}

namespace gufo::models::ling32_air {

/// LING3VL vision tower configuration, parsed from the mmproj GGUF metadata.
/// Matches llama.cpp's mtmd PROJECTOR_TYPE_LING3VL (same ViT as qwen3vl, with
/// a norm-only merger and a top-level gelu MLP projector).
struct LingVisionConfig {
  std::uint32_t hidden = 1152;   // clip.vision.embedding_length
  std::uint32_t n_head = 16;     // clip.vision.attention.head_count
  std::uint32_t head_dim = 72;   // hidden / n_head
  std::uint32_t n_layer = 27;    // clip.vision.block_count
  std::uint32_t ffn_dim = 4304;  // clip.vision.feed_forward_length
  std::uint32_t patch_size = 16;
  std::uint32_t merge_size = 2;         // clip.vision.spatial_merge_size
  std::uint32_t projection_dim = 2560;  // clip.vision.projection_dim
  float eps = 1e-6f;
  std::vector<float> image_mean;
  std::vector<float> image_std;
};

/// All weights of the mmproj, widened to F32 for the CPU reference. Bound to
/// a mapped GGUF; valid while the reader lives.
struct LingVisionWeights {
  LingVisionConfig config;

  // Patch embedding: two temporal Conv3d kernel slices (Conv3D kt=2 split into
  // two Conv2D) plus a shared bias. Each is [kw, kh, in=3, out=hidden].
  std::vector<float> patch_embd_0;  // v.patch_embd.weight
  std::vector<float> patch_embd_1;  // v.patch_embd.weight.1
  std::vector<float> patch_bias;    // v.patch_embd.bias

  // Learned 2D position embedding, [hidden, num_grid_per_side^2].
  std::vector<float> position_embd;  // v.position_embd.weight
  std::uint32_t num_grid_per_side = 48;

  struct Layer {
    std::vector<float> qkv_w;         // [hidden, 3 * hidden]
    std::vector<float> qkv_b;         // [3 * hidden]
    std::vector<float> attn_out_w;    // [hidden, hidden]
    std::vector<float> attn_out_b;    // [hidden]
    std::vector<float> ln1_w, ln1_b;  // [hidden]
    std::vector<float> ln2_w, ln2_b;  // [hidden]
    std::vector<float> ffn_up_w;      // [hidden, ffn_dim]
    std::vector<float> ffn_up_b;      // [ffn_dim]
    std::vector<float> ffn_down_w;    // [ffn_dim, hidden]
    std::vector<float> ffn_down_b;    // [hidden]
  };
  std::vector<Layer> layers;

  // Norm-only merger (pre spatial-merge concat), LayerNorm over `hidden`.
  std::vector<float> mm_input_norm_w, mm_input_norm_b;  // [hidden]

  // Top-level projector MLP: gelu(mm.0(x)) @ mm.2, 4608 -> 2560 -> 2560.
  std::vector<float> mm0_w;  // [4 * hidden, projection_dim]
  std::vector<float> mm0_b;  // [projection_dim]
  std::vector<float> mm2_w;  // [projection_dim, projection_dim]
  std::vector<float> mm2_b;  // [projection_dim]

  /// Parses metadata and binds every tensor (all are widened to F32).
  /// Any missing or unexpected tensor is an error.
  [[nodiscard]] static std::optional<LingVisionWeights> Bind(
      const core::GgufReader& reader, std::string* why);
};

/// One encoded image: the merged patch embeddings the text model consumes
/// (merged_w * merged_h rows of projection_dim) and the merged grid extents.
struct LingVisionOutput {
  std::vector<float> embeddings;  // n_merged * projection_dim, row-major
  std::uint32_t merged_w = 0;     // merged grid width (patches / merge)
  std::uint32_t merged_h = 0;     // merged grid height
};

/// Smart-resized RGB pixels in F32 (0..255), ready for the LING3VL tower's
/// normalization and patch embedding. Shared by the CPU reference and the HIP
/// encoder so both consume identical preprocessing output.
struct LingResizedImage {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::vector<float> rgb;  // width * height * 3, pipeline [0,255]
};

/// Per-stage observer used by the encoder tests to compare the CPU reference
/// and the HIP encoder layer by layer.
using LingVisionObserver =
    std::function<void(std::string_view, std::span<const float>)>;

/// Validates and smart-resizes one RGB8 image for the LING3VL tower. The
/// image must be non-empty with an aspect ratio <= 200; dimensions are
/// rounded to a multiple of `patch_size * merge_size` within the token budget.
[[nodiscard]] std::optional<LingResizedImage> LingPrepareVisionImage(
    const LingVisionConfig& config, std::uint32_t width, std::uint32_t height,
    std::span<const std::uint8_t> rgb, std::string* error,
    std::uint32_t max_side = 0);

/// Encodes an already-resized image through the LING3VL tower and projector.
[[nodiscard]] std::optional<LingVisionOutput> LingVisionEncodePrepared(
    const LingVisionWeights& weights, const LingResizedImage& image,
    std::string* error, const LingVisionObserver& observer = {});

/// Preprocesses and encodes one RGB image (width*height*3 bytes, 8-bit) with
/// the LING3VL tower and projector. The image is smart-resized to a multiple
/// of patch_size*merge_size within the pixel budget, then patched,
/// spatial-merged 2x2, run through the 27-layer ViT with three-axis M-RoPE,
/// merged by a LayerNorm and projected to the text embedding space.
/// Returns nullopt and sets `error` on invalid input.
[[nodiscard]] std::optional<LingVisionOutput> LingVisionEncode(
    const LingVisionWeights& weights, std::uint32_t width, std::uint32_t height,
    std::span<const std::uint8_t> rgb, std::string* error,
    const LingVisionObserver& observer = {});

}  // namespace gufo::models::ling32_air
