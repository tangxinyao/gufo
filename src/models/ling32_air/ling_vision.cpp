#include "src/models/ling32_air/ling_vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace gufo::models::ling32_air {
namespace {

using core::GgmlType;

constexpr float kPi = 3.14159265358979323846f;
constexpr float kSqrt2OverPi = 0.7978845608028654f;  // sqrt(2 / pi)
constexpr float kGeluCoef = 0.044715f;

[[nodiscard]] float Gelu(float x) {
  return 0.5f * x *
         (1.0f + std::tanh(kSqrt2OverPi * x * (1.0f + kGeluCoef * x * x)));
}

/// Reads a dense float (F32/BF16/F16) tensor into an F32 vector, preserving
/// the ggml row-major layout (ne[0] contiguous). Returns false and sets `why`
/// on a missing, wrong-shaped or wrong-typed tensor.
struct TensorLoader {
  const core::GgufReader& reader;
  std::string why;

  bool Take(const std::string& name, std::vector<std::uint64_t> ne,
            std::vector<float>* out) {
    const auto* info = reader.FindTensor(name);
    if (info == nullptr) {
      why = "missing mmproj tensor " + name;
      return false;
    }
    if (info->type != GgmlType::kF32 && info->type != GgmlType::kBF16 &&
        info->type != GgmlType::kF16) {
      why = name + " has unsupported type";
      return false;
    }
    auto got = info->dimensions;
    while (got.size() > 1 && got.back() == 1) {
      got.pop_back();
    }
    while (ne.size() > 1 && ne.back() == 1) {
      ne.pop_back();
    }
    if (got != ne) {
      why = name + " has unexpected shape";
      return false;
    }
    const std::uint64_t count = info->ElementCount();
    out->resize(static_cast<std::size_t>(count));
    const auto* raw = static_cast<const std::uint8_t*>(info->data);
    if (info->type == GgmlType::kF32) {
      std::memcpy(out->data(), raw, count * sizeof(float));
    } else if (info->type == GgmlType::kBF16) {
      for (std::uint64_t i = 0; i < count; ++i) {
        const std::uint32_t bits =
            static_cast<std::uint32_t>(raw[2 * i]) << 16 |
            static_cast<std::uint32_t>(raw[2 * i + 1]) << 24;
        std::memcpy(&(*out)[i], &bits, sizeof(float));
      }
    } else {
      for (std::uint64_t i = 0; i < count; ++i) {
        // F16: little-endian half at raw[2i..2i+1].
        const std::uint16_t half = static_cast<std::uint16_t>(raw[2 * i]) |
                                   static_cast<std::uint16_t>(raw[2 * i + 1])
                                       << 8;
        (*out)[i] = HalfToFloat(half);
      }
    }
    return true;
  }

  static float HalfToFloat(std::uint16_t h) {
    const std::uint32_t sign = (h >> 15) & 1;
    const std::uint32_t exp = (h >> 10) & 0x1f;
    const std::uint32_t frac = h & 0x3ff;
    std::uint32_t bits = 0;
    if (exp == 0) {
      if (frac == 0) {
        bits = sign << 31;
      } else {
        // subnormal
        float value = std::ldexp(static_cast<float>(frac), -24);
        return sign ? -value : value;
      }
    } else if (exp == 0x1f) {
      bits = (sign << 31) | 0x7f800000 | (frac << 13);
    } else {
      bits = (sign << 31) | ((exp + 112) << 23) | (frac << 13);
    }
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }
};

/// Smart resize: aspect-ratio-preserving target size aligned to `align`,
/// bounded by min/max pixels, with round-half-even like transformers.
[[nodiscard]] std::pair<int, int> SmartResize(int width, int height, int align,
                                              std::uint64_t min_pixels,
                                              std::uint64_t max_pixels) {
  auto round_by_factor = [align](int v) {
    const float q = static_cast<float>(v) / align;
    return std::max(align, static_cast<int>(std::nearbyint(q)) * align);
  };
  auto ceil_by_factor = [align](int v) {
    return std::max(
        align,
        static_cast<int>(std::ceil(static_cast<float>(v) / align)) * align);
  };
  auto floor_by_factor = [align](int v) {
    return std::max(
        align,
        static_cast<int>(std::floor(static_cast<float>(v) / align)) * align);
  };
  int w_bar = round_by_factor(width);
  int h_bar = round_by_factor(height);
  const std::uint64_t area = static_cast<std::uint64_t>(w_bar) * h_bar;
  if (area > max_pixels) {
    const float beta =
        std::sqrt(static_cast<float>(height) * width / max_pixels);
    h_bar = floor_by_factor(static_cast<int>(height / beta));
    w_bar = floor_by_factor(static_cast<int>(width / beta));
  } else if (area < min_pixels) {
    const float beta = std::sqrt(static_cast<float>(min_pixels) /
                                 (static_cast<float>(height) * width));
    h_bar = ceil_by_factor(static_cast<int>(height * beta));
    w_bar = ceil_by_factor(static_cast<int>(width * beta));
  }
  // limit_long_edge: a very thin image may still exceed max_pixels.
  if (static_cast<std::uint64_t>(w_bar) * h_bar > max_pixels) {
    int& long_edge = w_bar > h_bar ? w_bar : h_bar;
    const int short_edge = w_bar > h_bar ? h_bar : w_bar;
    long_edge = std::max(
        align, static_cast<int>(max_pixels / short_edge / align) * align);
  }
  return {w_bar, h_bar};
}

// Pillow-compatible separable bicubic resize (Keys cubic, a = -0.5), matching
// llama.cpp mtmd's RESIZE_ALGO_BICUBIC path.
[[nodiscard]] float BicubicKernel(float x) {
  constexpr float a = -0.5f;
  x = std::fabs(x);
  if (x < 1.0f) {
    return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
  }
  if (x < 2.0f) {
    return (((x - 5.0f) * x + 8.0f) * x - 4.0f) * a;
  }
  return 0.0f;
}

void BicubicResize(const std::vector<float>& src, int sw, int sh, int channels,
                   std::vector<float>* dst, int dw, int dh) {
  dst->assign(static_cast<std::size_t>(dw) * dh * channels, 0.0f);
  const float scale_x = static_cast<float>(sw) / dw;
  const float scale_y = static_cast<float>(sh) / dh;
  const float fs_x = std::max(scale_x, 1.0f);
  const float fs_y = std::max(scale_y, 1.0f);

  // Horizontal pass.
  std::vector<float> tmp(static_cast<std::size_t>(dw) * sh * channels, 0.0f);
  const float support_x = 2.0f * fs_x;
  const float ss_x = 1.0f / fs_x;
  for (int ox = 0; ox < dw; ++ox) {
    const float center = (ox + 0.5f) * scale_x;
    int xmin = static_cast<int>(center - support_x + 0.5f);
    xmin = std::max(0, xmin);
    int xmax = static_cast<int>(center + support_x + 0.5f);
    xmax = std::min(sw, xmax);
    float wsum = 0.0f;
    std::vector<float> w(xmax - xmin);
    for (int x = 0; x < xmax - xmin; ++x) {
      w[x] = BicubicKernel((x + xmin - center + 0.5f) * ss_x);
      wsum += w[x];
    }
    if (wsum != 0.0f) {
      for (float& wi : w)
        wi /= wsum;
    }
    for (int y = 0; y < sh; ++y) {
      for (int c = 0; c < channels; ++c) {
        float acc = 0.0f;
        for (int x = 0; x < xmax - xmin; ++x) {
          acc += src[(static_cast<std::size_t>(y) * sw + x + xmin) * channels +
                     c] *
                 w[x];
        }
        tmp[(static_cast<std::size_t>(y) * dw + ox) * channels + c] = acc;
      }
    }
  }

  // Vertical pass.
  const float support_y = 2.0f * fs_y;
  const float ss_y = 1.0f / fs_y;
  for (int oy = 0; oy < dh; ++oy) {
    const float center = (oy + 0.5f) * scale_y;
    int ymin = static_cast<int>(center - support_y + 0.5f);
    ymin = std::max(0, ymin);
    int ymax = static_cast<int>(center + support_y + 0.5f);
    ymax = std::min(sh, ymax);
    float wsum = 0.0f;
    std::vector<float> w(ymax - ymin);
    for (int y = 0; y < ymax - ymin; ++y) {
      w[y] = BicubicKernel((y + ymin - center + 0.5f) * ss_y);
      wsum += w[y];
    }
    if (wsum != 0.0f) {
      for (float& wi : w)
        wi /= wsum;
    }
    for (int ox = 0; ox < dw; ++ox) {
      for (int c = 0; c < channels; ++c) {
        float acc = 0.0f;
        for (int y = 0; y < ymax - ymin; ++y) {
          acc += tmp[(static_cast<std::size_t>(y + ymin) * dw + ox) * channels +
                     c] *
                 w[y];
        }
        (*dst)[(static_cast<std::size_t>(oy) * dw + ox) * channels + c] = acc;
      }
    }
  }
}

// y[o] = sum_i x[i] * w[o * in + i] for a ggml-order weight [in, out].
void MatMul(const std::vector<float>& x, const std::vector<float>& w,
            std::size_t in, std::size_t out, std::vector<float>* y) {
  y->assign(out, 0.0f);
  for (std::size_t o = 0; o < out; ++o) {
    const float* row = w.data() + o * in;
    float acc = 0.0f;
    for (std::size_t i = 0; i < in; ++i) {
      acc += x[i] * row[i];
    }
    (*y)[o] = acc;
  }
}

void LayerNorm(std::vector<float>* x, std::span<const float> weight,
               std::span<const float> bias, float eps) {
  const std::size_t n = x->size();
  float mean = 0.0f;
  for (float v : *x)
    mean += v;
  mean /= static_cast<float>(n);
  float var = 0.0f;
  for (float v : *x) {
    const float d = v - mean;
    var += d * d;
  }
  var /= static_cast<float>(n);
  const float inv = 1.0f / std::sqrt(var + eps);
  for (std::size_t i = 0; i < n; ++i) {
    (*x)[i] = ((*x)[i] - mean) * inv * weight[i] + bias[i];
  }
}

/// Three-axis vision M-RoPE for one patch's query/key vector of head_dim
/// floats. Sections are [row, col, row, col] quarters of the rotary dim
/// (rotary_dim = head_dim / 2), duplicated across the full head as in
/// rotate_half. `pos_h`/`pos_w` are the patch's grid coordinates.
void VisionMrope(std::span<float> vec, std::uint32_t head_dim,
                 std::uint32_t pos_h, std::uint32_t pos_w) {
  const std::uint32_t rotary_dim = head_dim / 2;   // 36
  const std::uint32_t half_freq = rotary_dim / 2;  // 18 frequencies
  std::vector<float> cos_sin(rotary_dim *
                             2);  // [cos(rotary_dim), sin(rotary_dim)]
  for (std::uint32_t j = 0; j < half_freq; ++j) {
    const float inv_freq =
        std::pow(10000.0f, -2.0f * static_cast<float>(j) / rotary_dim);
    const float th = static_cast<float>(pos_h) * inv_freq;
    const float tw = static_cast<float>(pos_w) * inv_freq;
    cos_sin[j] = std::cos(th);  // section 0 (row) uses pos_h
    cos_sin[rotary_dim + j] = std::sin(th);
    cos_sin[half_freq + j] = std::cos(tw);  // section 1 (col) uses pos_w
    cos_sin[rotary_dim + half_freq + j] = std::sin(tw);
  }
  // rotate_half over the full head_dim: dim d pairs with dim d + rotary_dim.
  for (std::uint32_t d = 0; d < rotary_dim; ++d) {
    const float x0 = vec[d];
    const float x1 = vec[d + rotary_dim];
    const float c = cos_sin[d];
    const float s = cos_sin[rotary_dim + d];
    vec[d] = x0 * c - x1 * s;
    vec[d + rotary_dim] = x0 * s + x1 * c;
  }
}

}  // namespace

std::optional<LingVisionWeights> LingVisionWeights::Bind(
    const core::GgufReader& reader, std::string* why) {
  LingVisionWeights out;
  LingVisionConfig& c = out.config;

  auto u32 = [&](const char* key, std::uint32_t def) {
    return reader.GetMetadataUint32(key).value_or(def);
  };
  c.hidden = u32("clip.vision.embedding_length", 1152);
  c.n_head = u32("clip.vision.attention.head_count", 16);
  c.n_layer = u32("clip.vision.block_count", 27);
  c.ffn_dim = u32("clip.vision.feed_forward_length", 4304);
  c.patch_size = u32("clip.vision.patch_size", 16);
  c.merge_size = u32("clip.vision.spatial_merge_size", 2);
  c.projection_dim = u32("clip.vision.projection_dim", 2560);
  c.head_dim = c.hidden / c.n_head;
  c.eps = reader.GetMetadataFloat32("clip.vision.attention.layer_norm_epsilon")
              .value_or(1e-6f);
  auto read_float_array = [&](const char* key, std::vector<float>* out) {
    const auto* meta = reader.FindMetadata(key);
    if (meta == nullptr)
      return false;
    const auto* arr = std::get_if<std::vector<double>>(&meta->value);
    if (arr == nullptr)
      return false;
    out->clear();
    for (double v : *arr)
      out->push_back(static_cast<float>(v));
    return true;
  };
  if (!read_float_array("clip.vision.image_mean", &c.image_mean) ||
      !read_float_array("clip.vision.image_std", &c.image_std)) {
    if (why)
      *why = "mmproj missing clip.vision.image_mean/std";
    return std::nullopt;
  }
  if (c.merge_size != 2) {
    if (why)
      *why = "unsupported spatial_merge_size (must be 2)";
    return std::nullopt;
  }

  TensorLoader ld{reader, {}};
  const std::uint64_t H = c.hidden;
  const std::uint64_t F = c.ffn_dim;
  const std::uint64_t P = c.projection_dim;

  if (!ld.Take("v.patch_embd.weight", {c.patch_size, c.patch_size, 3, H},
               &out.patch_embd_0) ||
      !ld.Take("v.patch_embd.weight.1", {c.patch_size, c.patch_size, 3, H},
               &out.patch_embd_1) ||
      !ld.Take("v.patch_embd.bias", {H}, &out.patch_bias)) {
    if (why)
      *why = ld.why;
    return std::nullopt;
  }

  // v.position_embd.weight is [hidden, num_position_embeddings].
  const std::uint32_t num_pos_embd =
      u32("clip.vision.num_position_embeddings", 2304);
  out.num_grid_per_side = static_cast<std::uint32_t>(
      std::lround(std::sqrt(static_cast<double>(num_pos_embd))));
  if (!ld.Take("v.position_embd.weight", {H, num_pos_embd},
               &out.position_embd)) {
    if (why)
      *why = ld.why;
    return std::nullopt;
  }

  out.layers.resize(c.n_layer);
  for (std::uint32_t i = 0; i < c.n_layer; ++i) {
    const std::string p = "v.blk." + std::to_string(i) + ".";
    Layer& layer = out.layers[i];
    if (!ld.Take(p + "attn_qkv.weight", {H, 3 * H}, &layer.qkv_w) ||
        !ld.Take(p + "attn_qkv.bias", {3 * H}, &layer.qkv_b) ||
        !ld.Take(p + "attn_out.weight", {H, H}, &layer.attn_out_w) ||
        !ld.Take(p + "attn_out.bias", {H}, &layer.attn_out_b) ||
        !ld.Take(p + "ln1.weight", {H}, &layer.ln1_w) ||
        !ld.Take(p + "ln1.bias", {H}, &layer.ln1_b) ||
        !ld.Take(p + "ln2.weight", {H}, &layer.ln2_w) ||
        !ld.Take(p + "ln2.bias", {H}, &layer.ln2_b) ||
        !ld.Take(p + "ffn_up.weight", {H, F}, &layer.ffn_up_w) ||
        !ld.Take(p + "ffn_up.bias", {F}, &layer.ffn_up_b) ||
        !ld.Take(p + "ffn_down.weight", {F, H}, &layer.ffn_down_w) ||
        !ld.Take(p + "ffn_down.bias", {H}, &layer.ffn_down_b)) {
      if (why)
        *why = ld.why;
      return std::nullopt;
    }
  }

  if (!ld.Take("mm.input_norm.weight", {H}, &out.mm_input_norm_w) ||
      !ld.Take("mm.input_norm.bias", {H}, &out.mm_input_norm_b) ||
      !ld.Take("mm.0.weight", {4 * H, P}, &out.mm0_w) ||
      !ld.Take("mm.0.bias", {P}, &out.mm0_b) ||
      !ld.Take("mm.2.weight", {P, P}, &out.mm2_w) ||
      !ld.Take("mm.2.bias", {P}, &out.mm2_b)) {
    if (why)
      *why = ld.why;
    return std::nullopt;
  }
  if (reader.GetTensorCount() != 334) {
    if (why)
      *why = "mmproj has unexpected tensor count " +
             std::to_string(reader.GetTensorCount());
    return std::nullopt;
  }

  return out;
}

std::optional<LingResizedImage> LingPrepareVisionImage(
    const LingVisionConfig& c, std::uint32_t width, std::uint32_t height,
    std::span<const std::uint8_t> rgb, std::string* error,
    std::uint32_t max_side) {
  if (width == 0 || height == 0 ||
      rgb.size() < static_cast<std::size_t>(width) * height * 3) {
    if (error)
      *error = "image has invalid dimensions or buffer";
    return std::nullopt;
  }
  const float max_ratio =
      static_cast<float>(std::max(width, height)) / std::min(width, height);
  if (max_ratio > 200.0f) {
    if (error)
      *error = "image aspect ratio exceeds 200";
    return std::nullopt;
  }
  if (c.image_mean.size() != 3 || c.image_std.size() != 3) {
    if (error)
      *error = "vision config has no RGB normalization";
    return std::nullopt;
  }
  const int align = static_cast<int>(c.patch_size * c.merge_size);
  if (align <= 0) {
    if (error)
      *error = "vision config has invalid patch/merge size";
    return std::nullopt;
  }
  // Pixel budget: 8..4096 tokens -> patch_area = (patch*merge)^2 = 32^2.
  const std::uint64_t patch_area = static_cast<std::uint64_t>(align) * align;
  const std::uint64_t min_pixels = 8 * patch_area;
  const std::uint64_t max_pixels = 46 * 46 * patch_area;  // default max tokens
  const auto [tw, th] =
      SmartResize(width, height, align, min_pixels, max_pixels);
  std::vector<float> src(static_cast<std::size_t>(width) * height * 3);
  for (std::size_t i = 0; i < src.size(); ++i) {
    src[i] = static_cast<float>(rgb[i]);
  }
  LingResizedImage out;
  out.width = static_cast<std::uint32_t>(tw);
  out.height = static_cast<std::uint32_t>(th);
  if (tw == static_cast<int>(width) && th == static_cast<int>(height)) {
    out.rgb = std::move(src);
  } else {
    BicubicResize(src, width, height, 3, &out.rgb, tw, th);
  }
  if (max_side != 0 && (out.width > max_side || out.height > max_side)) {
    std::uint32_t dw = out.width;
    std::uint32_t dh = out.height;
    const std::uint64_t longest = std::max(dw, dh);
    dw = static_cast<std::uint32_t>(
        std::max<std::uint64_t>(align, dw * max_side / longest) / align *
        align);
    dh = static_cast<std::uint32_t>(
        std::max<std::uint64_t>(align, dh * max_side / longest) / align *
        align);
    if (dw != out.width || dh != out.height) {
      LingResizedImage shrunk;
      shrunk.width = dw;
      shrunk.height = dh;
      BicubicResize(out.rgb, static_cast<int>(out.width),
                    static_cast<int>(out.height), 3, &shrunk.rgb,
                    static_cast<int>(dw), static_cast<int>(dh));
      out = std::move(shrunk);
    }
  }
  return out;
}

std::optional<LingVisionOutput> LingVisionEncodePrepared(
    const LingVisionWeights& weights, const LingResizedImage& image,
    std::string* error, const LingVisionObserver& observer) {
  const LingVisionConfig& c = weights.config;
  const std::uint32_t tw = image.width;
  const std::uint32_t th = image.height;
  const int align = static_cast<int>(c.patch_size * c.merge_size);
  if (tw == 0 || th == 0 || tw % static_cast<std::uint32_t>(align) != 0 ||
      th % static_cast<std::uint32_t>(align) != 0 ||
      image.rgb.size() != static_cast<std::size_t>(tw) * th * 3) {
    if (error)
      *error = "resized image is not aligned to patch*merge";
    return std::nullopt;
  }
  if (c.image_mean.size() != 3 || c.image_std.size() != 3) {
    if (error)
      *error = "vision config has no RGB normalization";
    return std::nullopt;
  }
  std::vector<float> resized = image.rgb;
  const std::vector<float>& mean = c.image_mean;
  const std::vector<float>& std = c.image_std;
  for (std::size_t i = 0; i < resized.size(); ++i) {
    const int ch = static_cast<int>(i % 3);
    resized[i] = (resized[i] / 255.0f - mean[ch]) / std[ch];
  }

  const int px = static_cast<int>(tw) / static_cast<int>(c.patch_size);
  const int py = static_cast<int>(th) / static_cast<int>(c.patch_size);
  const std::size_t n_patches = static_cast<std::size_t>(px) * py;
  const std::uint32_t hidden = c.hidden;

  // Patch embedding: sum of the two temporal conv2d slices plus bias.
  std::vector<float> patches(n_patches * hidden, 0.0f);
  for (int r = 0; r < py; ++r) {
    for (int col = 0; col < px; ++col) {
      const std::size_t pidx = static_cast<std::size_t>(r) * px + col;
      float* out = patches.data() + pidx * hidden;
      for (std::uint32_t o = 0; o < hidden; ++o) {
        float acc = weights.patch_bias[o];
        for (int ky = 0; ky < static_cast<int>(c.patch_size); ++ky) {
          for (int kx = 0; kx < static_cast<int>(c.patch_size); ++kx) {
            for (int ci = 0; ci < 3; ++ci) {
              const std::size_t pix =
                  (static_cast<std::size_t>(r * c.patch_size + ky) * tw +
                   col * c.patch_size + kx) *
                      3 +
                  ci;
              const std::size_t kidx =
                  ((static_cast<std::size_t>(o) * 3 + ci) * c.patch_size + ky) *
                      c.patch_size +
                  kx;
              acc += resized[pix] *
                     (weights.patch_embd_0[kidx] + weights.patch_embd_1[kidx]);
            }
          }
        }
        out[o] = acc;
      }
    }
  }

  // Learned position embedding, bilinear-interpolated onto the patch grid and
  // spatial-merge-permuted.
  std::vector<float> pos_embd(n_patches * hidden, 0.0f);
  {
    const std::uint32_t G = weights.num_grid_per_side;
    for (int r = 0; r < py; ++r) {
      for (int col = 0; col < px; ++col) {
        const float hidx =
            static_cast<float>(r) * (G - 1) / std::max(py - 1, 1);
        const float widx =
            static_cast<float>(col) * (G - 1) / std::max(px - 1, 1);
        const int h0 = static_cast<int>(hidx);
        const int w0 = static_cast<int>(widx);
        const int h1 = std::min(h0 + 1, static_cast<int>(G - 1));
        const int w1 = std::min(w0 + 1, static_cast<int>(G - 1));
        const float dh = hidx - h0;
        const float dw = widx - w0;
        const float w00 = (1 - dh) * (1 - dw);
        const float w01 = (1 - dh) * dw;
        const float w10 = dh * (1 - dw);
        const float w11 = dh * dw;
        const std::size_t pidx = static_cast<std::size_t>(r) * px + col;
        float* out = pos_embd.data() + pidx * hidden;
        for (std::uint32_t o = 0; o < hidden; ++o) {
          const auto at = [&](int hh, int ww) {
            return weights.position_embd
                [(static_cast<std::size_t>(hh) * G + ww) * hidden + o];
          };
          out[o] = w00 * at(h0, w0) + w01 * at(h0, w1) + w10 * at(h1, w0) +
                   w11 * at(h1, w1);
        }
      }
    }
  }
  for (std::size_t i = 0; i < patches.size(); ++i) {
    patches[i] += pos_embd[i];
  }

  // Spatial-merge permutation: order the n_patches into merged groups of 2x2
  // with per-group order [TL, TR, BL, BR], before the ViT (as llama.cpp does).
  {
    const int h_div = py / 2;
    const int w_div = px / 2;
    std::vector<float> reordered(n_patches * hidden);
    for (int r0 = 0; r0 < h_div; ++r0) {
      for (int c0 = 0; c0 < w_div; ++c0) {
        for (int r1 = 0; r1 < 2; ++r1) {
          for (int c1 = 0; c1 < 2; ++c1) {
            const int src_r = r0 * 2 + r1;
            const int src_c = c0 * 2 + c1;
            const std::size_t src_idx =
                (static_cast<std::size_t>(src_r) * px + src_c) * hidden;
            const std::size_t dst_idx =
                ((static_cast<std::size_t>(r0) * w_div + c0) * 4 + r1 * 2 +
                 c1) *
                hidden;
            std::memcpy(reordered.data() + dst_idx, patches.data() + src_idx,
                        hidden * sizeof(float));
          }
        }
      }
    }
    patches.swap(reordered);
  }
  if (observer) {
    observer("patch", patches);
  }

  // Per-patch (h, w) grid coordinates in the merged/permuted order, for M-RoPE.
  std::vector<std::uint32_t> pos_h(n_patches), pos_w(n_patches);
  {
    const int h_div = py / 2;
    const int w_div = px / 2;
    for (int r0 = 0; r0 < h_div; ++r0) {
      for (int c0 = 0; c0 < w_div; ++c0) {
        for (int r1 = 0; r1 < 2; ++r1) {
          for (int c1 = 0; c1 < 2; ++c1) {
            const std::size_t idx =
                (static_cast<std::size_t>(r0) * w_div + c0) * 4 + r1 * 2 + c1;
            pos_h[idx] = r0 * 2 + r1;
            pos_w[idx] = c0 * 2 + c1;
          }
        }
      }
    }
  }

  // ViT forward (27 layers).
  std::vector<float> x = std::move(patches);
  const std::uint32_t head_dim = c.head_dim;
  const float kq_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  for (std::uint32_t li = 0; li < c.n_layer; ++li) {
    const LingVisionWeights::Layer& layer = weights.layers[li];
    // Attention: per-patch LayerNorm + qkv projection + M-RoPE.
    std::vector<float> q(n_patches * hidden);
    std::vector<float> k(n_patches * hidden);
    std::vector<float> v(n_patches * hidden);
    for (std::size_t p = 0; p < n_patches; ++p) {
      std::vector<float> normed(hidden);
      std::memcpy(normed.data(), x.data() + p * hidden, hidden * sizeof(float));
      LayerNorm(&normed, layer.ln1_w, layer.ln1_b, c.eps);
      std::vector<float> qkv;
      MatMul(normed, layer.qkv_w, hidden, 3 * hidden, &qkv);
      for (std::size_t i = 0; i < qkv.size(); ++i)
        qkv[i] += layer.qkv_b[i];
      for (std::uint32_t h = 0; h < c.n_head; ++h) {
        const std::size_t base = h * head_dim;
        const std::size_t out_base = p * hidden + h * head_dim;
        for (std::uint32_t d = 0; d < head_dim; ++d) {
          q[out_base + d] = qkv[base + d];
          k[out_base + d] = qkv[hidden + base + d];
          v[out_base + d] = qkv[2 * hidden + base + d];
        }
        std::span<float> qh(q.data() + out_base, head_dim);
        std::span<float> kh(k.data() + out_base, head_dim);
        VisionMrope(qh, head_dim, pos_h[p], pos_w[p]);
        VisionMrope(kh, head_dim, pos_h[p], pos_w[p]);
      }
    }

    // Scaled dot-product attention (full, non-causal), then output projection.
    std::vector<float> attn(n_patches * hidden, 0.0f);
    for (std::uint32_t h = 0; h < c.n_head; ++h) {
      // scores[p][p2] = q[p]·k[p2] * scale, then softmax over p2, then v.
      std::vector<float> scores(n_patches * n_patches);
      for (std::size_t p = 0; p < n_patches; ++p) {
        for (std::size_t p2 = 0; p2 < n_patches; ++p2) {
          float dot = 0.0f;
          const float* qp = q.data() + p * hidden + h * head_dim;
          const float* kp = k.data() + p2 * hidden + h * head_dim;
          for (std::uint32_t d = 0; d < head_dim; ++d)
            dot += qp[d] * kp[d];
          scores[p * n_patches + p2] = dot * kq_scale;
        }
        // softmax
        float m = scores[p * n_patches];
        for (std::size_t p2 = 1; p2 < n_patches; ++p2) {
          m = std::max(m, scores[p * n_patches + p2]);
        }
        float sum = 0.0f;
        for (std::size_t p2 = 0; p2 < n_patches; ++p2) {
          scores[p * n_patches + p2] = std::exp(scores[p * n_patches + p2] - m);
          sum += scores[p * n_patches + p2];
        }
        for (std::size_t p2 = 0; p2 < n_patches; ++p2) {
          scores[p * n_patches + p2] /= sum;
        }
      }
      for (std::size_t p = 0; p < n_patches; ++p) {
        float* out = attn.data() + p * hidden + h * head_dim;
        for (std::uint32_t d = 0; d < head_dim; ++d) {
          float acc = 0.0f;
          for (std::size_t p2 = 0; p2 < n_patches; ++p2) {
            acc += scores[p * n_patches + p2] *
                   v[(p2 * hidden + h * head_dim) + d];
          }
          out[d] = acc;
        }
      }
    }
    std::vector<float> attn_proj(n_patches * hidden);
    for (std::size_t p = 0; p < n_patches; ++p) {
      std::vector<float> one(hidden);
      std::memcpy(one.data(), attn.data() + p * hidden, hidden * sizeof(float));
      std::vector<float> proj;
      MatMul(one, layer.attn_out_w, hidden, hidden, &proj);
      for (std::size_t i = 0; i < hidden; ++i) {
        attn_proj[p * hidden + i] = proj[i] + layer.attn_out_b[i];
      }
    }
    for (std::size_t i = 0; i < x.size(); ++i)
      x[i] += attn_proj[i];

    // FFN: down(gelu(up(x))), applied per patch.
    std::vector<float> ffn_out(n_patches * hidden);
    for (std::size_t p = 0; p < n_patches; ++p) {
      std::vector<float> one(hidden);
      std::memcpy(one.data(), x.data() + p * hidden, hidden * sizeof(float));
      LayerNorm(&one, layer.ln2_w, layer.ln2_b, c.eps);
      std::vector<float> up;
      MatMul(one, layer.ffn_up_w, hidden, c.ffn_dim, &up);
      for (std::size_t i = 0; i < up.size(); ++i) {
        up[i] = Gelu(up[i] + layer.ffn_up_b[i]);
      }
      std::vector<float> down;
      MatMul(up, layer.ffn_down_w, c.ffn_dim, hidden, &down);
      for (std::size_t i = 0; i < hidden; ++i) {
        ffn_out[p * hidden + i] = down[i] + layer.ffn_down_b[i];
      }
    }
    for (std::size_t i = 0; i < x.size(); ++i)
      x[i] += ffn_out[i];
    if (observer) {
      observer("layer" + std::to_string(li), x);
    }
  }

  // Merger norm (per patch), then concat 2x2 -> 4*hidden, then projector.
  const int h_div = py / 2;
  const int w_div = px / 2;
  const std::size_t n_merged = static_cast<std::size_t>(h_div) * w_div;
  std::vector<float> merged(n_merged * 4 * hidden);
  for (std::size_t p = 0; p < n_patches; ++p) {
    std::vector<float> normed(hidden);
    std::memcpy(normed.data(), x.data() + p * hidden, hidden * sizeof(float));
    LayerNorm(&normed, weights.mm_input_norm_w, weights.mm_input_norm_b, c.eps);
    const std::size_t merged_idx = p / 4;
    const std::size_t within = p % 4;
    std::memcpy(merged.data() + merged_idx * (4 * hidden) + within * hidden,
                normed.data(), hidden * sizeof(float));
  }
  if (observer) {
    observer("merged", merged);
  }

  std::vector<float> out_embd(n_merged * c.projection_dim);
  for (std::size_t m = 0; m < n_merged; ++m) {
    const float* patch4 = merged.data() + m * (4 * hidden);
    std::vector<float> mm0(c.projection_dim);
    for (std::uint32_t o = 0; o < c.projection_dim; ++o) {
      float acc = weights.mm0_b[o];
      const float* wrow = weights.mm0_w.data() + o * (4 * hidden);
      for (std::uint32_t i = 0; i < 4 * hidden; ++i)
        acc += patch4[i] * wrow[i];
      mm0[o] = acc;
    }
    for (float& v : mm0)
      v = Gelu(v);
    for (std::uint32_t o = 0; o < c.projection_dim; ++o) {
      float acc = weights.mm2_b[o];
      const float* wrow = weights.mm2_w.data() + o * c.projection_dim;
      for (std::uint32_t i = 0; i < c.projection_dim; ++i)
        acc += mm0[i] * wrow[i];
      out_embd[m * c.projection_dim + o] = acc;
    }
  }

  if (observer) {
    observer("embedding", out_embd);
  }
  LingVisionOutput result;
  result.embeddings = std::move(out_embd);
  result.merged_w = static_cast<std::uint32_t>(w_div);
  result.merged_h = static_cast<std::uint32_t>(h_div);
  return result;
}

std::optional<LingVisionOutput> LingVisionEncode(
    const LingVisionWeights& weights, std::uint32_t width, std::uint32_t height,
    std::span<const std::uint8_t> rgb, std::string* error,
    const LingVisionObserver& observer) {
  auto prepared =
      LingPrepareVisionImage(weights.config, width, height, rgb, error);
  if (!prepared.has_value()) {
    return std::nullopt;
  }
  return LingVisionEncodePrepared(weights, *prepared, error, observer);
}

}  // namespace gufo::models::ling32_air
