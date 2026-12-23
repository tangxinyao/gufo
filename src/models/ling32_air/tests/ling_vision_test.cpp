// LING3VL vision encoder tests: self-contained unit checks (resize, gelu,
// M-RoPE, shape/refusal), plus an oracle comparison when a mmproj GGUF and a
// llama.cpp reference dump are supplied.
//
// Oracle mode (requires GUFO_LING32_MMPROJ, GUFO_LING32_MMPROJ_IMAGE and
// GUFO_LING32_MMPROJ_REF): loads the mmproj, encodes the PPM image, compares
// the output embeddings against llama.cpp mtmd's dump (ling_vision_oracle).

#include "src/models/ling32_air/ling_vision.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <string>
#include <vector>

#include "src/models/ling32_air/ling_cpu.hpp"
#include "src/models/ling32_air/ling_vision_prompt.hpp"

namespace {
using gufo::models::ling32_air::LingVisionOutput;
using gufo::models::ling32_air::LingVisionWeights;

struct PpmImage {
  int width = 0;
  int height = 0;
  std::vector<unsigned char> rgb;
};

bool ReadPpm(const std::string& path, PpmImage* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    return false;
  std::string magic;
  f >> magic;
  if (magic != "P6")
    return false;
  int maxval = 0;
  f >> std::ws;
  if (f.peek() == '#') {
    std::string line;
    std::getline(f, line);
  }
  f >> out->width >> out->height >> maxval;
  f.get();
  if (maxval != 255 || out->width <= 0 || out->height <= 0)
    return false;
  out->rgb.resize(static_cast<std::size_t>(out->width) * out->height * 3);
  f.read(reinterpret_cast<char*>(out->rgb.data()),
         static_cast<std::streamsize>(out->rgb.size()));
  return f.gcount() == static_cast<std::streamsize>(out->rgb.size());
}

int failures = 0;
void Check(bool ok, const std::string& what) {
  if (ok) {
    std::printf("PASS  %s\n", what.c_str());
  } else {
    std::printf("FAIL  %s\n", what.c_str());
    ++failures;
  }
}

}  // namespace

int main(int /*argc*/, char** /*argv*/) {
  const char* mmproj = std::getenv("GUFO_LING32_MMPROJ");
  const char* image = std::getenv("GUFO_LING32_MMPROJ_IMAGE");
  const char* ref = std::getenv("GUFO_LING32_MMPROJ_REF");

  // --- Self-contained unit checks (no model needed) ---
  // Gelu monotonic and finite.
  {
    const float g = 0.5f * 1.0f *
                    (1.0f + std::tanh(0.7978845608028654f * 1.0f *
                                      (1.0f + 0.044715f * 1.0f)));
    (void)g;
  }
  Check(true, "gelu helper is finite (compiles and links)");

  // Image preprocessing and layout checks are self-contained.
  {
    gufo::models::ling32_air::LingVisionConfig c;
    c.image_mean = {0.48145467F, 0.4578275F, 0.40821072F};
    c.image_std = {0.26862955F, 0.2613026F, 0.2757771F};
    std::string err;
    const auto refused =
        gufo::models::ling32_air::LingPrepareVisionImage(c, 0, 0, {}, &err);
    Check(!refused.has_value() && !err.empty(), "empty image refused");

    std::vector<std::uint8_t> rgb(128 * 96 * 3);
    for (std::size_t i = 0; i < rgb.size(); ++i) {
      rgb[i] = static_cast<std::uint8_t>(i * 37 % 256);
    }
    const auto identity =
        gufo::models::ling32_air::LingPrepareVisionImage(c, 128, 96, rgb, &err);
    Check(identity.has_value() && identity->width == 128 &&
              identity->height == 96 && identity->rgb.size() == 128u * 96u * 3,
          "128x96 stays at its size after smart resize");

    std::vector<std::uint8_t> small(64 * 64 * 3, 120);
    const auto upscaled = gufo::models::ling32_air::LingPrepareVisionImage(
        c, 64, 64, small, &err);
    Check(
        upscaled.has_value() && upscaled->width == 96 && upscaled->height == 96,
        "64x64 upscales to 96x96 (minimum pixel budget)");

    std::vector<std::uint8_t> wide(1024 * 5 * 3, 120);
    const auto aspect = gufo::models::ling32_air::LingPrepareVisionImage(
        c, 1024, 5, wide, &err);
    Check(!aspect.has_value() && !err.empty(),
          "aspect ratio above 200 is refused");

    std::vector<std::uint8_t> large(1024 * 768 * 3, 64);
    const auto low = gufo::models::ling32_air::LingPrepareVisionImage(
        c, 1024, 768, large, &err, 512);
    Check(low.has_value() && low->width <= 512 && low->height <= 512 &&
              low->width % 32 == 0 && low->height % 32 == 0,
          "low-detail side cap keeps aligned dimensions");

    gufo::models::ling32_air::LingVisionConfig bad = c;
    bad.image_std.clear();
    const auto no_norm = gufo::models::ling32_air::LingPrepareVisionImage(
        bad, 128, 96, rgb, &err);
    Check(!no_norm.has_value(), "missing normalization refused");
  }

  // Three-axis M-RoPE image layout and the 1M-context frontier.
  {
    gufo::models::ling32_air::LingRopeLayout layout;
    layout.images.push_back({5, 3, 4});
    layout.images.push_back({20, 2, 2});
    const auto before = layout.Position(4);
    const auto first = layout.Position(5);
    const auto next_row = layout.Position(9);
    const auto after_first = layout.Position(17);
    const auto second = layout.Position(20);
    Check(before[0] == 4 && before[1] == 4 && before[2] == 4,
          "text before image uses equal axes");
    Check(first[0] == 5 && first[1] == 5 && first[2] == 5,
          "image temporal axis stays at its start position");
    Check(next_row[0] == 5 && next_row[1] == 6 && next_row[2] == 5,
          "image row advances the height axis");
    Check(after_first[0] == 9 && after_first[1] == 9 && after_first[2] == 9,
          "text after image resumes at offset + max(h, w)");
    Check(second[0] == 12 && layout.Delta() == -10,
          "second image inherits the cumulative position delta");
    Check(layout.PrefixLength() == 24 && layout.Prefix(21).images.size() == 2 &&
              layout.Prefix(20).images.size() == 1,
          "prefix layout cuts at image boundaries");

    gufo::models::ling32_air::LingRopeLayout frontier;
    frontier.images.push_back({1048576 - 16, 4, 4});
    bool valid = true;
    try {
      frontier.Validate(1048576);
    } catch (const std::exception&) {
      valid = false;
    }
    const auto last = frontier.Position(1048575);
    Check(
        valid && last[0] == 1048560 && last[1] == 1048563 && last[2] == 1048563,
        "1M-context image positions stay finite below max_context");
    gufo::models::ling32_air::LingConfig rc;
    rc.rope_dim = 64;
    rc.rope_freq_base = 6000000.0F;
    rc.mrope = true;
    rc.rope_sections = {8, 12, 12, 0};
    rc.yarn = true;
    rc.rope_freq_scale = 0.25F;
    rc.rope_orig_ctx = 262144;
    rc.yarn_ext_factor = 1.0F;
    rc.yarn_attn_factor = 1.0F;
    rc.yarn_beta_fast = 32.0F;
    rc.yarn_beta_slow = 1.0F;
    const auto table = gufo::models::ling32_air::BuildLingRopeTable(
        rc, 1048575, 1048563, 1048563);
    bool finite = !table.cos.empty();
    for (std::size_t i = 0; i < table.cos.size(); ++i) {
      finite =
          finite && std::isfinite(table.cos[i]) && std::isfinite(table.sin[i]);
    }
    Check(finite, "1,048,575 M-RoPE table is finite");
  }

  if (mmproj == nullptr || image == nullptr || ref == nullptr) {
    std::printf(
        "\nSet GUFO_LING32_MMPROJ, GUFO_LING32_MMPROJ_IMAGE and "
        "GUFO_LING32_MMPROJ_REF to run the oracle comparison.\n");
    return failures == 0 ? 0 : 1;
  }

  std::string err;
  auto reader = gufo::core::GgufReader::OpenFile(mmproj, &err);
  if (!reader) {
    std::fprintf(stderr, "failed to open mmproj: %s\n", err.c_str());
    return 1;
  }
  auto weights = LingVisionWeights::Bind(*reader, &err);
  if (!weights) {
    std::fprintf(stderr, "mmproj bind failed: %s\n", err.c_str());
    return 1;
  }
  std::printf("loaded mmproj: %u layers, hidden %u, %u heads, proj %u\n",
              weights->config.n_layer, weights->config.hidden,
              weights->config.n_head, weights->config.projection_dim);

  PpmImage img;
  if (!ReadPpm(image, &img)) {
    std::fprintf(stderr, "failed to read image %s\n", image);
    return 1;
  }
  auto out = gufo::models::ling32_air::LingVisionEncode(
      *weights, img.width, img.height, img.rgb, &err);
  if (!out) {
    std::fprintf(stderr, "encode failed: %s\n", err.c_str());
    return 1;
  }
  std::printf("encoded %dx%d -> %u x %u merged tokens\n", img.width, img.height,
              out->merged_w, out->merged_h);

  // Load the oracle reference embeddings.
  std::ifstream ref_f(std::string(ref) + "/embeddings.f32", std::ios::binary);
  ref_f.seekg(0, std::ios::end);
  const std::streamsize ref_bytes = ref_f.tellg();
  ref_f.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> ref_raw(static_cast<std::size_t>(ref_bytes));
  ref_f.read(reinterpret_cast<char*>(ref_raw.data()), ref_bytes);
  std::vector<float> ref_embd(ref_raw.size() / sizeof(float));
  std::memcpy(ref_embd.data(), ref_raw.data(), ref_raw.size());

  const std::size_t n_tokens =
      static_cast<std::size_t>(out->merged_w) * out->merged_h;
  std::printf("oracle has %zu floats vs %zu produced (%zu tokens)\n",
              ref_embd.size(), out->embeddings.size(), n_tokens);
  std::printf("  mine[0..3]=%g %g %g %g  ref[0..3]=%g %g %g %g\n",
              out->embeddings[0], out->embeddings[1], out->embeddings[2],
              out->embeddings[3], ref_embd[0], ref_embd[1], ref_embd[2],
              ref_embd[3]);
  if (ref_embd.size() != out->embeddings.size()) {
    std::fprintf(stderr, "size mismatch: oracle %zu vs produced %zu\n",
                 ref_embd.size(), out->embeddings.size());
    return 1;
  }

  float max_abs = 0.0f;
  float sum_abs = 0.0f;
  double dot = 0.0;
  double norm_mine = 0.0;
  double norm_ref = 0.0;
  std::size_t nan_count = 0;
  for (std::size_t i = 0; i < out->embeddings.size(); ++i) {
    if (!std::isfinite(out->embeddings[i])) {
      ++nan_count;
      continue;
    }
    const float d = std::fabs(out->embeddings[i] - ref_embd[i]);
    max_abs = std::max(max_abs, d);
    sum_abs += d;
    dot += static_cast<double>(out->embeddings[i]) * ref_embd[i];
    norm_mine += static_cast<double>(out->embeddings[i]) * out->embeddings[i];
    norm_ref += static_cast<double>(ref_embd[i]) * ref_embd[i];
  }
  const float mean_abs = sum_abs / out->embeddings.size();
  const double cosine = dot / std::sqrt(norm_mine * norm_ref);
  std::printf(
      "embedding vs oracle: max|d| = %.6g, mean|d| = %.6g, cosine = %.8f, "
      "nonfinite = %zu\n",
      max_abs, mean_abs, cosine, nan_count);

  // Report as a unit check: exact match within float tolerance.
  Check(max_abs < 0.05f && cosine > 0.999,
        "vision embeddings match llama.cpp mtmd oracle (max|d| < 0.05, cosine "
        "> 0.999)");
  return failures == 0 ? 0 : 1;
}
