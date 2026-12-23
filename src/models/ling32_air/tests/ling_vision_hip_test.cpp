// HIP/CPU vision encoder parity and mmproj tests.
//
// Oracle mode (requires GUFO_LING32_MMPROJ and GUFO_LING32_MMPROJ_IMAGE, and
// optionally GUFO_LING32_MMPROJ_REF) compares the HIP LING3VL tower and
// projector stage by stage against the CPU reference and the llama.cpp mtmd
// embeddings dump.
//
// Usage:
//   GUFO_LING32_MMPROJ=mmproj.gguf \
//   GUFO_LING32_MMPROJ_IMAGE=/tmp/image.ppm \
//   GUFO_LING32_MMPROJ_REF=/tmp/ling_vis_ref \
//   ling32_vision_hip_test

#include "src/models/ling32_air/ling_vision_hip.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "src/models/ling32_air/ling_vision.hpp"

namespace {

using namespace gufo::models::ling32_air;

int failures = 0;

void Check(bool ok, const std::string& what) {
  if (ok) {
    std::printf("PASS  %s\n", what.c_str());
  } else {
    std::printf("FAIL  %s\n", what.c_str());
    ++failures;
  }
}

struct PpmImage {
  int width = 0;
  int height = 0;
  std::vector<unsigned char> rgb;
};

bool ReadPpm(const std::string& path, PpmImage* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    return false;
  }
  std::string magic;
  f >> magic;
  if (magic != "P6") {
    return false;
  }
  int maxval = 0;
  f >> std::ws;
  if (f.peek() == '#') {
    std::string line;
    std::getline(f, line);
  }
  f >> out->width >> out->height >> maxval;
  f.get();
  if (maxval != 255 || out->width <= 0 || out->height <= 0) {
    return false;
  }
  out->rgb.resize(static_cast<std::size_t>(out->width) * out->height * 3);
  f.read(reinterpret_cast<char*>(out->rgb.data()),
         static_cast<std::streamsize>(out->rgb.size()));
  return f.gcount() == static_cast<std::streamsize>(out->rgb.size());
}

struct Diff {
  float max_abs{0.0f};
  float mean_abs{0.0f};
  float max_value{0.0f};
  double cosine{1.0};
  bool finite{true};
};

Diff Compare(const std::vector<float>& a, const std::vector<float>& b) {
  Diff diff;
  if (a.size() != b.size()) {
    diff.finite = false;
    diff.max_abs = INFINITY;
    return diff;
  }
  double dot = 0.0, na = 0.0, nb = 0.0;
  double sum = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      diff.finite = false;
      continue;
    }
    const float d = std::fabs(a[i] - b[i]);
    diff.max_abs = std::max(diff.max_abs, d);
    diff.max_value = std::max(diff.max_value, std::fabs(a[i]));
    sum += d;
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  diff.mean_abs = a.empty()
                      ? 0.0f
                      : static_cast<float>(sum / static_cast<double>(a.size()));
  diff.cosine = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 1.0;
  return diff;
}

}  // namespace

int main() {
  const char* mmproj = std::getenv("GUFO_LING32_MMPROJ");
  if (mmproj == nullptr || *mmproj == '\0') {
    std::printf("ling32_vision_hip_test: GUFO_LING32_MMPROJ unset, skipping\n");
    return 77;
  }
  std::string error;
  auto encoder = LingHipVisionEncoder::Open(mmproj, 2560, &error);
  Check(encoder != nullptr, "mmproj loads completely: " + error);
  if (!encoder) {
    return 1;
  }
  Check(encoder->config().projection_dim == 2560 &&
            encoder->config().n_layer == 27 &&
            encoder->config().hidden == 1152 &&
            encoder->config().patch_size == 16 &&
            encoder->config().merge_size == 2,
        "mmproj metadata matches LING3VL");
  Check(encoder->identity().size() == 64 && encoder->ResidentBytes() > 0,
        "mmproj identity and resident weights are present");

  // Unsupported configurations and invalid inputs are refused.
  {
    std::string reason;
    auto wrong_width = LingHipVisionEncoder::Open(mmproj, 5120, &reason);
    Check(!wrong_width && !reason.empty(), "wrong projection width refused");
    std::string missing_reason;
    auto missing = LingHipVisionEncoder::Open("/nonexistent/mmproj.gguf", 2560,
                                              &missing_reason);
    Check(!missing && !missing_reason.empty(), "missing mmproj refused");
  }
  {
    LingResizedImage invalid;
    invalid.width = 100;
    invalid.height = 99;
    invalid.rgb.assign(100 * 99 * 3, 0.0f);
    bool threw = false;
    try {
      (void)encoder->Encode(invalid);
    } catch (const std::exception&) {
      threw = true;
    }
    Check(threw, "unaligned resized image refused");
  }

  const char* image_path = std::getenv("GUFO_LING32_MMPROJ_IMAGE");
  if (image_path == nullptr || *image_path == '\0') {
    std::printf(
        "ling32_vision_hip_test: GUFO_LING32_MMPROJ_IMAGE unset, ending\n");
    return failures == 0 ? 0 : 1;
  }
  PpmImage img;
  if (!ReadPpm(image_path, &img)) {
    std::fprintf(stderr, "failed to read image %s\n", image_path);
    return 1;
  }
  auto resized = LingPrepareVisionImage(encoder->config(), img.width,
                                        img.height, img.rgb, &error);
  Check(resized.has_value(), "image resized for both encoders: " + error);
  if (!resized) {
    return 1;
  }
  std::printf("image %dx%d -> %ux%u\n", img.width, img.height, resized->width,
              resized->height);

  std::string reader_error;
  auto reader = gufo::core::GgufReader::OpenFile(mmproj, &reader_error);
  if (!reader) {
    std::fprintf(stderr, "open mmproj failed: %s\n", reader_error.c_str());
    return 1;
  }
  auto cpu_weights = LingVisionWeights::Bind(*reader, &reader_error);
  if (!cpu_weights) {
    std::fprintf(stderr, "cpu bind failed: %s\n", reader_error.c_str());
    return 1;
  }

  std::map<std::string, std::vector<float>> cpu_stages;
  std::map<std::string, std::vector<float>> hip_stages;
  auto cpu_out = LingVisionEncodePrepared(
      *cpu_weights, *resized, &error,
      [&](std::string_view stage, std::span<const float> values) {
        cpu_stages[std::string(stage)].assign(values.begin(), values.end());
      });
  Check(cpu_out.has_value(), "CPU reference encode succeeded");
  auto hip_out = encoder->Encode(
      *resized, [&](std::string_view stage, std::span<const float> values) {
        hip_stages[std::string(stage)].assign(values.begin(), values.end());
      });
  Check(hip_out != nullptr, "HIP encoder succeeded");
  if (!cpu_out || !hip_out) {
    return 1;
  }
  Check(cpu_stages.size() == 30 && hip_stages.size() == 30,
        "30 observed stages (patch, 27 layers, merged, embedding)");

  float worst_layer_abs = 0.0f;
  float worst_layer_rel = 0.0f;
  for (std::size_t layer = 0; layer < 27; ++layer) {
    const std::string name = "layer" + std::to_string(layer);
    if (!cpu_stages.contains(name) || !hip_stages.contains(name)) {
      failures++;
      continue;
    }
    const auto diff = Compare(cpu_stages[name], hip_stages[name]);
    const float relative = diff.max_abs / std::max(1.0f, diff.max_value);
    worst_layer_abs = std::max(worst_layer_abs, diff.max_abs);
    worst_layer_rel = std::max(worst_layer_rel, relative);
    if (!diff.finite || relative > 1e-3f) {
      std::printf("FAIL  %s max|d|=%g relative=%g\n", name.c_str(),
                  diff.max_abs, relative);
      ++failures;
    }
  }
  std::printf(
      "encoder layers CPU vs HIP: worst max|d| = %.6g, worst relative = "
      "%.6g\n",
      worst_layer_abs, worst_layer_rel);
  Check(worst_layer_rel <= 1e-3f,
        "all 27 ViT layers match CPU reference (relative <= 1e-3)");

  const auto merged_diff = Compare(cpu_stages["merged"], hip_stages["merged"]);
  std::printf("merger norm CPU vs HIP: max|d| = %.6g mean|d| = %.6g\n",
              merged_diff.max_abs, merged_diff.mean_abs);
  Check(merged_diff.finite && merged_diff.max_abs <= 5e-3f,
        "merger norm matches CPU reference");

  const auto emb_diff =
      Compare(cpu_stages["embedding"], hip_stages["embedding"]);
  std::printf(
      "projector CPU vs HIP: max|d| = %.6g mean|d| = %.6g cosine = %.8f\n",
      emb_diff.max_abs, emb_diff.mean_abs, emb_diff.cosine);
  Check(
      emb_diff.finite && emb_diff.max_abs <= 1e-2f && emb_diff.cosine > 0.9999,
      "projector output matches CPU reference");

  Check(cpu_stages["patch"].size() ==
                static_cast<std::size_t>(resized->width / 16) *
                    (resized->height / 16) * 1152 &&
            hip_stages["patch"].size() == cpu_stages["patch"].size(),
        "patch stage shape matches");

  const auto output_diff = Compare(cpu_out->embeddings, hip_out->values);
  Check(hip_out->rows == (resized->width / 32) * (resized->height / 32) &&
            hip_out->width == 2560 && output_diff.finite &&
            output_diff.max_abs <= 1e-2f && output_diff.cosine > 0.9999,
        "HIP embeddings match CPU output");

  if (const char* ref = std::getenv("GUFO_LING32_MMPROJ_REF");
      ref != nullptr && *ref != '\0') {
    std::ifstream ref_file(std::string(ref) + "/embeddings.f32",
                           std::ios::binary);
    ref_file.seekg(0, std::ios::end);
    const std::streamsize bytes = ref_file.tellg();
    ref_file.seekg(0, std::ios::beg);
    std::vector<float> ref_embd(static_cast<std::size_t>(bytes) /
                                sizeof(float));
    ref_file.read(reinterpret_cast<char*>(ref_embd.data()), bytes);
    const auto oracle_diff = Compare(hip_out->values, ref_embd);
    std::printf(
        "HIP vs llama.cpp mtmd oracle: max|d| = %.6g mean|d| = %.6g "
        "cosine = %.8f\n",
        oracle_diff.max_abs, oracle_diff.mean_abs, oracle_diff.cosine);
    Check(oracle_diff.finite && oracle_diff.max_abs < 0.05f &&
              oracle_diff.cosine > 0.999,
          "HIP vision embeddings match llama.cpp mtmd oracle");
  }

  // Cancellation after the encoder starts is reported cleanly.
  {
    int calls = 0;
    bool cancelled = false;
    try {
      (void)encoder->Encode(*resized, {}, [&] {
        ++calls;
        return calls > 3;
      });
    } catch (const std::exception&) {
      cancelled = true;
    }
    Check(cancelled, "vision encode cancellation stops the pass");
  }

  return failures == 0 ? 0 : 1;
}
