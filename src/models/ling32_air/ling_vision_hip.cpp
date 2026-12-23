#include "src/models/ling32_air/ling_vision_hip.hpp"

#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/sha256.hpp>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/models/ling32_air/kernels/ling_vision_kernels.hpp"

namespace gufo::models::ling32_air {
namespace {

void CheckHip(hipError_t error, const char* what) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string("ling32_air vision: ") + what + ": " +
                             hipGetErrorString(error));
  }
}

void CheckBlas(hipblasStatus_t status, const char* what) {
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("ling32_air vision hipBLAS: ") + what +
                             " failed with status " +
                             std::to_string(static_cast<int>(status)));
  }
}

struct DeviceAllocation {
  void* data{nullptr};
  std::size_t bytes{0};
  DeviceAllocation() = default;
  DeviceAllocation(void* ptr, std::size_t size) : data(ptr), bytes(size) {}
  ~DeviceAllocation() {
    if (data != nullptr) {
      (void)hipFree(data);
    }
  }
  DeviceAllocation(const DeviceAllocation&) = delete;
  DeviceAllocation& operator=(const DeviceAllocation&) = delete;
  DeviceAllocation(DeviceAllocation&& other) noexcept
      : data(std::exchange(other.data, nullptr)),
        bytes(std::exchange(other.bytes, 0)) {}
  DeviceAllocation& operator=(DeviceAllocation&& other) noexcept {
    if (this != &other) {
      if (data != nullptr) {
        (void)hipFree(data);
      }
      data = std::exchange(other.data, nullptr);
      bytes = std::exchange(other.bytes, 0);
    }
    return *this;
  }
  template<typename T>
  T* As() const noexcept {
    return static_cast<T*>(data);
  }
};

struct DevLayer {
  const float* qkv_w{nullptr};
  const float* qkv_b{nullptr};
  const float* attn_out_w{nullptr};
  const float* attn_out_b{nullptr};
  const float* ln1_w{nullptr};
  const float* ln1_b{nullptr};
  const float* ln2_w{nullptr};
  const float* ln2_b{nullptr};
  const float* ffn_up_w{nullptr};
  const float* ffn_up_b{nullptr};
  const float* ffn_down_w{nullptr};
  const float* ffn_down_b{nullptr};
};

}  // namespace

struct LingHipVisionEncoder::Impl {
  LingVisionConfig config;
  std::string identity;
  std::size_t resident_bytes{0};
  unsigned num_grid_per_side{48};

  std::unique_ptr<core::GgufReader> reader;
  hipStream_t stream{nullptr};
  hipblasHandle_t blas{nullptr};
  mutable std::mutex encode_mu;

  std::vector<DeviceAllocation> allocations;

  const float* patch_w{nullptr};
  const float* patch_bias{nullptr};
  const float* position_embd{nullptr};
  std::vector<DevLayer> layers;
  const float* mm_input_norm_w{nullptr};
  const float* mm_input_norm_b{nullptr};
  const float* mm0_w{nullptr};
  const float* mm0_b{nullptr};
  const float* mm2_w{nullptr};
  const float* mm2_b{nullptr};

  Impl(const std::string& path, std::uint32_t output_width) {
    std::string error;
    reader = core::GgufReader::OpenFile(path, &error);
    if (!reader) {
      throw std::invalid_argument(error.empty() ? "cannot open mmproj" : error);
    }
    auto metadata_string = [&](const char* key) -> std::string {
      const auto value = reader->GetMetadataString(key);
      return value ? std::string(*value) : std::string{};
    };
    auto metadata_uint = [&](const char* key) -> std::uint64_t {
      const auto value = reader->GetMetadataUint64(key);
      return value.value_or(0);
    };
    auto require_uint = [&](const char* key, std::uint64_t expected) {
      const auto actual = metadata_uint(key);
      if (actual != expected) {
        throw std::invalid_argument(std::string("mmproj ") + key +
                                    " mismatch: got " + std::to_string(actual));
      }
    };
    if (metadata_string("general.architecture") != "clip" ||
        metadata_string("general.type") != "mmproj" ||
        metadata_string("clip.projector_type") != "ling3vl" ||
        reader->GetMetadataBool("clip.has_vision_encoder") != true ||
        reader->GetMetadataBool("clip.use_gelu") != true) {
      throw std::invalid_argument(
          "mmproj is not a Ling-3.2-air LING3VL sidecar");
    }
    require_uint("clip.vision.projection_dim", output_width);
    require_uint("clip.vision.image_size", 768);
    require_uint("clip.vision.patch_size", 16);
    require_uint("clip.vision.embedding_length", 1152);
    require_uint("clip.vision.feed_forward_length", 4304);
    require_uint("clip.vision.block_count", 27);
    require_uint("clip.vision.attention.head_count", 16);
    require_uint("clip.vision.spatial_merge_size", 2);
    const auto eps =
        reader->GetMetadataFloat32("clip.vision.attention.layer_norm_epsilon");
    if (!eps || std::fabs(*eps - 1e-6F) > 1e-7F) {
      throw std::invalid_argument("unsupported Ling vision layer norm epsilon");
    }
    const auto* mean_meta = reader->FindMetadata("clip.vision.image_mean");
    const auto* std_meta = reader->FindMetadata("clip.vision.image_std");
    const auto* mean = mean_meta
                           ? std::get_if<std::vector<double>>(&mean_meta->value)
                           : nullptr;
    const auto* standard =
        std_meta ? std::get_if<std::vector<double>>(&std_meta->value) : nullptr;
    if (!mean || !standard || mean->size() != 3 || standard->size() != 3) {
      throw std::invalid_argument("mmproj lacks RGB image normalization");
    }
    for (double value : *standard) {
      if (!(value > 0.0)) {
        throw std::invalid_argument("mmproj has invalid image_std");
      }
    }

    std::string bind_error;
    auto weights = LingVisionWeights::Bind(*reader, &bind_error);
    if (!weights.has_value()) {
      throw std::invalid_argument("invalid Ling vision mmproj: " + bind_error);
    }
    config = weights->config;
    if (config.projection_dim != output_width || config.patch_size != 16 ||
        config.merge_size != 2 || config.hidden != 1152 ||
        config.n_head != 16 || config.head_dim != 72 || config.n_layer != 27 ||
        config.ffn_dim != 4304) {
      throw std::invalid_argument("unsupported Ling vision geometry");
    }
    num_grid_per_side = weights->num_grid_per_side;

    // Hash the mapped mmproj regions before releasing the mapping.
    {
      crypto::Sha256Hasher hasher;
      for (const auto& region : reader->GetMappedRegions()) {
        hasher.Update(std::span(static_cast<const std::uint8_t*>(region.data),
                                region.size));
      }
      identity = hasher.FinishHex();
    }

    CheckHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking),
             "create stream");
    CheckBlas(hipblasCreate(&blas), "create handle");
    CheckBlas(hipblasSetStream(blas, stream), "set stream");

    const auto upload = [&](const std::vector<float>& host) -> const float* {
      const std::size_t bytes =
          std::max<std::size_t>(1, host.size() * sizeof(float));
      void* ptr = nullptr;
      CheckHip(hipMalloc(&ptr, bytes), "weight alloc");
      allocations.emplace_back(ptr, bytes);
      if (!host.empty()) {
        CheckHip(hipMemcpyAsync(ptr, host.data(), host.size() * sizeof(float),
                                hipMemcpyHostToDevice, stream),
                 "weight upload");
      }
      resident_bytes += bytes;
      return static_cast<const float*>(ptr);
    };

    std::vector<float> combined_patch(weights->patch_embd_0.size());
    for (std::size_t i = 0; i < combined_patch.size(); ++i) {
      combined_patch[i] = weights->patch_embd_0[i] + weights->patch_embd_1[i];
    }
    patch_w = upload(combined_patch);
    patch_bias = upload(weights->patch_bias);
    position_embd = upload(weights->position_embd);
    layers.resize(weights->layers.size());
    for (std::size_t i = 0; i < weights->layers.size(); ++i) {
      const auto& source = weights->layers[i];
      DevLayer& target = layers[i];
      target.qkv_w = upload(source.qkv_w);
      target.qkv_b = upload(source.qkv_b);
      target.attn_out_w = upload(source.attn_out_w);
      target.attn_out_b = upload(source.attn_out_b);
      target.ln1_w = upload(source.ln1_w);
      target.ln1_b = upload(source.ln1_b);
      target.ln2_w = upload(source.ln2_w);
      target.ln2_b = upload(source.ln2_b);
      target.ffn_up_w = upload(source.ffn_up_w);
      target.ffn_up_b = upload(source.ffn_up_b);
      target.ffn_down_w = upload(source.ffn_down_w);
      target.ffn_down_b = upload(source.ffn_down_b);
    }
    mm_input_norm_w = upload(weights->mm_input_norm_w);
    mm_input_norm_b = upload(weights->mm_input_norm_b);
    mm0_w = upload(weights->mm0_w);
    mm0_b = upload(weights->mm0_b);
    mm2_w = upload(weights->mm2_w);
    mm2_b = upload(weights->mm2_b);
    CheckHip(hipStreamSynchronize(stream), "weight sync");

    weights.reset();
    reader.reset();
  }

  ~Impl() {
    if (stream != nullptr) {
      (void)hipStreamSynchronize(stream);
    }
    allocations.clear();
    if (blas != nullptr) {
      (void)hipblasDestroy(blas);
    }
    if (stream != nullptr) {
      (void)hipStreamDestroy(stream);
    }
  }

  void Gemm(const float* weight, const float* input, float* output,
            unsigned rows, unsigned out, unsigned in) {
    constexpr float alpha = 1.0F;
    constexpr float beta = 0.0F;
    CheckBlas(hipblasSgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out, rows, in,
                           &alpha, weight, in, input, in, &beta, output, out),
              "gemm");
  }

  void CopyToHost(const float* source, float* destination, std::size_t count) {
    if (count == 0) {
      return;
    }
    CheckHip(hipMemcpyAsync(destination, source, count * sizeof(float),
                            hipMemcpyDeviceToHost, stream),
             "observer copy");
    CheckHip(hipStreamSynchronize(stream), "observer sync");
  }
};

LingHipVisionEncoder::LingHipVisionEncoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
LingHipVisionEncoder::~LingHipVisionEncoder() = default;

// Fix up device frees: DeviceAllocation owns memory and frees in its
// destructor. The Impl destructor clears the vector after the stream is
// synchronized.

std::shared_ptr<LingHipVisionEncoder> LingHipVisionEncoder::Open(
    const std::string& mmproj_path, std::uint32_t output_width,
    std::string* error) {
  try {
    return std::shared_ptr<LingHipVisionEncoder>(new LingHipVisionEncoder(
        std::make_unique<Impl>(mmproj_path, output_width)));
  } catch (const std::exception& exception) {
    if (error != nullptr) {
      *error = exception.what();
    }
    return nullptr;
  }
}

const LingVisionConfig& LingHipVisionEncoder::config() const noexcept {
  return impl_->config;
}
const std::string& LingHipVisionEncoder::identity() const noexcept {
  return impl_->identity;
}
std::size_t LingHipVisionEncoder::ResidentBytes() const noexcept {
  return impl_->resident_bytes;
}

std::shared_ptr<const LingVisionEncoded> LingHipVisionEncoder::Encode(
    const LingResizedImage& image, const LingVisionObserver& observer,
    const std::function<bool()>& cancelled) const {
  const std::lock_guard lock(impl_->encode_mu);
  const auto check_cancel = [&] {
    if (cancelled && cancelled()) {
      throw std::runtime_error("vision encoding cancelled");
    }
  };
  check_cancel();
  const auto& c = impl_->config;
  const std::uint32_t align = c.patch_size * c.merge_size;
  if (image.width == 0 || image.height == 0 || image.width > 46 * 32 ||
      image.height > 46 * 32 || image.width % align != 0 ||
      image.height % align != 0 ||
      image.rgb.size() !=
          static_cast<std::size_t>(image.width) * image.height * 3) {
    throw std::invalid_argument(
        "HIP vision encoder requires aligned resized RGB pixels");
  }
  const unsigned grid_w = image.width / c.patch_size;
  const unsigned grid_h = image.height / c.patch_size;
  const unsigned n_patches = grid_w * grid_h;
  const unsigned n_merged = n_patches / 4;
  if (n_patches == 0 || n_merged == 0) {
    throw std::invalid_argument("image produced no patches");
  }
  const unsigned hidden = c.hidden;
  const unsigned ffn = c.ffn_dim;
  const unsigned projection = c.projection_dim;
  const unsigned heads = c.n_head;
  const unsigned head_dim = c.head_dim;
  const unsigned patch_dim = 3 * c.patch_size * c.patch_size;
  const unsigned merged_in = 4 * hidden;

  struct Buffers {
    std::vector<DeviceAllocation> list;
    DeviceAllocation& Add(std::size_t count) {
      void* ptr = nullptr;
      const std::size_t bytes = std::max<std::size_t>(1, count * sizeof(float));
      CheckHip(hipMalloc(&ptr, bytes), "scratch alloc");
      list.emplace_back(ptr, bytes);
      return list.back();
    }
  } buffers;
  auto* pixels = buffers.Add(image.rgb.size()).As<float>();
  auto* patches =
      buffers.Add(static_cast<std::size_t>(n_patches) * patch_dim).As<float>();
  auto* hidden_buf =
      buffers.Add(static_cast<std::size_t>(n_patches) * hidden).As<float>();
  auto* normed =
      buffers.Add(static_cast<std::size_t>(n_patches) * hidden).As<float>();
  auto* qkv_work =
      buffers.Add(static_cast<std::size_t>(n_patches) * 3 * hidden).As<float>();
  auto* q_buf =
      buffers.Add(static_cast<std::size_t>(n_patches) * hidden).As<float>();
  auto* k_buf =
      buffers.Add(static_cast<std::size_t>(n_patches) * hidden).As<float>();
  auto* v_buf =
      buffers.Add(static_cast<std::size_t>(n_patches) * hidden).As<float>();
  auto* attn =
      buffers.Add(static_cast<std::size_t>(n_patches) * hidden).As<float>();
  auto* ffn_work =
      buffers.Add(static_cast<std::size_t>(n_patches) * ffn).As<float>();
  auto* ffn_act =
      buffers.Add(static_cast<std::size_t>(n_patches) * ffn).As<float>();
  auto* merged =
      buffers.Add(static_cast<std::size_t>(n_patches) * hidden).As<float>();
  auto* mm0 =
      buffers.Add(static_cast<std::size_t>(n_merged) * projection).As<float>();
  auto* mm0_act =
      buffers.Add(static_cast<std::size_t>(n_merged) * projection).As<float>();
  auto* out =
      buffers.Add(static_cast<std::size_t>(n_merged) * projection).As<float>();

  CheckHip(
      hipMemcpyAsync(pixels, image.rgb.data(), image.rgb.size() * sizeof(float),
                     hipMemcpyHostToDevice, impl_->stream),
      "image upload");
  const auto host_mean = c.image_mean;
  const auto host_standard = c.image_std;
  DeviceAllocation mean_dev;
  DeviceAllocation std_dev;
  {
    void* ptr = nullptr;
    CheckHip(hipMalloc(&ptr, 3 * sizeof(float)), "mean alloc");
    mean_dev = DeviceAllocation(ptr, 3 * sizeof(float));
    CheckHip(hipMemcpyAsync(ptr, host_mean.data(), 3 * sizeof(float),
                            hipMemcpyHostToDevice, impl_->stream),
             "mean upload");
    ptr = nullptr;
    CheckHip(hipMalloc(&ptr, 3 * sizeof(float)), "std alloc");
    std_dev = DeviceAllocation(ptr, 3 * sizeof(float));
    CheckHip(hipMemcpyAsync(ptr, host_standard.data(), 3 * sizeof(float),
                            hipMemcpyHostToDevice, impl_->stream),
             "std upload");
  }
  const float* mean = mean_dev.As<float>();
  const float* standard = std_dev.As<float>();

  hip::LaunchLingVisionPatchifyNorm(pixels, patches, image.width, image.height,
                                    mean, standard, c.patch_size, n_patches,
                                    impl_->stream);
  impl_->Gemm(impl_->patch_w, patches, hidden_buf, n_patches, hidden,
              patch_dim);
  hip::LaunchLingVisionAddPosition(
      hidden_buf, impl_->patch_bias, impl_->position_embd, grid_w, grid_h,
      impl_->num_grid_per_side, n_patches, hidden, impl_->stream);
  const auto observe = [&](const std::string& stage, const float* device,
                           std::size_t count) {
    if (!observer) {
      return;
    }
    std::vector<float> host(count);
    impl_->CopyToHost(device, host.data(), count);
    observer(stage, host);
  };
  observe("patch", hidden_buf, static_cast<std::size_t>(n_patches) * hidden);
  for (unsigned layer_index = 0; layer_index < c.n_layer; ++layer_index) {
    check_cancel();
    const auto& layer = impl_->layers[layer_index];
    hip::LaunchLingVisionLayerNorm(hidden_buf, normed, layer.ln1_w, layer.ln1_b,
                                   n_patches, hidden, c.eps, impl_->stream);
    impl_->Gemm(layer.qkv_w, normed, qkv_work, n_patches, 3 * hidden, hidden);
    hip::LaunchLingVisionQkvRope(qkv_work, layer.qkv_b, q_buf, k_buf, v_buf,
                                 n_patches, heads, head_dim, grid_w,
                                 impl_->stream);
    hip::LaunchLingVisionAttention(q_buf, k_buf, v_buf, attn, n_patches, heads,
                                   head_dim, impl_->stream);
    impl_->Gemm(layer.attn_out_w, attn, normed, n_patches, hidden, hidden);
    hip::LaunchLingVisionBiasResidual(hidden_buf, normed, layer.attn_out_b,
                                      n_patches, hidden, impl_->stream);
    hip::LaunchLingVisionLayerNorm(hidden_buf, normed, layer.ln2_w, layer.ln2_b,
                                   n_patches, hidden, c.eps, impl_->stream);
    impl_->Gemm(layer.ffn_up_w, normed, ffn_work, n_patches, ffn, hidden);
    hip::LaunchLingVisionGeluBias(ffn_work, layer.ffn_up_b, ffn_act, n_patches,
                                  ffn, impl_->stream);
    impl_->Gemm(layer.ffn_down_w, ffn_act, normed, n_patches, hidden, ffn);
    hip::LaunchLingVisionBiasResidual(hidden_buf, normed, layer.ffn_down_b,
                                      n_patches, hidden, impl_->stream);
    observe("layer" + std::to_string(layer_index), hidden_buf,
            static_cast<std::size_t>(n_patches) * hidden);
  }
  CheckHip(hipGetLastError(), "layer kernels");
  hip::LaunchLingVisionLayerNorm(hidden_buf, merged, impl_->mm_input_norm_w,
                                 impl_->mm_input_norm_b, n_patches, hidden,
                                 c.eps, impl_->stream);
  observe("merged", merged, static_cast<std::size_t>(n_patches) * hidden);
  impl_->Gemm(impl_->mm0_w, merged, mm0, n_merged, projection, merged_in);
  hip::LaunchLingVisionGeluBias(mm0, impl_->mm0_b, mm0_act, n_merged,
                                projection, impl_->stream);
  impl_->Gemm(impl_->mm2_w, mm0_act, out, n_merged, projection, projection);
  hip::LaunchLingVisionAddBias(out, impl_->mm2_b, n_merged, projection,
                               impl_->stream);
  CheckHip(hipGetLastError(), "projector kernels");
  auto encoded = std::make_shared<LingVisionEncoded>();
  encoded->rows = n_merged;
  encoded->width = projection;
  encoded->values.resize(static_cast<std::size_t>(n_merged) * projection);
  impl_->CopyToHost(out, encoded->values.data(), encoded->values.size());
  check_cancel();
  if (observer) {
    observer("embedding", encoded->values);
  }
  return encoded;
}

}  // namespace gufo::models::ling32_air

#endif  // defined(ENGINE_ENABLE_HIP)
