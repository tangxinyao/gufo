// Isolated real-tensor projection probe for Phase 5A.1 error attribution.
// Runs the exact batched projection and the FP16/INT8 WMMA paths on a supplied
// activation matrix (real captured activation or synthetic edge pattern) and
// writes raw outputs for independent CPU FP64 comparison.
//
// Usage:
//   ling32_projection_probe --model GGUF --tensor NAME --input FILE \
//     --rows N --out PREFIX [--int8]

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <iterator>
#include <string>
#include <vector>

#include "src/families/qwen/kernels/ops/gemm.hpp"
#include "src/families/qwen/kernels/ops/prefill_fp16.hpp"
#include "src/models/ling32_air/kernels/ling_batch.hpp"
#include "src/models/ling32_air/kernels/ling_q8_experiment.hpp"
#include "src/models/ling32_air/ling_tensor.hpp"

namespace {

using gufo::core::GgmlType;
using gufo::models::ling32_air::LingTensor;
using gufo::models::ling32_air::RowBytes;

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
  }
}

struct DeviceBuf {
  void* ptr{nullptr};
  std::size_t bytes{0};
  explicit DeviceBuf(std::size_t n, bool zero = false)
      : bytes(std::max<std::size_t>(n, 1)) {
    Check(hipMalloc(&ptr, bytes), "hipMalloc");
    if (zero)
      Check(hipMemset(ptr, 0, bytes), "hipMemset");
  }
  ~DeviceBuf() {
    if (ptr)
      (void)hipFree(ptr);
  }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;
  template<typename T>
  T* As() {
    return static_cast<T*>(ptr);
  }
};

LingTensor MakeTensor(const gufo::core::GgufTensorInfo& t) {
  LingTensor lt;
  lt.type = t.type;
  lt.size_bytes = t.size_bytes;
  lt.data = nullptr;
  lt.n_dims = static_cast<std::uint32_t>(t.dimensions.size());
  for (std::size_t i = 0; i < 3; ++i)
    lt.ne[i] = i < t.dimensions.size() ? t.dimensions[i] : 1;
  return lt;
}

bool WriteFloats(const std::string& path, const std::vector<float>& v) {
  std::ofstream out(path, std::ios::binary);
  if (!v.empty())
    out.write(reinterpret_cast<const char*>(v.data()),
              static_cast<std::streamsize>(v.size() * sizeof(float)));
  return static_cast<bool>(out);
}

std::vector<float> ReadFloats(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return {};
  std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
  std::vector<float> v(bytes.size() / sizeof(float));
  if (!v.empty())
    std::memcpy(v.data(), bytes.data(), v.size() * sizeof(float));
  return v;
}

struct Stats {
  float max_abs = 0.0F;
  double rel_l2 = 0.0;
  double cosine = 1.0;
  int nan_inf = 0;
};

Stats Compare(const std::vector<float>& ref, const std::vector<float>& got) {
  Stats s;
  if (ref.size() != got.size()) {
    s.nan_inf = 1;
    return s;
  }
  double dot = 0.0, nr = 0.0, ng = 0.0, diff = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double a = ref[i], b = got[i];
    if (!std::isfinite(got[i]))
      ++s.nan_inf;
    s.max_abs = std::max(s.max_abs, static_cast<float>(std::fabs(a - b)));
    diff += (a - b) * (a - b);
    dot += a * b;
    nr += a * a;
    ng += b * b;
  }
  s.rel_l2 = nr > 0 ? std::sqrt(diff / nr) : 0.0;
  s.cosine = nr > 0 && ng > 0 ? dot / std::sqrt(nr * ng) : 1.0;
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, tensor_name, input_path, out_prefix;
  std::uint32_t rows = 0;
  bool run_int8 = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--model")
      model_path = next();
    else if (a == "--tensor")
      tensor_name = next();
    else if (a == "--input")
      input_path = next();
    else if (a == "--rows")
      rows = static_cast<std::uint32_t>(std::stoul(next()));
    else if (a == "--out")
      out_prefix = next();
    else if (a == "--int8")
      run_int8 = true;
    else {
      std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
      return 2;
    }
  }
  if (model_path.empty() || tensor_name.empty() || input_path.empty() ||
      rows == 0 || out_prefix.empty()) {
    std::fprintf(stderr,
                 "usage: %s --model GGUF --tensor NAME --input FILE --rows N "
                 "--out PREFIX [--int8]\n",
                 argv[0]);
    return 2;
  }
  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(
      model_path, &error, {.allow_unsized_tensors = true});
  if (!reader) {
    std::fprintf(stderr, "open: %s\n", error.c_str());
    return 1;
  }
  const auto* info = reader->FindTensor(tensor_name);
  if (info == nullptr) {
    std::fprintf(stderr, "tensor not found: %s\n", tensor_name.c_str());
    return 1;
  }
  LingTensor tensor = MakeTensor(*info);
  const std::uint32_t k = static_cast<std::uint32_t>(tensor.ne[0]);
  const std::uint32_t m = static_cast<std::uint32_t>(tensor.ne[1]);
  if (tensor.ne[2] != 1) {
    std::fprintf(stderr, "only 2D tensors are supported\n");
    return 1;
  }
  const auto input = ReadFloats(input_path);
  if (input.size() != static_cast<std::size_t>(rows) * k) {
    std::fprintf(stderr, "input has %zu floats, expected %u*%u=%zu\n",
                 input.size(), rows, k, static_cast<std::size_t>(rows) * k);
    return 1;
  }
  DeviceBuf weight(tensor.size_bytes);
  Check(hipMemcpy(weight.ptr, info->data, tensor.size_bytes,
                  hipMemcpyHostToDevice),
        "weight copy");
  tensor.data = weight.ptr;
  const std::size_t elems = static_cast<std::size_t>(rows) * m;
  DeviceBuf x(input.size() * sizeof(float));
  Check(hipMemcpy(x.ptr, input.data(), input.size() * sizeof(float),
                  hipMemcpyHostToDevice),
        "x copy");
  DeviceBuf y_exact(elems * sizeof(float), true);
  DeviceBuf y_fp16(elems * sizeof(float), true);
  DeviceBuf y_fp16b(elems * sizeof(float), true);
  DeviceBuf y_int8(elems * sizeof(float), true);

  if (rows == 1) {
    gufo::hip::LaunchGEMV(tensor.data, tensor.type, x.As<float>(),
                          y_exact.As<float>(), m, k);
  } else {
    gufo::models::ling32_air::hip::LaunchLingProjection(
        tensor, x.As<float>(), y_exact.As<float>(), rows, k, m);
  }
  DeviceBuf xhalf(input.size() * sizeof(std::uint16_t));
  gufo::hip::LaunchFloatToFp16(x.As<float>(), xhalf.ptr, input.size(), nullptr);
  gufo::hip::LaunchBatchedQuantGEMMFp16(tensor.type, tensor.data, xhalf.ptr,
                                        y_fp16.As<float>(), rows, m, k,
                                        nullptr);
  gufo::hip::LaunchBatchedQuantGEMMFp16(tensor.type, tensor.data, xhalf.ptr,
                                        y_fp16b.As<float>(), rows, m, k,
                                        nullptr);
  if (run_int8) {
    DeviceBuf q8(gufo::hip::QuantizedActivationBytes(rows, k));
    gufo::hip::LaunchQuantizeActivationQ8_1FromFp32(x.As<float>(), q8.ptr, rows,
                                                    k, nullptr);
    gufo::hip::LaunchBatchedQuantGEMMPreQuantized(tensor.type, tensor.data,
                                                  q8.ptr, y_int8.As<float>(),
                                                  rows, m, k, nullptr);
  }
  Check(hipDeviceSynchronize(), "sync");
  std::vector<float> exact(elems), fp16(elems), fp16b(elems), int8(elems);
  Check(hipMemcpy(exact.data(), y_exact.ptr, elems * sizeof(float),
                  hipMemcpyDeviceToHost),
        "exact copy");
  Check(hipMemcpy(fp16.data(), y_fp16.ptr, elems * sizeof(float),
                  hipMemcpyDeviceToHost),
        "fp16 copy");
  Check(hipMemcpy(fp16b.data(), y_fp16b.ptr, elems * sizeof(float),
                  hipMemcpyDeviceToHost),
        "fp16b copy");
  if (run_int8)
    Check(hipMemcpy(int8.data(), y_int8.ptr, elems * sizeof(float),
                    hipMemcpyDeviceToHost),
          "int8 copy");
  WriteFloats(out_prefix + "_exact.f32", exact);
  WriteFloats(out_prefix + "_fp16.f32", fp16);
  WriteFloats(out_prefix + "_fp16b.f32", fp16b);
  if (run_int8)
    WriteFloats(out_prefix + "_int8.f32", int8);
  const Stats fp16_stats = Compare(exact, fp16);
  const bool deterministic =
      std::memcmp(fp16.data(), fp16b.data(), elems * sizeof(float)) == 0;
  std::printf(
      "PROBE tensor=%s type=%u rows=%u m=%u k=%u deterministic=%d "
      "fp16_vs_exact_max=%.8g rel=%.8g cos=%.9f nan=%d\n",
      tensor_name.c_str(), static_cast<unsigned>(tensor.type), rows, m, k,
      deterministic ? 1 : 0, fp16_stats.max_abs, fp16_stats.rel_l2,
      fp16_stats.cosine, fp16_stats.nan_inf);
  if (run_int8) {
    const Stats int8_stats = Compare(exact, int8);
    std::printf(
        "PROBE_INT8 tensor=%s rows=%u max=%.8g rel=%.8g cos=%.9f nan=%d\n",
        tensor_name.c_str(), rows, int8_stats.max_abs, int8_stats.rel_l2,
        int8_stats.cosine, int8_stats.nan_inf);
  }
  return 0;
}
