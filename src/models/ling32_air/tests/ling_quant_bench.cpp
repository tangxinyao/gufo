// Focused quantized projection / expert benchmark on real Ling GGUF tensors.
// Compares Ling's exact FP32-activation batched projections against scalar
// GEMV, Qwen's exact launcher, and the int8-WMMA candidate, with byte-exact
// and numerical-error checks. Usage:
//   ling32_quant_bench --plan-check  (synthetic routes, no GGUF)
//   ling32_quant_bench [GGUF] --router-bench [--quick]
//   ling32_quant_bench GGUF [--quick]
//   ling32_quant_bench GGUF --gate-up-routes routes.tsv [--quick]
//   ling32_quant_bench GGUF --wmma-experts histogram.csv
// routes.tsv is the --route-out file from ling32_wmma_experiment --route-text.
// Select layers/chunks with awk before replay. Activations are seeded, not
// captured.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <gufo/ext/gguf_reader.hpp>
#include <iterator>
#include <limits>
#include <map>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/kernels/ops/gemm.hpp"
#include "src/families/qwen/kernels/ops/prefill_fp16.hpp"
#include "src/models/ling32_air/kernels/ling_batch.hpp"
#include "src/models/ling32_air/kernels/ling_kernels.hpp"
#include "src/models/ling32_air/kernels/ling_q8_experiment.hpp"
#include "src/models/ling32_air/kernels/ling_wmma_experts.hpp"
#include "src/models/ling32_air/ling_config.hpp"
#include "src/models/ling32_air/ling_tensor.hpp"

namespace gufo::models::ling32_air::hip {
// Local declaration: the original router launcher is not a service option.
void LaunchLingRouterOriginal(const float* matrix, const float* x, float* y,
                              unsigned batch);
}  // namespace gufo::models::ling32_air::hip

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
  DeviceBuf(std::size_t n, bool zero = false) : bytes(n) {
    Check(hipMalloc(&ptr, std::max<std::size_t>(n, 1)), "hipMalloc");
    if (zero)
      Check(hipMemset(ptr, 0, std::max<std::size_t>(n, 1)), "memset");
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

double TimeMs(const std::function<void()>& fn, int warm, int iters) {
  for (int i = 0; i < warm; ++i)
    fn();
  Check(hipDeviceSynchronize(), "sync");
  hipEvent_t a{}, b{};
  Check(hipEventCreate(&a), "event");
  Check(hipEventCreate(&b), "event");
  Check(hipEventRecord(a, nullptr), "record");
  for (int i = 0; i < iters; ++i)
    fn();
  Check(hipEventRecord(b, nullptr), "record");
  Check(hipEventSynchronize(b), "sync");
  float ms = 0;
  Check(hipEventElapsedTime(&ms, a, b), "elapsed");
  Check(hipEventDestroy(a), "destroy");
  Check(hipEventDestroy(b), "destroy");
  return ms / iters;
}

struct Stats {
  float max_abs{0}, mean_abs{0}, rel_l2{0}, cosine{1};
  bool same{true};
  std::size_t nan{0};
};

Stats Compare(const std::vector<float>& ref, const std::vector<float>& got) {
  Stats s;
  if (ref.size() != got.size()) {
    s.same = false;
    s.nan = 1;
    return s;
  }
  double dot = 0, nr = 0, ng = 0, sum_abs = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const float a = ref[i], b = got[i];
    if (std::isnan(b) || std::isinf(b))
      ++s.nan;
    if (std::memcmp(&a, &b, sizeof(float)) != 0)
      s.same = false;
    const float d = std::fabs(a - b);
    s.max_abs = std::max(s.max_abs, d);
    sum_abs += d;
    dot += static_cast<double>(a) * b;
    nr += static_cast<double>(a) * a;
    ng += static_cast<double>(b) * b;
  }
  s.mean_abs =
      static_cast<float>(sum_abs / std::max<std::size_t>(1, ref.size()));
  s.rel_l2 = nr > 0 ? static_cast<float>(
                          std::sqrt(std::max(0.0, 1.0 - dot * dot / (nr * ng))))
                    : 0;
  s.cosine =
      nr > 0 && ng > 0 ? static_cast<float>(dot / std::sqrt(nr * ng)) : 0;
  return s;
}

LingTensor MakeTensor(const gufo::core::GgufTensorInfo& t) {
  LingTensor lt;
  lt.type = t.type;
  lt.size_bytes = t.size_bytes;
  lt.data = nullptr;
  lt.n_dims = static_cast<std::uint32_t>(t.dimensions.size());
  for (std::size_t i = 0; i < 3; ++i) {
    lt.ne[i] = i < t.dimensions.size() ? t.dimensions[i] : 1;
  }
  return lt;
}

struct LoadedTensor {
  LingTensor tensor;
  DeviceBuf weight;
  std::size_t in_dim{0}, out_dim{0}, slices{1};
  LoadedTensor(const gufo::core::GgufTensorInfo& info)
      : tensor(MakeTensor(info)), weight(info.size_bytes) {
    in_dim = tensor.ne[0];
    out_dim = tensor.ne[1];
    slices = tensor.ne[2];
    Check(hipMemcpy(weight.ptr, info.data, info.size_bytes,
                    hipMemcpyHostToDevice),
          "weight copy");
    tensor.data = weight.ptr;
  }
};

std::vector<float> RandomInput(std::size_t n, unsigned seed) {
  std::vector<float> v(n);
  std::uint32_t state = seed;
  for (std::size_t i = 0; i < n; ++i) {
    state = state * 1664525U + 1013904223U;
    const float u = static_cast<float>(state >> 8) / 16777216.0F;
    v[i] = (u * 2.0F - 1.0F) * 0.35F;
  }
  return v;
}

// Only the 512-expert gate uses LingRouterBatchKernel. The 32-output KDA
// beta and MLA gate projections take other paths in LaunchLingProjection.
bool BenchRouter(const gufo::core::GgufReader* reader, bool quick) {
  namespace hip = gufo::models::ling32_air::hip;
  constexpr unsigned kIn = 2560, kOut = 512;
  constexpr auto name = "blk.2.ffn_gate_inp.weight";
  std::vector<float> weights;
  if (reader) {
    const auto* info = reader->FindTensor(name);
    if (!info || info->dimensions.size() < 2 || info->dimensions[0] != kIn ||
        info->dimensions[1] != kOut ||
        !std::all_of(info->dimensions.begin() + 2, info->dimensions.end(),
                     [](auto d) { return d == 1; }) ||
        (info->type != GgmlType::kF32 && info->type != GgmlType::kF16 &&
         info->type != GgmlType::kBF16) ||
        info->size_bytes !=
            kIn * kOut * (info->type == GgmlType::kF32 ? 4 : 2)) {
      std::fprintf(stderr, "missing or invalid router: %s\n", name);
      return false;
    }
    auto src = MakeTensor(*info);
    src.data = info->data;
    weights.resize(kIn * kOut);
    for (std::size_t i = 0; i < weights.size(); ++i)
      weights[i] = src.Get(i);
  } else {
    weights = RandomInput(kIn * kOut, 91);
  }
  DeviceBuf w(weights.size() * sizeof(float));
  Check(hipMemcpy(w.ptr, weights.data(), w.bytes, hipMemcpyHostToDevice),
        "router weight");
  LingTensor matrix{};
  matrix.type = GgmlType::kF32;
  matrix.data = w.ptr;
  matrix.ne = {kIn, kOut, 1};
  matrix.n_dims = 2;
  matrix.size_bytes = w.bytes;
  const auto batches = quick
                           ? std::vector<unsigned>{511, 512, 513, 1024, 2048}
                           : std::vector<unsigned>{8,   64,   511,  512,  513,
                                                   543, 1024, 1025, 2048, 4096};
  std::printf(
      "weights,batch,in_dim,out_dim,original_ms,dispatch_ms,speedup,"
      "bitwise,max_abs,nonfinite\n");
  bool ok = true;
  for (unsigned batch : batches) {
    const std::size_t elems = batch * kOut;
    auto input = RandomInput(batch * kIn, 17);
    // Repeat token zero at a different tile position and in ragged tails.
    std::copy_n(input.data(), kIn, input.data() + (batch - 1) * kIn);
    DeviceBuf x(input.size() * sizeof(float));
    DeviceBuf ref(elems * sizeof(float)), got(elems * sizeof(float));
    Check(hipMemcpy(x.ptr, input.data(), x.bytes, hipMemcpyHostToDevice),
          "router x");
    Check(hipMemset(ref.ptr, 0xff, ref.bytes), "router poison reference");
    Check(hipMemset(got.ptr, 0xff, got.bytes), "router poison output");
    const auto original = [&] {
      hip::LaunchLingRouterOriginal(w.As<float>(), x.As<float>(),
                                    ref.As<float>(), batch);
    };
    const auto dispatch = [&] {
      hip::LaunchLingProjection(matrix, x.As<float>(), got.As<float>(), batch,
                                kIn, kOut);
    };
    original();
    dispatch();
    Check(hipGetLastError(), "router launch");
    std::vector<float> a(elems), b(elems);
    Check(hipMemcpy(a.data(), ref.ptr, ref.bytes, hipMemcpyDeviceToHost),
          "router reference");
    Check(hipMemcpy(b.data(), got.ptr, got.bytes, hipMemcpyDeviceToHost),
          "router output");
    const Stats stats = Compare(a, b);
    if (!stats.same || stats.nan) {
      ok = false;
      for (std::size_t i = 0; i < elems; ++i) {
        if (!std::isfinite(b[i]) || std::memcmp(&a[i], &b[i], sizeof(float))) {
          std::fprintf(stderr,
                       "router batch=%u token=%zu expert=%zu old=%a new=%a\n",
                       batch, i / kOut, i % kOut, a[i], b[i]);
          break;
        }
      }
    }
    // Alternate order and report median HIP-event time per projection.
    std::vector<double> before, after;
    const int rounds = quick ? 1 : 5, iters = quick ? 2 : 4;
    for (int i = 0; i < rounds; ++i) {
      if (i % 2 == 0)
        before.push_back(TimeMs(original, 1, iters));
      after.push_back(TimeMs(dispatch, 1, iters));
      if (i % 2 != 0)
        before.push_back(TimeMs(original, 1, iters));
    }
    std::sort(before.begin(), before.end());
    std::sort(after.begin(), after.end());
    const double old_ms = before[rounds / 2], new_ms = after[rounds / 2];
    std::printf("%s,%u,%u,%u,%.6f,%.6f,%.3f,%d,%.9g,%zu\n",
                reader ? name : "synthetic", batch, kIn, kOut, old_ms, new_ms,
                old_ms / new_ms, stats.same, stats.max_abs, stats.nan);
  }
  return ok;
}

void BenchProjection(const LoadedTensor& lt, const char* name, unsigned batch,
                     bool quick) {
  const std::size_t m = lt.out_dim, k = lt.in_dim;
  const std::size_t elems = static_cast<std::size_t>(batch) * m;
  DeviceBuf x(batch * k * sizeof(float));
  DeviceBuf y(elems * sizeof(float), true);
  DeviceBuf yref(elems * sizeof(float), true);
  DeviceBuf yqwen(elems * sizeof(float), true);
  DeviceBuf ywmma(elems * sizeof(float), true);
  const auto xh = RandomInput(batch * k, 17 + batch);
  Check(hipMemcpy(x.ptr, xh.data(), xh.size() * sizeof(float),
                  hipMemcpyHostToDevice),
        "x copy");
  // Scalar reference: one exact GEMV per row.
  TimeMs(
      [&] {
        for (unsigned i = 0; i < batch; ++i) {
          gufo::hip::LaunchGEMV(lt.tensor.data, lt.tensor.type,
                                x.As<float>() + i * k, yref.As<float>() + i * m,
                                m, k);
        }
      },
      1, 2);
  std::vector<float> ref(elems), got(elems), qwen(elems), wmma(elems);
  Check(hipMemcpy(ref.data(), yref.ptr, elems * sizeof(float),
                  hipMemcpyDeviceToHost),
        "ref copy");
  const int warm = 3, iters = quick ? 4 : 7;
  const double scalar_ms = TimeMs(
      [&] {
        for (unsigned i = 0; i < batch; ++i) {
          gufo::hip::LaunchGEMV(lt.tensor.data, lt.tensor.type,
                                x.As<float>() + i * k, yref.As<float>() + i * m,
                                m, k);
        }
      },
      warm, iters);
  const double ling_ms = TimeMs(
      [&] {
        gufo::models::ling32_air::hip::LaunchLingProjection(
            lt.tensor, x.As<float>(), y.As<float>(), batch, k, m);
      },
      warm, iters);
  Check(hipMemcpy(got.data(), y.ptr, elems * sizeof(float),
                  hipMemcpyDeviceToHost),
        "got copy");
  const Stats ling_stats = Compare(ref, got);
  double qwen_ms = 0, wmma_ms = 0, wmma_q_ms = 0, scalar_q_ms = 0;
  double fp16_ms = 0, fp16_cast_ms = 0;
  Stats qwen_stats, wmma_stats, scalar_q_stats, wmma_consistency, fp16_stats;
  fp16_stats.same = false;
  scalar_q_stats.same = false;
  wmma_consistency.same = false;
  qwen_stats.same = false;
  wmma_stats.same = false;
  if (batch <= 8 || lt.out_dim != 157184) {
    qwen_ms = TimeMs(
        [&] {
          gufo::hip::LaunchBatchedQuantGEMMFp32(lt.tensor.type, lt.tensor.data,
                                                x.As<float>(),
                                                yqwen.As<float>(), batch, m, k);
        },
        warm, iters);
    Check(hipMemcpy(qwen.data(), yqwen.ptr, elems * sizeof(float),
                    hipMemcpyDeviceToHost),
          "qwen copy");
    qwen_stats = Compare(ref, qwen);
  }
  const std::size_t qbytes = gufo::hip::QuantizedActivationBytes(batch, k);
  DeviceBuf qact(qbytes);
  wmma_q_ms = TimeMs(
      [&] {
        gufo::hip::LaunchQuantizeActivationQ8_1FromFp32(x.As<float>(), qact.ptr,
                                                        batch, k);
      },
      warm, iters);
  wmma_ms = TimeMs(
      [&] {
        gufo::hip::LaunchBatchedQuantGEMMPreQuantized(
            lt.tensor.type, lt.tensor.data, qact.ptr, ywmma.As<float>(), batch,
            m, k);
      },
      warm, iters);
  Check(hipMemcpy(wmma.data(), ywmma.ptr, elems * sizeof(float),
                  hipMemcpyDeviceToHost),
        "wmma copy");
  wmma_stats = Compare(ref, wmma);
  DeviceBuf xhalf(batch * k * sizeof(std::uint16_t));
  DeviceBuf yfp16(elems * sizeof(float), true);
  fp16_cast_ms = TimeMs(
      [&] {
        gufo::hip::LaunchFloatToFp16(x.As<float>(), xhalf.ptr, batch * k,
                                     nullptr);
      },
      warm, iters);
  fp16_ms = TimeMs(
      [&] {
        gufo::hip::LaunchBatchedQuantGEMMFp16(lt.tensor.type, lt.tensor.data,
                                              xhalf.ptr, yfp16.As<float>(),
                                              batch, m, k, nullptr);
      },
      warm, iters);
  std::vector<float> fp16(elems);
  Check(hipMemcpy(fp16.data(), yfp16.ptr, elems * sizeof(float),
                  hipMemcpyDeviceToHost),
        "fp16 copy");
  fp16_stats = Compare(ref, fp16);
  // Unified Q8_1 scalar path (batch 1) vs WMMA batch 1 and batch width.
  DeviceBuf yscalar(m * sizeof(float), true);
  DeviceBuf q8one(gufo::hip::QuantizedActivationBytes(1, k));
  gufo::hip::LaunchQuantizeActivationQ8_1FromFp32(x.As<float>(), q8one.ptr, 1,
                                                  k);
  std::vector<float> scalar_q(m), wmma_one(m), wmma_ref_first(m);
  scalar_q_ms = TimeMs(
      [&] {
        gufo::models::ling32_air::hip::LaunchLingQ8ScalarProjection(
            lt.tensor, q8one.ptr, yscalar.As<float>(), 1, k, m);
      },
      warm, iters);
  Check(hipMemcpy(scalar_q.data(), yscalar.ptr, m * sizeof(float),
                  hipMemcpyDeviceToHost),
        "scalar q copy");
  DeviceBuf ywmma1(m * sizeof(float), true);
  gufo::hip::LaunchBatchedQuantGEMMPreQuantized(
      lt.tensor.type, lt.tensor.data, q8one.ptr, ywmma1.As<float>(), 1, m, k);
  Check(hipMemcpy(wmma_one.data(), ywmma1.ptr, m * sizeof(float),
                  hipMemcpyDeviceToHost),
        "wmma1 copy");
  wmma_consistency = Compare(scalar_q, wmma_one);
  // Same first token row through the full-batch WMMA launch.
  std::vector<float> wmma_first(wmma.begin(), wmma.begin() + m);
  const Stats row_consistency = Compare(wmma_first, wmma_one);
  wmma_consistency.same = wmma_consistency.same && row_consistency.same;
  const std::vector<float> ref_first(ref.begin(), ref.begin() + m);
  scalar_q_stats = Compare(ref_first, scalar_q);
  std::printf(
      "%-8s M=%3u %-10s exact %8.1f us (x%.2f) same=%d qwen %8.1f us same=%d | "
      "wmma %8.1f+%6.1f us max=%.3g rel=%.2e cos=%.6f | q8scalar %8.1f us "
      "exact_max=%.3g wmma_same=%d\n",
      name, batch, lt.tensor.type == GgmlType::kQ4_K ? "Q4_K" : "Q6_K",
      ling_ms * 1e3, scalar_ms / std::max(1e-6, ling_ms),
      ling_stats.same ? 1 : 0, qwen_ms * 1e3, qwen_stats.same ? 1 : 0,
      wmma_ms * 1e3, wmma_q_ms * 1e3, wmma_stats.max_abs, wmma_stats.rel_l2,
      wmma_stats.cosine, scalar_q_ms * 1e3, scalar_q_stats.max_abs,
      wmma_consistency.same ? 1 : 0);
  std::printf(
      "%-8s M=%3u fp16 %8.1f+%5.1f us max=%.3g rel=%.2e cos=%.6f same=%d\n",
      name, batch, fp16_ms * 1e3, fp16_cast_ms * 1e3, fp16_stats.max_abs,
      fp16_stats.rel_l2, fp16_stats.cosine, fp16_stats.same ? 1 : 0);
}

void BenchExperts(const LoadedTensor& lt, const char* name, unsigned rows,
                  bool quick) {
  const unsigned routes = 8;
  const std::size_t m = lt.out_dim, k = lt.in_dim;
  const unsigned count = rows * routes;
  DeviceBuf x(count * k * sizeof(float));
  DeviceBuf y(count * m * sizeof(float), true);
  DeviceBuf yref(count * m * sizeof(float), true);
  DeviceBuf idx(count * sizeof(unsigned));
  namespace hip = gufo::models::ling32_air::hip;
  DeviceBuf plan(hip::LingExpertPlanGroups(count, 512) * hip::kExpertTile *
                     sizeof(unsigned),
                 true);
  const auto xh = RandomInput(count * k, 91 + rows);
  std::vector<unsigned> ih(count);
  std::uint32_t state = 7 + rows;
  for (unsigned i = 0; i < count; ++i) {
    state = state * 1664525U + 1013904223U;
    ih[i] = (state >> 8) % 512;
  }
  Check(hipMemcpy(x.ptr, xh.data(), xh.size() * sizeof(float),
                  hipMemcpyHostToDevice),
        "x copy");
  Check(hipMemcpy(idx.ptr, ih.data(), ih.size() * sizeof(unsigned),
                  hipMemcpyHostToDevice),
        "idx copy");
  gufo::models::ling32_air::hip::PlanLingExperts(idx.As<unsigned>(), count,
                                                 plan.As<unsigned>());
  // Scalar device reference: one exact GEMV per route.
  TimeMs(
      [&] {
        for (unsigned r = 0; r < count; ++r) {
          gufo::hip::LaunchGEMV(static_cast<const char*>(lt.tensor.data) +
                                    static_cast<std::size_t>(ih[r]) *
                                        RowBytes(lt.tensor.type, k) * m,
                                lt.tensor.type, x.As<float>() + r * k,
                                yref.As<float>() + r * m, m, k);
        }
      },
      1, 2);
  const int warm = 3, iters = quick ? 5 : 8;
  const double scalar_ms = TimeMs(
      [&] {
        for (unsigned r = 0; r < count; ++r) {
          gufo::hip::LaunchGEMV(static_cast<const char*>(lt.tensor.data) +
                                    static_cast<std::size_t>(ih[r]) *
                                        RowBytes(lt.tensor.type, k) * m,
                                lt.tensor.type, x.As<float>() + r * k,
                                yref.As<float>() + r * m, m, k);
        }
      },
      warm, iters);
  const double tiled_ms = TimeMs(
      [&] {
        gufo::models::ling32_air::hip::LaunchLingTiledExperts(
            lt.tensor, x.As<float>(), y.As<float>(), idx.As<unsigned>(),
            plan.As<unsigned>(), count, 1);
      },
      warm, iters);
  std::vector<float> ref(count * m), got(count * m);
  Check(hipMemcpy(ref.data(), yref.ptr, ref.size() * sizeof(float),
                  hipMemcpyDeviceToHost),
        "ref copy");
  Check(hipMemcpy(got.data(), y.ptr, got.size() * sizeof(float),
                  hipMemcpyDeviceToHost),
        "got copy");
  const Stats s = Compare(ref, got);
  std::printf(
      "expert %-6s rows=%2u routes=%3u scalar %8.1f us tiled %8.1f us "
      "(x%.2f) same=%d max=%.3g\n",
      name, rows, count, scalar_ms * 1e3, tiled_ms * 1e3,
      scalar_ms / std::max(1e-6, tiled_ms), s.same ? 1 : 0, s.max_abs);
}

void BenchExactSweepVariant(int variant, const char* label,
                            const LoadedTensor& lt, unsigned total_rows,
                            const std::vector<float>& ref, DeviceBuf& x,
                            DeviceBuf& y, bool quick) {
  const std::size_t m = lt.out_dim, k = lt.in_dim;
  const auto launch = [&] {
    gufo::models::ling32_air::hip::LaunchLingExactSweep(
        variant, lt.tensor.type, lt.tensor.data, x.As<float>(), y.As<float>(),
        static_cast<std::uint32_t>(m), static_cast<std::uint32_t>(k));
  };
  launch();
  Check(hipDeviceSynchronize(), "sweep sync");
  std::vector<float> got(static_cast<std::size_t>(total_rows) * m);
  Check(hipMemcpy(got.data(), y.ptr, got.size() * sizeof(float),
                  hipMemcpyDeviceToHost),
        "sweep copy");
  const Stats st = Compare(ref, got);
  const double ms = TimeMs(launch, 2, quick ? 4 : 8);
  std::printf("SWEEP %-10s v=%2d %-38s %7.1f us same=%d max=%.3g\n",
              lt.tensor.type == GgmlType::kQ4_K ? "Q4_K" : "Q6_K", variant,
              label, ms * 1e3, st.same ? 1 : 0, st.max_abs);
}

bool CheckFused(const gufo::core::GgufReader& reader) {
  using namespace gufo::models::ling32_air::hip;
  const auto* q = reader.FindTensor("blk.3.attn_q.weight");
  const auto* v = reader.FindTensor("blk.3.attn_v.weight");
  const auto* beta = reader.FindTensor("blk.3.ssm_beta.weight");
  if (q == nullptr || v == nullptr || beta == nullptr)
    return false;
  LoadedTensor lq(*q), lv(*v), lb(*beta);
  const std::size_t k = lq.in_dim;
  DeviceBuf x(k * sizeof(float));
  const auto xh = RandomInput(k, 31);
  Check(hipMemcpy(x.ptr, xh.data(), xh.size() * sizeof(float),
                  hipMemcpyHostToDevice),
        "fused x");
  DeviceBuf yq(lq.out_dim * sizeof(float)), yv(lv.out_dim * sizeof(float)),
      yb(lb.out_dim * sizeof(float));
  DeviceBuf rq(lq.out_dim * sizeof(float)), rv(lv.out_dim * sizeof(float)),
      rb(lb.out_dim * sizeof(float));
  gufo::hip::LaunchGEMV(lq.tensor.data, lq.tensor.type, x.As<float>(),
                        rq.As<float>(), lq.out_dim, k);
  gufo::hip::LaunchGEMV(lv.tensor.data, lv.tensor.type, x.As<float>(),
                        rv.As<float>(), lv.out_dim, k);
  gufo::hip::LaunchGEMV(lb.tensor.data, lb.tensor.type, x.As<float>(),
                        rb.As<float>(), lb.out_dim, k);
  LingFusedGemvMatrix mats[3] = {
      {lq.tensor.data, lq.tensor.type, yq.As<float>(),
       static_cast<std::uint32_t>(lq.out_dim)},
      {lv.tensor.data, lv.tensor.type, yv.As<float>(),
       static_cast<std::uint32_t>(lv.out_dim)},
      {lb.tensor.data, lb.tensor.type, yb.As<float>(),
       static_cast<std::uint32_t>(lb.out_dim)},
  };
  bool ok = LaunchLingFusedGemv(mats, 3, x.As<float>(),
                                static_cast<std::uint32_t>(k));
  Check(hipDeviceSynchronize(), "fused sync");
  const auto same = [&](DeviceBuf& a, DeviceBuf& b, std::size_t bytes) {
    std::vector<float> ha(bytes / sizeof(float)), hb(bytes / sizeof(float));
    Check(hipMemcpy(ha.data(), a.ptr, bytes, hipMemcpyDeviceToHost), "ha");
    Check(hipMemcpy(hb.data(), b.ptr, bytes, hipMemcpyDeviceToHost), "hb");
    return std::memcmp(ha.data(), hb.data(), bytes) == 0;
  };
  ok = ok && same(yq, rq, lq.out_dim * sizeof(float)) &&
       same(yv, rv, lv.out_dim * sizeof(float)) &&
       same(yb, rb, lb.out_dim * sizeof(float));
  // Fused gate/up SwiGLU on dense layer 0 and shared expert layer 2.
  for (const auto& pair :
       {std::pair{"blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"},
        std::pair{"blk.2.ffn_gate_shexp.weight",
                  "blk.2.ffn_up_shexp.weight"}}) {
    const auto* gi = reader.FindTensor(pair.first);
    const auto* ui = reader.FindTensor(pair.second);
    if (gi == nullptr || ui == nullptr)
      continue;
    LoadedTensor lg(*gi), lu(*ui);
    DeviceBuf go(lg.out_dim * sizeof(float)), uo(lu.out_dim * sizeof(float));
    DeviceBuf ro(lg.out_dim * sizeof(float));
    gufo::hip::LaunchGEMV(lg.tensor.data, lg.tensor.type, x.As<float>(),
                          go.As<float>(), lg.out_dim, k);
    gufo::hip::LaunchGEMV(lu.tensor.data, lu.tensor.type, x.As<float>(),
                          uo.As<float>(), lu.out_dim, k);
    for (const float limit : {0.0F, 4.0F}) {
      LaunchLingSwiGluClamp(go.As<float>(), uo.As<float>(), ro.As<float>(),
                            static_cast<std::uint32_t>(lg.out_dim), limit);
      DeviceBuf fo(lg.out_dim * sizeof(float));
      const bool launched = LaunchLingFusedSwiGluGemv(
          lg.tensor, lu.tensor, x.As<float>(), fo.As<float>(),
          static_cast<std::uint32_t>(k), static_cast<std::uint32_t>(lg.out_dim),
          limit);
      Check(hipDeviceSynchronize(), "fused swiglu sync");
      ok = ok && launched && same(fo, ro, lg.out_dim * sizeof(float));
    }
  }
  // Fused expert gate/up SwiGLU (single shared-expert matrix as expert 0).
  const auto* egi = reader.FindTensor("blk.2.ffn_gate_shexp.weight");
  const auto* eui = reader.FindTensor("blk.2.ffn_up_shexp.weight");
  if (egi != nullptr && eui != nullptr) {
    LoadedTensor lg(*egi), lu(*eui);
    DeviceBuf go(lg.out_dim * sizeof(float)), uo(lu.out_dim * sizeof(float));
    DeviceBuf ro(lg.out_dim * sizeof(float));
    gufo::hip::LaunchGEMV(lg.tensor.data, lg.tensor.type, x.As<float>(),
                          go.As<float>(), lg.out_dim, k);
    gufo::hip::LaunchGEMV(lu.tensor.data, lu.tensor.type, x.As<float>(),
                          uo.As<float>(), lu.out_dim, k);
    LaunchLingSwiGluClamp(go.As<float>(), uo.As<float>(), ro.As<float>(),
                          static_cast<std::uint32_t>(lg.out_dim), 0.0F);
    DeviceBuf idx(sizeof(std::uint32_t), true);
    DeviceBuf fo(lg.out_dim * sizeof(float));
    const bool launched = LaunchLingExpertGateUpSwiGlu(
        lg.tensor, lu.tensor, x.As<float>(), idx.As<std::uint32_t>(), 1,
        static_cast<std::uint32_t>(lg.out_dim), static_cast<std::uint32_t>(k),
        fo.As<float>(), 0.0F, 1);
    Check(hipDeviceSynchronize(), "fused expert sync");
    ok = ok && launched && same(fo, ro, lg.out_dim * sizeof(float));
  }
  std::printf("fused exact projections: %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

bool CheckExpertPlans(unsigned count, unsigned experts, bool skewed) {
  using namespace gufo::models::ling32_air::hip;
  std::vector<unsigned> indices(count), hist(experts);
  for (unsigned r = 0; r < count; ++r) {
    // Spread small loads across shards so classification must use the global
    // histogram. Leave some experts empty and send the rest to one hot spot.
    indices[r] = r % experts;
    if (skewed) {
      const unsigned e = r % kRoutesPerShard;
      indices[r] =
          e < experts && r / kRoutesPerShard < e % 18 ? e : experts - 1;
    }
    ++hist[indices[r]];
  }
  DeviceBuf idx(count * sizeof(unsigned));
  DeviceBuf scratch(LingExpertPlanScratchWords(count, experts) *
                    sizeof(unsigned));
  DeviceBuf narrow(LingExpertPlanGroups(count, experts) * kExpertTile *
                   sizeof(unsigned));
  DeviceBuf wide(LingExpertPlanGroupsWide(count, experts) * kExpertTileWide *
                 sizeof(unsigned));
  Check(hipMemcpy(idx.ptr, indices.data(), idx.bytes, hipMemcpyHostToDevice),
        "plan indices");

  // CPU oracle: expand each expert's load to whole tiles in expert order.
  // Atomic scatter can permute routes, but each must occupy exactly one of
  // its expert's live slots. Check unused capacity as well as tile tails.
  const auto verify = [&](DeviceBuf& buf, unsigned tile, unsigned min_hot,
                          bool cold = false) {
    Check(hipGetLastError(), "plan launch");
    std::vector<unsigned> plan(buf.bytes / sizeof(unsigned));
    Check(hipMemcpy(plan.data(), buf.ptr, buf.bytes, hipMemcpyDeviceToHost),
          "plan result");
    std::vector<unsigned> owner;
    for (unsigned e = 0; e < experts; ++e) {
      if ((hist[e] < min_hot) != cold)
        continue;
      owner.insert(owner.end(), hist[e], e);
      while (owner.size() % tile)
        owner.push_back(count);
    }
    if (owner.size() > plan.size()) {
      std::fprintf(stderr, "plan capacity %zu < %zu slots\n", plan.size(),
                   owner.size());
      return false;
    }
    owner.resize(plan.size(), count);
    std::vector<bool> seen(count);
    for (std::size_t i = 0; i < plan.size(); ++i) {
      const unsigned r = plan[i];
      if (owner[i] == count ? r != count
                            : r >= count || seen[r] || indices[r] != owner[i]) {
        std::fprintf(stderr,
                     "plan count=%u experts=%u skew=%d tile=%u min_hot=%u "
                     "cold=%d slot=%zu expected_owner=%u route=%u\n",
                     count, experts, skewed, tile, min_hot, cold, i, owner[i],
                     r);
        return false;
      }
      if (r < count)
        seen[r] = true;
    }
    return true;
  };
  const auto poison = [](DeviceBuf& buf) {
    Check(hipMemset(buf.ptr, 0xff, buf.bytes), "plan poison");
  };
  auto* work = scratch.bytes ? scratch.As<unsigned>() : nullptr;
  poison(narrow);
  PlanLingExperts(idx.As<unsigned>(), count, narrow.As<unsigned>(), experts,
                  work);
  if (!verify(narrow, kExpertTile, 1))
    return false;
  poison(wide);
  PlanLingExpertsWide(idx.As<unsigned>(), count, wide.As<unsigned>(), experts,
                      work);
  if (!verify(wide, kExpertTileWide, 1))
    return false;
  if (count > kLdsRoutes) {
    for (unsigned min_hot : {4u, 8u, 9u}) {
      poison(wide);
      poison(narrow);
      PlanLingExpertShards(idx.As<unsigned>(), count, experts, work,
                           kExpertTileWide, wide.As<unsigned>(),
                           narrow.As<unsigned>(), min_hot);
      if (!verify(wide, kExpertTileWide, min_hot) ||
          !verify(narrow, kExpertTile, min_hot, true))
        return false;
    }
  }
  return true;
}

bool CheckPlans() {
  using namespace gufo::models::ling32_air::hip;
  constexpr LingTensor gate{.ne = {2560, 768, 512}};
  constexpr LingTensor down{.ne = {768, 2560, 512}};
  static_assert(CanReuseLingGateUpPlan(gate, down, 1));
  static_assert(!CanReuseLingGateUpPlan(gate, down, 0));
  static_assert(!CanReuseLingGateUpPlan(gate, down, 2));
  static_assert(!CanReuseLingGateUpPlan(gate, {.ne = {768, 2560, 511}}, 1));
  static_assert(!CanReuseLingGateUpPlan(gate, {.ne = {512, 2560, 512}}, 1));
  static_assert(!CanReuseLingGateUpPlan(gate, {.ne = {768, 2048, 512}}, 1));
  constexpr unsigned partial = 24 * kRoutesPerShard + 341;
  for (unsigned count : {8192u, 8193u, partial, 32768u}) {
    const unsigned experts = count == partial ? 257 : kMaxPlanExperts;
    for (bool skewed : {false, true})
      if (!CheckExpertPlans(count, experts, skewed))
        return false;
    std::printf("expert plans count=%u experts=%u: PASS\n", count, experts);
  }
  return true;
}

struct GateUpCase {
  std::string name;
  std::vector<unsigned> indices;
};

// Independent sampled operator oracle: CPU GGML decoder, FP16 rounding at
// both WMMA inputs, FP64 dot products and SwiGLU. Probe every routed row.
double GateUpOracle(const LingTensor& gate, const LingTensor& up,
                    const std::vector<float>& x, const GateUpCase& sample,
                    unsigned routes, float limit, const std::vector<float>& y) {
  const unsigned k = gate.ne[0], m = gate.ne[1];
  std::vector<float> weights(k);
  double error = 0, norm = 0;
  for (std::size_t r = 0; r < sample.indices.size(); ++r) {
    const unsigned channel = (r * 137 + 63) % m;
    const auto dot = [&](const LingTensor& w) {
      if (!gufo::quant::DequantizeRow(w.type, w.Row(sample.indices[r], channel),
                                      weights.data(), k))
        throw std::runtime_error("gate/up CPU dequantization failed");
      double sum = 0;
      for (unsigned j = 0; j < k; ++j) {
        const double a = static_cast<_Float16>(weights[j]);
        const double b = static_cast<_Float16>(x[(r / routes) * k + j]);
        sum += a * b;
      }
      return sum;
    };
    const double g = dot(gate), u = dot(up);
    const double silu = g / (1.0 + std::exp(-g));
    const double cap = limit;
    const double ref =
        cap > 1e-6 ? std::min(silu, cap) * std::clamp(u, -cap, cap) : silu * u;
    const double diff = y[r * m + channel] - ref;
    error += diff * diff;
    norm += ref * ref;
  }
  return std::sqrt(error / std::max(norm, 1e-30));
}

bool BenchGateUp(const gufo::core::GgufTensorInfo& gi,
                 const gufo::core::GgufTensorInfo& ui,
                 const std::vector<GateUpCase>& samples, unsigned layer,
                 unsigned routes, unsigned experts, float limit, bool quick) {
  using namespace gufo::models::ling32_air::hip;
  auto gate = MakeTensor(gi), up = MakeTensor(ui);
  gate.data = gi.data;
  up.data = ui.data;
  // The FP16 conversion and kernel token offsets use unsigned products.
  // Bound dimensions before narrowing or computing any allocation sizes.
  constexpr auto max_index = std::numeric_limits<unsigned>::max();
  if (!gi.sized || !ui.sized || !gate || !up || gate.n_dims != 3 ||
      up.n_dims != 3 || gate.ne != up.ne || gate.ne[2] != experts || !routes ||
      routes > experts || experts > kMaxPlanExperts || !gate.ne[0] ||
      gate.ne[0] % 256 || gate.ne[0] > max_index / kMaxChunkRows ||
      !gate.ne[1] || gate.ne[1] % 64 || gate.ne[1] > max_index / kMaxRoutes ||
      gate.type != up.type ||
      (gate.type != GgmlType::kQ4_K && gate.type != GgmlType::kQ6_K)) {
    std::fprintf(stderr, "unsupported gate/up pair at layer %u\n", layer);
    return false;
  }
  const std::size_t k = gate.ne[0], m = gate.ne[1];
  const std::size_t bytes = RowBytes(gate.type, k) * m * experts;
  if (!bytes || gate.size_bytes != bytes || up.size_bytes != bytes) {
    std::fprintf(stderr, "invalid gate/up tensor size at layer %u\n", layer);
    return false;
  }
  LoadedTensor lg(gi), lu(ui);
  for (const auto& sample : samples) {
    const unsigned count = sample.indices.size(), rows = count / routes;
    std::vector<unsigned> hist(experts);
    for (unsigned e : sample.indices)
      ++hist[e];
    unsigned bins[5]{};
    for (unsigned n : hist)
      if (n)
        ++bins[(n >= 2) + (n >= 4) + (n >= 8) + (n >= 16)];
    auto xh = RandomInput(rows * k, 77 + rows);
    // Include saturated and unsaturated rows on layers with a clamp.
    if (limit > 1e-6F)
      for (unsigned t = 0; t < rows; t += 8)
        for (unsigned j = 0; j < k; ++j)
          xh[t * k + j] *= 32.0F;
    DeviceBuf x(xh.size() * sizeof(float)),
        half(xh.size() * sizeof(std::uint16_t));
    DeviceBuf idx(count * sizeof(unsigned)), y(count * m * sizeof(float));
    DeviceBuf narrow(LingExpertPlanGroups(count, experts) * kExpertTile *
                     sizeof(unsigned));
    DeviceBuf wide(LingExpertPlanGroupsWide(count, experts) * kExpertTileWide *
                   sizeof(unsigned));
    DeviceBuf scratch(LingExpertPlanScratchWords(count, experts) *
                      sizeof(unsigned));
    Check(hipMemcpy(x.ptr, xh.data(), x.bytes, hipMemcpyHostToDevice),
          "gate/up x");
    Check(hipMemcpy(idx.ptr, sample.indices.data(), idx.bytes,
                    hipMemcpyHostToDevice),
          "gate/up indices");
    std::vector<float> exact(count * m), fp16(count * m), got(count * m);
    // Include all planning, FP16 conversion, fallback and epilogue launches.
    // Poison before an isolated launch so replay cannot hide a missing store.
    const auto measure = [&](unsigned min_hot, std::vector<float>& output) {
      const auto run = [&] {
        if (min_hot == 0) {
          PlanLingExperts(idx.As<unsigned>(), count, narrow.As<unsigned>(),
                          experts, scratch.As<unsigned>());
          LaunchLingTiledExpertsGateUp(lg.tensor, lu.tensor, x.As<float>(),
                                       y.As<float>(), idx.As<unsigned>(),
                                       narrow.As<unsigned>(), count, routes,
                                       limit, experts);
        } else {
          LaunchLingGroupedGateUpFp16(
              lg.tensor, lu.tensor, x.As<float>(), y.As<float>(),
              idx.As<unsigned>(), count, routes, limit, min_hot,
              wide.As<unsigned>(), narrow.As<unsigned>(), half.ptr,
              scratch.As<unsigned>());
        }
      };
      Check(hipMemset(y.ptr, 0xff, y.bytes), "gate/up poison");
      run();
      Check(hipMemcpy(output.data(), y.ptr, y.bytes, hipMemcpyDeviceToHost),
            "gate/up result");
      return TimeMs(run, 2, quick ? 3 : 7);
    };
    const double base = measure(0, exact);
    std::printf(
        "GATE_UP case=%s layer=%u rows=%u k=%zu m=%zu type=%s limit=%g "
        "experts[1,2-3,4-7,8-15,16+]=%u,%u,%u,%u,%u exact_us=%.1f\n",
        sample.name.c_str(), layer, rows, k, m,
        gate.type == GgmlType::kQ4_K ? "Q4_K" : "Q6_K", limit, bins[0], bins[1],
        bins[2], bins[3], bins[4], base * 1e3);
    for (unsigned min_hot : {1u, 4u, 8u, 9u}) {
      const double ms = measure(min_hot, got);
      if (min_hot == 1) {
        fp16 = got;
        const double oracle =
            GateUpOracle(gate, up, xh, sample, routes, limit, fp16);
        std::printf("  sampled_cpu_fp16_rel_l2=%.4g\n", oracle);
        if (!(oracle < 2e-5))
          return false;
      }
      unsigned hot = 0, groups = 0;
      for (unsigned n : hist) {
        if (n >= min_hot) {
          hot += n;
          groups += (n + kExpertTileWide - 1) / kExpertTileWide;
        }
      }
      double err = 0, norm = 0;
      float max_abs = 0;
      for (unsigned r = 0; r < count; ++r) {
        // Each output row must match the independently launched path chosen
        // for its expert, even when scatter order changes between launches.
        const auto& expected =
            hist[sample.indices[r]] >= min_hot ? fp16 : exact;
        const std::size_t off = r * m;
        if (std::memcmp(expected.data() + off, got.data() + off,
                        m * sizeof(float))) {
          std::fprintf(stderr,
                       "gate/up dispatch mismatch route=%u min_hot=%u\n", r,
                       min_hot);
          return false;
        }
        for (std::size_t j = off; j < off + m; ++j) {
          const double d = got[j] - exact[j];
          err += d * d;
          norm += static_cast<double>(exact[j]) * exact[j];
          max_abs = std::max(max_abs, std::abs(got[j] - exact[j]));
        }
      }
      const double rel = std::sqrt(err / std::max(norm, 1e-30));
      std::printf(
          "  min_hot=%u hot_routes=%u hot_tiles=%u us=%.1f speedup=%.3f "
          "max_abs=%.4g rel_l2=%.4g\n",
          min_hot, hot, groups, ms * 1e3, base / ms, max_abs, rel);
      if (!(rel < 2e-3))  // Also rejects NaN/Inf and missing stores.
        return false;
    }
  }
  return true;
}

bool ReplayGateUp(const gufo::core::GgufReader& reader, const std::string& path,
                  bool quick) {
  using namespace gufo::models::ling32_air;
  LingConfig config;
  std::string error;
  if (!ParseLingConfig(reader, &config, &error)) {
    std::fprintf(stderr, "config: %s\n", error.c_str());
    return false;
  }
  const unsigned routes = config.n_expert_used, experts = config.n_expert;
  std::map<unsigned, std::vector<GateUpCase>> cases;
  std::ifstream in(path);
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream ss(line);
    GateUpCase c;
    unsigned layer, rows;
    if (!std::getline(ss, c.name, '\t') || !(ss >> layer >> rows) ||
        config.IsDense(layer) || layer >= config.n_layer || !rows || !routes ||
        experts > hip::kMaxPlanExperts || rows > hip::kMaxChunkRows ||
        rows > hip::kMaxRoutes / routes)
      return false;
    c.indices.resize(rows * routes);
    for (unsigned i = 0; i < c.indices.size(); ++i) {
      char comma;
      if ((i && (!(ss >> comma) || comma != ',')) || !(ss >> c.indices[i]) ||
          c.indices[i] >= experts)
        return false;
    }
    if (!(ss >> std::ws).eof())
      return false;
    cases[layer].push_back(std::move(c));
  }
  if (!in.eof() || cases.empty())
    return false;
  for (const auto& [layer, samples] : cases) {
    const auto prefix = "blk." + std::to_string(layer);
    const auto* g = reader.FindTensor(prefix + ".ffn_gate_exps.weight");
    const auto* u = reader.FindTensor(prefix + ".ffn_up_exps.weight");
    if (!g || !u || g->dimensions.size() != 3 ||
        g->dimensions[0] != config.hidden_size ||
        g->dimensions[1] != config.n_ff_exp ||
        !BenchGateUp(*g, *u, samples, layer, routes, experts,
                     config.ClampExp(layer), quick))
      return false;
  }
  return true;
}

void WmmaExperts(const gufo::core::GgufReader& reader,
                 const std::string& hist_path) {
  using namespace gufo::models::ling32_air::hip;
  std::vector<int> hist(512, 0);
  {
    std::ifstream in(hist_path);
    if (!in) {
      std::fprintf(stderr, "cannot open histogram %s\n", hist_path.c_str());
      return;
    }
    std::string text((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
    for (char& ch : text)
      if (ch == ',' || ch == '\n' || ch == ' ')
        ch = ' ';
    std::stringstream ss(text);
    int v = 0;
    for (int i = 0; i < 512 && (ss >> v); ++i)
      hist[i] = v;
  }
  const auto* gi = reader.FindTensor("blk.2.ffn_gate_exps.weight");
  const auto* ui = reader.FindTensor("blk.2.ffn_up_exps.weight");
  const auto* di = reader.FindTensor("blk.2.ffn_down_exps.weight");
  if (gi == nullptr || ui == nullptr || di == nullptr)
    return;
  LoadedTensor lg(*gi), lu(*ui), ld(*di);
  const unsigned tokens = 512, routes = 8;
  const unsigned count = tokens * routes;
  const std::size_t h = lg.in_dim, ff = lg.out_dim;
  const std::size_t dh = ld.out_dim;
  const std::size_t dk = ld.in_dim;
  std::vector<unsigned> host_idx;
  host_idx.reserve(count);
  for (unsigned e = 0; e < 512; ++e)
    for (int k = 0; k < hist[e]; ++k)
      host_idx.push_back(e);
  if (host_idx.size() != count) {
    std::fprintf(stderr, "histogram sum %zu != %u\n", host_idx.size(), count);
    return;
  }
  DeviceBuf idx(count * sizeof(unsigned));
  DeviceBuf plan(
      LingExpertPlanGroups(count, 512) * kExpertTile * sizeof(unsigned), true);
  Check(hipMemcpy(idx.ptr, host_idx.data(), count * sizeof(unsigned),
                  hipMemcpyHostToDevice),
        "idx");
  PlanLingExperts(idx.As<unsigned>(), count, plan.As<unsigned>());
  DeviceBuf x(tokens * h * sizeof(float));
  const auto xh = RandomInput(tokens * h, 77);
  Check(hipMemcpy(x.ptr, xh.data(), xh.size() * sizeof(float),
                  hipMemcpyHostToDevice),
        "x");
  DeviceBuf gate_buf(count * ff * sizeof(float), true);
  DeviceBuf up_buf(count * ff * sizeof(float), true);
  DeviceBuf act_buf(count * ff * sizeof(float), true);
  DeviceBuf down_buf(count * dh * sizeof(float), true);
  DeviceBuf down_in(count * dk * sizeof(float));
  const auto dih = RandomInput(count * dk, 78);
  Check(hipMemcpy(down_in.ptr, dih.data(), dih.size() * sizeof(float),
                  hipMemcpyHostToDevice),
        "down in");
  const double exact_gu_ms = TimeMs(
      [&] {
        LaunchLingTiledExpertsGateUp(
            lg.tensor, lu.tensor, x.As<float>(), act_buf.As<float>(),
            idx.As<unsigned>(), plan.As<unsigned>(), count, routes, 0.0F, 512);
      },
      1, 3);
  const double exact_down_ms = TimeMs(
      [&] {
        LaunchLingTiledExperts(ld.tensor, down_in.As<float>(),
                               down_buf.As<float>(), idx.As<unsigned>(),
                               plan.As<unsigned>(), count, 1, 512);
      },
      1, 3);
  // Per-count WMMA kernel times on real expert-0 slices (weight traffic is
  // identical across experts; per-batch timings are exact kernel measurements).
  const unsigned max_c = *std::max_element(hist.begin(), hist.end());
  const std::size_t max_c_use = std::max<unsigned>(max_c, 1);
  DeviceBuf xw(max_c_use * h * sizeof(float));
  DeviceBuf qw(gufo::hip::QuantizedActivationBytes(max_c_use, h));
  DeviceBuf yw(max_c_use * ff * sizeof(float), true);
  DeviceBuf xdw(max_c_use * dk * sizeof(float));
  DeviceBuf qdw(gufo::hip::QuantizedActivationBytes(max_c_use, dk));
  DeviceBuf ydw(max_c_use * dh * sizeof(float), true);
  LingTensor g0 = lg.tensor;
  LingTensor u0 = lu.tensor;
  LingTensor d0 = ld.tensor;
  g0.ne = {static_cast<std::uint64_t>(h), static_cast<std::uint64_t>(ff), 1};
  u0.ne = {static_cast<std::uint64_t>(h), static_cast<std::uint64_t>(ff), 1};
  d0.ne = {static_cast<std::uint64_t>(dk), static_cast<std::uint64_t>(dh), 1};
  std::vector<double> gate_t(max_c + 1, 0.0), up_t(max_c + 1, 0.0),
      down_t(max_c + 1, 0.0), quant_h_t(max_c + 1, 0.0),
      quant_d_t(max_c + 1, 0.0);
  for (unsigned c = 1; c <= max_c; ++c) {
    bool present = false;
    for (int v : hist)
      if (v == c)
        present = true;
    if (!present)
      continue;
    quant_h_t[c] = TimeMs(
        [&] {
          gufo::hip::LaunchQuantizeActivationQ8_1FromFp32(
              xw.As<float>(), qw.ptr, c, h, nullptr);
        },
        1, 2);
    gate_t[c] = TimeMs(
        [&] {
          ::gufo::hip::LaunchBatchedQuantGEMMPreQuantized(
              lg.tensor.type, g0.data, qw.ptr, yw.As<float>(), c, ff, h,
              nullptr);
        },
        1, 2);
    up_t[c] = TimeMs(
        [&] {
          ::gufo::hip::LaunchBatchedQuantGEMMPreQuantized(
              lu.tensor.type, u0.data, qw.ptr, yw.As<float>(), c, ff, h,
              nullptr);
        },
        1, 2);
    quant_d_t[c] = TimeMs(
        [&] {
          gufo::hip::LaunchQuantizeActivationQ8_1FromFp32(
              xdw.As<float>(), qdw.ptr, c, dk, nullptr);
        },
        1, 2);
    down_t[c] = TimeMs(
        [&] {
          ::gufo::hip::LaunchBatchedQuantGEMMPreQuantized(
              ld.tensor.type, d0.data, qdw.ptr, ydw.As<float>(), c, dh, dk,
              nullptr);
        },
        1, 2);
  }
  double wmma_gu_ms = 0, wmma_down_ms = 0;
  for (unsigned e = 0; e < 512; ++e) {
    const unsigned c = static_cast<unsigned>(hist[e]);
    if (c == 0)
      continue;
    wmma_gu_ms += quant_h_t[c] + gate_t[c] + up_t[c];
    wmma_down_ms += quant_d_t[c] + down_t[c];
  }
  // One representative quality comparison at c=8 for gate.
  const unsigned qc = std::min<unsigned>(8, max_c_use);
  DeviceBuf xq(qc * h * sizeof(float));
  const auto xqh = RandomInput(qc * h, 88);
  Check(hipMemcpy(xq.ptr, xqh.data(), xqh.size() * sizeof(float),
                  hipMemcpyHostToDevice),
        "xq");
  DeviceBuf qq(gufo::hip::QuantizedActivationBytes(qc, h));
  gufo::hip::LaunchQuantizeActivationQ8_1FromFp32(xq.As<float>(), qq.ptr, qc, h,
                                                  nullptr);
  DeviceBuf yq(qc * ff * sizeof(float), true);
  DeviceBuf yref(qc * ff * sizeof(float), true);
  ::gufo::hip::LaunchBatchedQuantGEMMPreQuantized(
      g0.type, g0.data, qq.ptr, yq.As<float>(), qc, ff, h, nullptr);
  LaunchLingProjection(g0, xq.As<float>(), yref.As<float>(), qc,
                       static_cast<std::uint32_t>(h),
                       static_cast<std::uint32_t>(ff));
  Check(hipDeviceSynchronize(), "quality sync");
  std::vector<float> hq(qc * ff), hr(qc * ff);
  Check(hipMemcpy(hq.data(), yq.ptr, hq.size() * sizeof(float),
                  hipMemcpyDeviceToHost),
        "hq");
  Check(hipMemcpy(hr.data(), yref.ptr, hr.size() * sizeof(float),
                  hipMemcpyDeviceToHost),
        "hr");
  const Stats st = Compare(hr, hq);
  std::printf(
      "WMMA_EXPERT natural_l2_chunk512 exact_gu=%.1f us exact_down=%.1f us "
      "wmma_gu_model=%.1f us wmma_down_model=%.1f us "
      "gu_speedup=%.2f down_speedup=%.2f quality_max=%.4g rel=%.3g cos=%.7f\n",
      exact_gu_ms * 1e3, exact_down_ms * 1e3, wmma_gu_ms * 1e3,
      wmma_down_ms * 1e3, exact_gu_ms / std::max(1e-9, wmma_gu_ms),
      exact_down_ms / std::max(1e-9, wmma_down_ms), st.max_abs, st.rel_l2,
      st.cosine);

  // Real grouped Expert Down WMMA path: wide plan + prepare + grouped WMMA on
  // the actual routing histogram, compared against the exact tiled down call.
  const unsigned wide_groups = LingExpertPlanGroupsWide(count, kMaxWideExperts);
  DeviceBuf wide_plan(wide_groups * kExpertTileWide * sizeof(unsigned), true);
  const std::size_t scratch_bytes =
      LingExpertDownWmmaScratchBytes(wide_groups, static_cast<unsigned>(dk));
  DeviceBuf wmma_scratch(scratch_bytes, true);
  const std::size_t q8_bytes =
      static_cast<std::size_t>(wide_groups) * (dk / 32) * 576;
  float* sums =
      reinterpret_cast<float*>(static_cast<char*>(wmma_scratch.ptr) + q8_bytes);
  DeviceBuf down_ref(count * dh * sizeof(float), true);
  DeviceBuf down_wmma(count * dh * sizeof(float), true);
  PlanLingExpertsWide(idx.As<unsigned>(), count, wide_plan.As<unsigned>());
  const double real_exact_ms = TimeMs(
      [&] {
        LaunchLingTiledExperts(ld.tensor, down_in.As<float>(),
                               down_ref.As<float>(), idx.As<unsigned>(),
                               plan.As<unsigned>(), count, 1, 512);
      },
      2, 5);
  const double real_wmma_ms = TimeMs(
      [&] {
        PlanLingExpertsWide(idx.As<unsigned>(), count,
                            wide_plan.As<unsigned>());
        LaunchLingTiledExpertsDownWmma(
            ld.tensor, down_in.As<float>(), down_wmma.As<float>(),
            idx.As<unsigned>(), wide_plan.As<unsigned>(), count, wide_groups,
            wmma_scratch.ptr, sums, 512);
      },
      2, 5);
  Check(hipDeviceSynchronize(), "grouped expert down sync");
  std::vector<float> href(count * dh), hwmma(count * dh);
  Check(hipMemcpy(href.data(), down_ref.ptr, href.size() * sizeof(float),
                  hipMemcpyDeviceToHost),
        "down ref copy");
  Check(hipMemcpy(hwmma.data(), down_wmma.ptr, hwmma.size() * sizeof(float),
                  hipMemcpyDeviceToHost),
        "down wmma copy");
  const Stats real_st = Compare(href, hwmma);
  const unsigned active_experts = static_cast<unsigned>(
      std::count_if(hist.begin(), hist.end(), [](int v) { return v > 0; }));
  const unsigned used_groups = LingExpertPlanGroupsWide(count, 512);
  const double fill =
      used_groups ? static_cast<double>(count) /
                        (static_cast<double>(used_groups) * kExpertTileWide)
                  : 0.0;
  std::printf(
      "WMMA_EXPERT_REAL count=%u experts=%u groups=%u fill=%.3f "
      "exact=%.1f us wmma=%.1f us speedup=%.2f max=%.4g mean=%.4g "
      "rel=%.3g cos=%.7f nan=%zu\n",
      count, active_experts, used_groups, fill, real_exact_ms * 1e3,
      real_wmma_ms * 1e3, real_exact_ms / std::max(1e-9, real_wmma_ms),
      real_st.max_abs, real_st.mean_abs, real_st.rel_l2, real_st.cosine,
      real_st.nan);
  // Grouped FP16 expert down on the same real route histogram.
  const std::size_t fp16_scratch_bytes =
      LingExpertDownFp16ScratchBytes(wide_groups, static_cast<unsigned>(dk));
  DeviceBuf fp16_scratch(fp16_scratch_bytes, true);
  DeviceBuf down_fp16(count * dh * sizeof(float), true);
  const double real_fp16_ms = TimeMs(
      [&] {
        PlanLingExpertsWide(idx.As<unsigned>(), count,
                            wide_plan.As<unsigned>());
        LaunchLingTiledExpertsDownFp16(
            ld.tensor, down_in.As<float>(), down_fp16.As<float>(),
            idx.As<unsigned>(), wide_plan.As<unsigned>(), count, wide_groups,
            fp16_scratch.ptr, 512);
      },
      2, 5);
  Check(hipDeviceSynchronize(), "grouped expert down fp16 sync");
  std::vector<float> hfp16(count * dh);
  Check(hipMemcpy(hfp16.data(), down_fp16.ptr, hfp16.size() * sizeof(float),
                  hipMemcpyDeviceToHost),
        "down fp16 copy");
  const Stats fp16_st = Compare(href, hfp16);
  std::printf(
      "WMMA_EXPERT_FP16 count=%u experts=%u groups=%u fill=%.3f "
      "exact=%.1f us fp16=%.1f us speedup=%.2f max=%.4g mean=%.4g "
      "rel=%.3g cos=%.7f nan=%zu scratch=%zu\n",
      count, active_experts, used_groups, fill, real_exact_ms * 1e3,
      real_fp16_ms * 1e3, real_exact_ms / std::max(1e-9, real_fp16_ms),
      fp16_st.max_abs, fp16_st.mean_abs, fp16_st.rel_l2, fp16_st.cosine,
      fp16_st.nan, fp16_scratch_bytes);

  // Time the complete pair, including planning. Compare route-major outputs,
  // not the order of slots assigned by atomic scatter. The split control must
  // still rebuild the full Down plan, even when this histogram is all hot.
  if (!CanReuseLingGateUpPlan(lg.tensor, ld.tensor, 1) || lg.slices != 512)
    throw std::runtime_error("incompatible grouped expert shapes");
  for (unsigned min_hot : {1u, 9u}) {
    const bool reuse = CanReuseLingGateUpPlan(lg.tensor, ld.tensor, min_hot);
    for (bool fp16 : {true, false}) {
      const auto run = [&](bool share) {
        LaunchLingGroupedGateUpFp16(
            lg.tensor, lu.tensor, x.As<float>(), act_buf.As<float>(),
            idx.As<unsigned>(), count, routes, 0.0F, min_hot,
            wide_plan.As<unsigned>(), plan.As<unsigned>(), down_buf.ptr);
        if (!share)
          PlanLingExpertsWide(idx.As<unsigned>(), count,
                              wide_plan.As<unsigned>());
        if (fp16)
          LaunchLingTiledExpertsDownFp16(
              ld.tensor, act_buf.As<float>(), down_wmma.As<float>(),
              idx.As<unsigned>(), wide_plan.As<unsigned>(), count, wide_groups,
              fp16_scratch.ptr);
        else
          LaunchLingTiledExpertsDownWmma(
              ld.tensor, act_buf.As<float>(), down_wmma.As<float>(),
              idx.As<unsigned>(), wide_plan.As<unsigned>(), count, wide_groups,
              wmma_scratch.ptr, sums);
      };
      const auto capture = [&](bool share, std::vector<float>& output) {
        Check(hipMemset(down_wmma.ptr, 0xff, down_wmma.bytes), "pair poison");
        run(share);
        Check(hipMemcpy(output.data(), down_wmma.ptr, down_wmma.bytes,
                        hipMemcpyDeviceToHost),
              "paired expert result");
      };
      capture(false, href);
      capture(reuse, hwmma);
      const Stats pair = Compare(href, hwmma);
      if (!pair.same || pair.nan || reuse != (min_hot == 1))
        throw std::runtime_error("grouped expert plan reuse mismatch");
      const double base = TimeMs([&] { run(false); }, 2, 5);
      const double ms = TimeMs([&] { run(reuse); }, 2, 5);
      std::printf(
          "WMMA_EXPERT_PAIR min_hot=%u down=%s reuse=%d "
          "replan_us=%.1f pair_us=%.1f bit_exact=1\n",
          min_hot, fp16 ? "fp16" : "int8", reuse, base * 1e3, ms * 1e3);
    }
  }
}

void SweepExperts(const gufo::core::GgufReader& reader, bool quick) {
  using namespace gufo::models::ling32_air::hip;
  // Down projection: test Rows variants.
  for (const char* name : {"blk.2.ffn_down_exps.weight"}) {
    const auto* info = reader.FindTensor(name);
    if (info == nullptr)
      continue;
    LoadedTensor lt(*info);
    for (unsigned rows : {8u, 16u, 32u, 64u, 128u, 256u, 512u}) {
      const unsigned routes = 8;
      const unsigned count = rows * routes;
      const std::size_t m = lt.out_dim, k = lt.in_dim;
      DeviceBuf x(count * k * sizeof(float));
      DeviceBuf idx(count * sizeof(unsigned));
      DeviceBuf plan(
          LingExpertPlanGroups(count, 512) * kExpertTile * sizeof(unsigned),
          true);
      DeviceBuf yref(count * m * sizeof(float), true);
      DeviceBuf y(count * m * sizeof(float), true);
      const auto xh = RandomInput(count * k, 91 + rows);
      std::vector<unsigned> ih(count);
      std::uint32_t state = 7 + rows;
      for (unsigned i = 0; i < count; ++i) {
        state = state * 1664525U + 1013904223U;
        ih[i] = (state >> 8) % 512;
      }
      Check(hipMemcpy(x.ptr, xh.data(), xh.size() * sizeof(float),
                      hipMemcpyHostToDevice),
            "x");
      Check(hipMemcpy(idx.ptr, ih.data(), ih.size() * sizeof(unsigned),
                      hipMemcpyHostToDevice),
            "idx");
      PlanLingExperts(idx.As<unsigned>(), count, plan.As<unsigned>());
      for (unsigned r = 0; r < count; ++r) {
        gufo::hip::LaunchGEMV(
            static_cast<const char*>(lt.tensor.data) +
                static_cast<std::size_t>(ih[r]) *
                    gufo::models::ling32_air::RowBytes(lt.tensor.type, k) * m,
            lt.tensor.type, x.As<float>() + r * k, yref.As<float>() + r * m, m,
            k);
      }
      std::vector<float> ref(count * m);
      Check(hipMemcpy(ref.data(), yref.ptr, ref.size() * sizeof(float),
                      hipMemcpyDeviceToHost),
            "ref");
      const char* labels[] = {"r2", "r3", "r4", "r5", "r6"};
      for (int v = 0; v < 5; ++v) {
        const auto launch = [&] {
          LaunchLingTiledExpertsSweep(v, lt.tensor, x.As<float>(),
                                      y.As<float>(), idx.As<unsigned>(),
                                      plan.As<unsigned>(), count, 1, 512);
        };
        launch();
        Check(hipDeviceSynchronize(), "sw");
        std::vector<float> got(count * m);
        Check(hipMemcpy(got.data(), y.ptr, got.size() * sizeof(float),
                        hipMemcpyDeviceToHost),
              "got");
        const bool same = std::memcmp(ref.data(), got.data(),
                                      ref.size() * sizeof(float)) == 0;
        const double ms = TimeMs(launch, 2, quick ? 4 : 7);
        std::printf("ESWEEP down rows=%2u %s %8.1f us same=%d\n", rows,
                    labels[v], ms * 1e3, same ? 1 : 0);
      }
    }
  }
  // Gate/up fused SwiGLU: test Rows variants.
  const auto* gi = reader.FindTensor("blk.2.ffn_gate_exps.weight");
  const auto* ui = reader.FindTensor("blk.2.ffn_up_exps.weight");
  if (gi != nullptr && ui != nullptr) {
    LoadedTensor lg(*gi), lu(*ui);
    for (unsigned rows : {8u, 16u, 32u, 64u, 128u, 256u, 512u}) {
      const unsigned routes = 8;
      const unsigned count = rows * routes;
      const std::size_t in = lg.in_dim, out = lg.out_dim;
      DeviceBuf x(rows * in * sizeof(float));
      DeviceBuf idx(count * sizeof(unsigned));
      DeviceBuf plan(
          LingExpertPlanGroups(count, 512) * kExpertTile * sizeof(unsigned),
          true);
      DeviceBuf rg(count * out * sizeof(float), true);
      DeviceBuf ru(count * out * sizeof(float), true);
      DeviceBuf ref(count * out * sizeof(float), true);
      DeviceBuf y(count * out * sizeof(float), true);
      const auto xh = RandomInput(rows * in, 191 + rows);
      std::vector<unsigned> ih(count);
      std::uint32_t state = 17 + rows;
      for (unsigned i = 0; i < count; ++i) {
        state = state * 1664525U + 1013904223U;
        ih[i] = (state >> 8) % 512;
      }
      Check(hipMemcpy(x.ptr, xh.data(), xh.size() * sizeof(float),
                      hipMemcpyHostToDevice),
            "x");
      Check(hipMemcpy(idx.ptr, ih.data(), ih.size() * sizeof(unsigned),
                      hipMemcpyHostToDevice),
            "idx");
      PlanLingExperts(idx.As<unsigned>(), count, plan.As<unsigned>());
      for (unsigned r = 0; r < count; ++r) {
        const unsigned tok = r / routes;
        gufo::hip::LaunchGEMV(
            static_cast<const char*>(lg.tensor.data) +
                static_cast<std::size_t>(ih[r]) *
                    gufo::models::ling32_air::RowBytes(lg.tensor.type, in) *
                    out,
            lg.tensor.type, x.As<float>() + tok * in, rg.As<float>() + r * out,
            out, in);
        gufo::hip::LaunchGEMV(
            static_cast<const char*>(lu.tensor.data) +
                static_cast<std::size_t>(ih[r]) *
                    gufo::models::ling32_air::RowBytes(lu.tensor.type, in) *
                    out,
            lu.tensor.type, x.As<float>() + tok * in, ru.As<float>() + r * out,
            out, in);
      }
      LaunchLingSwiGluClamp(rg.As<float>(), ru.As<float>(), ref.As<float>(),
                            static_cast<std::uint32_t>(count * out), 0.0F);
      std::vector<float> refh(count * out);
      Check(hipMemcpy(refh.data(), ref.ptr, refh.size() * sizeof(float),
                      hipMemcpyDeviceToHost),
            "ref");
      const char* labels[] = {"r1", "r2", "r3", "r4"};
      for (int v = 0; v < 4; ++v) {
        const auto launch = [&] {
          LaunchLingTiledExpertsGateUpSweep(
              v, lg.tensor, lu.tensor, x.As<float>(), y.As<float>(),
              idx.As<unsigned>(), plan.As<unsigned>(), count, routes, 0.0F,
              512);
        };
        launch();
        Check(hipDeviceSynchronize(), "sw");
        std::vector<float> got(count * out);
        Check(hipMemcpy(got.data(), y.ptr, got.size() * sizeof(float),
                        hipMemcpyDeviceToHost),
              "got");
        const bool same = std::memcmp(refh.data(), got.data(),
                                      refh.size() * sizeof(float)) == 0;
        const double ms = TimeMs(launch, 2, quick ? 4 : 7);
        std::printf("ESWEEP gateup rows=%2u %s %8.1f ur same=%d\n", rows,
                    labels[v], ms * 1e3, same ? 1 : 0);
      }
    }
  }
}

void SweepDense(const gufo::core::GgufReader& reader, bool quick) {
  const struct {
    const char* name;
    const char* tensor;
    bool q4;
  } items[] = {
      {"q4_dense", "blk.0.ffn_gate.weight", true},
      {"q6_dense", "blk.0.ffn_down.weight", false},
  };
  const char* q4_labels[] = {
      "base b8 r3 t1 mw12",  "b8 r3 t1 mw6",        "b8 r4 t1 mw12",
      "b8 r4 t1 mw6",        "b8 r6 t1 mw4",        "b8 r3 t2 mw12",
      "b8 r4 t2 mw8",        "b16 r1 t1 ll32 mw12", "b16 r2 t1 ll32 mw12",
      "b16 r1 t1 ll16 mw12", "b16 r2 t1 ll16 mw12", "b16 r1 t1 ll16 mw6",
      "b32 r1 t1 ll16 mw8",
  };
  const char* q6_labels[] = {
      "base b16 r2 ll16 mw12", "b16 r2 ll16 mw6",    "b16 r1 ll16 mw12",
      "b16 r2 ll32 mw12",      "b8 r2 t1 ll32 mw12", "b8 r3 t1 ll32 mw12",
      "b8 r4 t1 ll32 mw8",     "b8 r2 t2 ll32 mw12", "b32 r1 ll16 mw8",
  };
  for (const auto& item : items) {
    const auto* info = reader.FindTensor(item.tensor);
    if (info == nullptr)
      continue;
    LoadedTensor lt(*info);
    const unsigned total = 64;
    const std::size_t m = lt.out_dim, k = lt.in_dim;
    DeviceBuf x(total * k * sizeof(float));
    DeviceBuf y(static_cast<std::size_t>(total) * m * sizeof(float), true);
    DeviceBuf yref(static_cast<std::size_t>(total) * m * sizeof(float), true);
    const auto xh = RandomInput(total * k, 991);
    Check(hipMemcpy(x.ptr, xh.data(), xh.size() * sizeof(float),
                    hipMemcpyHostToDevice),
          "sweep x");
    TimeMs(
        [&] {
          for (unsigned i = 0; i < total; ++i) {
            gufo::hip::LaunchGEMV(lt.tensor.data, lt.tensor.type,
                                  x.As<float>() + i * k,
                                  yref.As<float>() + i * m, m, k);
          }
        },
        1, 2);
    std::vector<float> ref(static_cast<std::size_t>(total) * m);
    Check(hipMemcpy(ref.data(), yref.ptr, ref.size() * sizeof(float),
                    hipMemcpyDeviceToHost),
          "sweep ref");
    if (item.q4) {
      for (int v = 0; v < 13; ++v)
        BenchExactSweepVariant(v, q4_labels[v], lt, total, ref, x, y, quick);
    } else {
      for (int v = 0; v < 9; ++v)
        BenchExactSweepVariant(v, q6_labels[v], lt, total, ref, x, y, quick);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--plan-check")
    return CheckPlans() ? 0 : 1;
  if (argc >= 2 && std::string(argv[1]) == "--router-bench") {
    if (argc > 3 || (argc == 3 && std::string(argv[2]) != "--quick"))
      return 2;
    return BenchRouter(nullptr, argc == 3) ? 0 : 1;
  }
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: %s --plan-check\n"
                 "       %s [GGUF] --router-bench [--quick]\n"
                 "       %s GGUF [--quick] [--gate-up-routes routes.tsv] "
                 "[--gate-up-q6-control]\n",
                 argv[0], argv[0], argv[0]);
    return 2;
  }
  bool quick = false;
  bool router_bench = false;
  bool sweep = false;
  bool expert_sweep = false;
  bool wmma_experts = false;
  bool fused = false;
  std::string hist_path, route_path;
  bool q6_control = false;
  for (int i = 2; i < argc; ++i) {
    if (std::string(argv[i]) == "--quick")
      quick = true;
    if (std::string(argv[i]) == "--router-bench")
      router_bench = true;
    if (std::string(argv[i]) == "--sweep")
      sweep = true;
    if (std::string(argv[i]) == "--expert-sweep")
      expert_sweep = true;
    if (std::string(argv[i]) == "--wmma-experts") {
      wmma_experts = true;
      if (i + 1 < argc)
        hist_path = argv[++i];
    }
    if (std::string(argv[i]) == "--gate-up-routes") {
      if (++i >= argc || !*argv[i])
        return 2;
      route_path = argv[i];
      continue;
    }
    if (std::string(argv[i]) == "--gate-up-q6-control")
      q6_control = true;
    if (std::string(argv[i]) == "--fused")
      fused = true;
  }
  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(
      argv[1], &error, {.allow_unsized_tensors = true});
  if (!reader) {
    std::fprintf(stderr, "open: %s\n", error.c_str());
    return 1;
  }
  if (router_bench)
    return BenchRouter(&*reader, quick) ? 0 : 1;
  if (q6_control) {
    // This Q4_K_M checkpoint has no Q6_K Gate/Up pair. Exercise both
    // projections on distinct real Q6_K weights, not a model timing claim.
    const auto* g = reader->FindTensor("blk.2.ffn_down_exps.weight");
    const auto* u = reader->FindTensor("blk.3.ffn_down_exps.weight");
    GateUpCase control{"Q6_down_pair_control", {}};
    unsigned singleton = 34;
    for (unsigned t = 0; t < 33; ++t)
      for (unsigned n : {1u, 3u, 4u, 7u, 8u, 9u, 16u, 33u})
        control.indices.push_back(t < n ? n : singleton++);
    if (!g || !u || g->type != GgmlType::kQ6_K ||
        !BenchGateUp(*g, *u, {control}, 2, 8, 512, 4.0F, true))
      return 1;
    if (route_path.empty())
      return 0;
  }
  if (!route_path.empty()) {
    if (!ReplayGateUp(*reader, route_path, quick)) {
      std::fprintf(stderr, "gate/up replay failed: %s\n", route_path.c_str());
      return 1;
    }
    return 0;
  }
  if (fused && !CheckFused(*reader)) {
    return 1;
  }
  if (sweep) {
    SweepDense(*reader, quick);
    return 0;
  }
  if (expert_sweep) {
    SweepExperts(*reader, quick);
    return 0;
  }
  if (wmma_experts) {
    WmmaExperts(*reader, hist_path);
    return 0;
  }
  const struct {
    const char* name;
    const char* tensor;
  } projs[] = {
      {"q4_qkv", "blk.3.attn_q.weight"},
      {"q4_dense", "blk.0.ffn_gate.weight"},
      {"q6_dense", "blk.0.ffn_down.weight"},
      {"q4_shexp", "blk.2.ffn_gate_shexp.weight"},
      {"q6_shexp", "blk.2.ffn_down_shexp.weight"},
      {"q4_eh", "blk.42.nextn.eh_proj.weight"},
  };
  const std::vector<unsigned> batches =
      quick ? std::vector<unsigned>{4, 8, 16, 32, 64}
            : std::vector<unsigned>{1,  2,  3,  4,  5,  7,  8,  12, 16,
                                    17, 24, 32, 33, 48, 62, 63, 64};
  for (const auto& p : projs) {
    const auto* info = reader->FindTensor(p.tensor);
    if (info == nullptr)
      continue;
    LoadedTensor lt(*info);
    for (unsigned b : batches) {
      if (b == 1)
        continue;  // scalar GEMV is the reference for M=1
      BenchProjection(lt, p.name, b, quick);
    }
  }
  for (const char* name :
       {"blk.2.ffn_gate_exps.weight", "blk.2.ffn_down_exps.weight"}) {
    const auto* info = reader->FindTensor(name);
    if (info == nullptr)
      continue;
    LoadedTensor lt(*info);
    for (unsigned rows :
         (quick ? std::vector<unsigned>{1, 2, 4, 8, 16, 32, 64}
                : std::vector<unsigned>{1, 2, 3, 4, 8, 16, 32, 64})) {
      BenchExperts(lt, name, rows, quick);
    }
    if (!quick) {
      const auto* head = reader->FindTensor("output.weight");
      if (head != nullptr) {
        LoadedTensor hl(*head);
        for (unsigned b : {4u, 16u, 32u, 64u}) {
          BenchProjection(hl, "head", b, quick);
        }
      }
    }
  }
  return 0;
}
