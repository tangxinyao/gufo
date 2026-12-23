// Independent Ling-3.2-air MLA attention microbenchmark and bit-exact check.
// Usage: ling32_mla_bench [--contexts a,b,...] [--rows a,b,...]
//        [--variants 0,1,2,3,4] [--reps N] [--verify] [--split-kv 1,16,64,128]
// --split-kv compares single-row Exact, staged split and fused split decode.
// With --verify, also replay FP32 fused batches (--rows 1..64) row by row.
// --kv-precision runs only fused decode, comparing FP32, FP16 latent + FP32
// RoPE, FP16 and BF16 cache storage at --split-kv counts (default 128).
// With --verify also check against CPU FP64 (including a peaked-score case).
//
// Uses the real model's MLA geometry (32 heads, kv_lora_rank 512, rope 64,
// qk head 192) and a synthetic [position][576] latent KV cache.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "src/models/ling32_air/kernels/ling_kernels.hpp"

namespace {

using gufo::models::ling32_air::hip::LaunchLingMlaAttentionVariant;
using gufo::models::ling32_air::hip::LaunchLingMlaFusedSplitKv;
using gufo::models::ling32_air::hip::LaunchLingMlaFusedSplitKvBench;
using gufo::models::ling32_air::hip::LaunchLingMlaFusedSplitKvRows;
using gufo::models::ling32_air::hip::LaunchLingMlaTwoPhase;
using gufo::models::ling32_air::hip::LaunchLingMlaTwoPhaseSplitKv;
using gufo::models::ling32_air::hip::LingMlaKvFormat;

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
  }
}

std::vector<std::uint32_t> ParseList(const char* text) {
  std::vector<std::uint32_t> out;
  std::string s(text);
  std::size_t pos = 0;
  while (pos < s.size()) {
    const auto comma = s.find(',', pos);
    out.push_back(static_cast<std::uint32_t>(std::stoul(s.substr(
        pos, comma == std::string::npos ? std::string::npos : comma - pos))));
    if (comma == std::string::npos)
      break;
    pos = comma + 1;
  }
  return out;
}

float RandValue(std::uint32_t& state) {
  state = state * 1664525u + 1013904223u;
  return (static_cast<float>(state >> 8) / 16777216.0F - 0.5F) * 0.2F;
}

constexpr std::uint32_t kHeads = 32;
constexpr std::uint32_t kKvRank = 512;
constexpr std::uint32_t kRope = 64;
constexpr std::uint32_t kKvDim = kKvRank + kRope;
constexpr std::uint32_t kQk = 192;

// Pack outside timing. Keep the rounded inputs for a separate FP64 oracle:
// kernel error on stored values is distinct from drift due to quantization.
std::vector<std::uint16_t> PackKv(LingMlaKvFormat format, const float* src,
                                  unsigned ctx, std::vector<float>& rounded) {
  const bool mixed = format == LingMlaKvFormat::Fp16Latent;
  const unsigned width = mixed ? kKvRank : kKvDim;
  std::vector<std::uint16_t> packed(std::size_t(ctx) *
                                    (kKvDim + (mixed ? kRope : 0)));
  auto* dst = packed.data();
  for (unsigned t = 0; t < ctx; ++t, src += kKvDim) {
    for (unsigned d = 0; d < width; ++d) {
      float value;
      if (format == LingMlaKvFormat::Bf16) {
        const auto bits = std::bit_cast<std::uint32_t>(src[d]);
        const auto bf = (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
        *dst++ = static_cast<std::uint16_t>(bf);
        value = std::bit_cast<float>(bf << 16);
      } else {
        const auto half = static_cast<_Float16>(src[d]);
        *dst++ = std::bit_cast<std::uint16_t>(half);
        value = half;
      }
      if (!rounded.empty())
        rounded[std::size_t(t) * kKvDim + d] = value;
    }
    if (mixed) {
      std::memcpy(dst, src + kKvRank, kRope * sizeof(float));
      dst += 2 * kRope;
    }
  }
  return packed;
}

// Direct, unsplit attention. Materialize each head's scores and normalize
// against the global maximum, independent of the device online recurrence.
std::vector<double> Reference(const float* q, const float* q_all,
                              const float* cache, std::uint32_t ctx) {
  std::vector<double> result(kHeads * kKvRank), scores(ctx);
  for (unsigned h = 0; h < kHeads; ++h) {
    const float* latent = q + h * kKvRank;
    const float* rope = q_all + h * kQk + (kQk - kRope);
    for (unsigned t = 0; t < ctx; ++t) {
      const float* row = cache + static_cast<std::size_t>(t) * kKvDim;
      double dot = 0;
      for (unsigned d = 0; d < kKvRank; ++d)
        dot += double(latent[d]) * row[d];
      for (unsigned d = 0; d < kRope; ++d)
        dot += double(rope[d]) * row[kKvRank + d];
      scores[t] = dot / std::sqrt(double(kQk));
    }
    const double maximum = *std::max_element(scores.begin(), scores.end());
    double sum = 0;
    double* dst = result.data() + h * kKvRank;
    for (unsigned t = 0; t < ctx; ++t) {
      const double weight = std::exp(scores[t] - maximum);
      sum += weight;
      const float* row = cache + static_cast<std::size_t>(t) * kKvDim;
      for (unsigned d = 0; d < kKvRank; ++d)
        dst[d] += weight * row[d];
    }
    for (unsigned d = 0; d < kKvRank; ++d)
      dst[d] /= sum;
  }
  return result;
}

struct Error {
  double max_abs, mean_abs, rel_l2, cosine;
};

template<typename T>
Error Compare(const std::vector<T>& ref, const std::vector<float>& out) {
  double maximum = 0, sum = 0, diff2 = 0, dot = 0, nr = 0, no = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double a = ref[i], b = out[i];
    if (!std::isfinite(a) || !std::isfinite(b)) {
      std::fprintf(stderr, "non-finite MLA output at index %zu\n", i);
      std::exit(1);
    }
    const double diff = std::abs(a - b);
    maximum = std::max(maximum, diff);
    sum += diff;
    diff2 += diff * diff;
    dot += a * b;
    nr += a * a;
    no += b * b;
  }
  const double rel_l2 =
      nr > 0 ? std::sqrt(diff2 / nr) : (diff2 > 0 ? INFINITY : 0.0);
  return {maximum, sum / ref.size(), rel_l2,
          no > 0 && nr > 0 ? dot / std::sqrt(nr * no) : 0.0};
}

bool VerifyFusedRows(const float* q, const float* q_all, const float* cache,
                     unsigned ctx, unsigned rows, unsigned splits, float* ref,
                     float* out, float* scratch) {
  constexpr unsigned stride = kHeads * kKvRank;
  const unsigned pos = ctx - rows;
  for (unsigned r = 0; r < rows; ++r)
    LaunchLingMlaFusedSplitKv(q + r * stride, q_all + r * kHeads * kQk, cache,
                              pos + r, ref + r * stride, scratch, splits);
  Check(hipGetLastError(), "fused scalar replay");
  const auto bytes = rows * stride * sizeof(float);
  Check(hipMemset(out, 0xff, bytes), "poison fused rows");
  Check(
      hipMemset(scratch, 0xff, 514ULL * rows * kHeads * splits * sizeof(float)),
      "poison fused row partials");
  LaunchLingMlaFusedSplitKvRows(q, q_all, cache, pos, out, scratch, splits,
                                rows);
  Check(hipGetLastError(), "fused rows launch");
  std::vector<float> expected(rows * stride), actual(rows * stride);
  Check(hipMemcpy(expected.data(), ref, bytes, hipMemcpyDeviceToHost),
        "fused scalar copy");
  Check(hipMemcpy(actual.data(), out, bytes, hipMemcpyDeviceToHost),
        "fused rows copy");
  for (unsigned i = 0; i < actual.size(); ++i) {
    if (!std::isfinite(actual[i]) || std::bit_cast<unsigned>(actual[i]) !=
                                         std::bit_cast<unsigned>(expected[i])) {
      std::fprintf(stderr,
                   "FUSED rows mismatch ctx=%u rows=%u splits=%u row=%u "
                   "head=%u dim=%u scalar=%a batch=%a\n",
                   ctx, rows, splits, i / stride, i / kKvRank % kHeads,
                   i % kKvRank, expected[i], actual[i]);
      return false;
    }
  }
  return true;
}

template<typename Run>
double TimeUs(const Run& run, int reps) {
  run();
  Check(hipGetLastError(), "warm launch");
  Check(hipDeviceSynchronize(), "warm sync");
  if (reps == 0)  // Untimed verification fixture.
    return 0.0;
  const auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < reps; ++r)
    run();
  Check(hipDeviceSynchronize(), "timed sync");
  const auto elapsed = std::chrono::steady_clock::now() - t0;
  Check(hipGetLastError(), "timed launch");
  return std::chrono::duration<double, std::micro>(elapsed).count() / reps;
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::uint32_t> contexts = {128,  512,   1024,  2048, 4096,
                                         8192, 16384, 32768, 65536};
  std::vector<std::uint32_t> rows_list = {1, 2, 4, 5, 8, 16, 32, 64};
  std::vector<int> variants = {0, 1, 2, 3, 4};
  std::vector<std::uint32_t> split_counts;
  int reps = 3;
  bool verify = false, precision = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--contexts" && i + 1 < argc) {
      contexts = ParseList(argv[++i]);
    } else if (arg == "--rows" && i + 1 < argc) {
      rows_list = ParseList(argv[++i]);
    } else if (arg == "--variants" && i + 1 < argc) {
      variants.clear();
      for (auto v : ParseList(argv[++i]))
        variants.push_back(static_cast<int>(v));
    } else if (arg == "--reps" && i + 1 < argc) {
      reps = std::stoi(argv[++i]);
    } else if (arg == "--verify") {
      verify = true;
    } else if (arg == "--kv-precision") {
      precision = true;
    } else if (arg == "--split-kv" && i + 1 < argc) {
      split_counts = ParseList(argv[++i]);
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
      return 2;
    }
  }
  if (contexts.empty() || reps <= 0 ||
      std::any_of(contexts.begin(), contexts.end(),
                  [](auto c) { return c == 0; }) ||
      std::any_of(split_counts.begin(), split_counts.end(),
                  [](auto n) { return n == 0 || n > 65535; })) {
    std::fprintf(
        stderr,
        "require positive contexts/reps and split counts in [1,65535]\n");
    return 2;
  }
  if (precision) {
    rows_list.clear();
    if (split_counts.empty())
      split_counts.push_back(128);
  }
  std::uint32_t max_ctx = 0;
  for (auto c : contexts)
    max_ctx = std::max(max_ctx, c);
  std::uint32_t max_rows = 1;
  for (auto r : rows_list)
    max_rows = std::max(max_rows, r);
  const std::size_t cache_elems = static_cast<std::size_t>(max_ctx) * kKvDim;
  const std::size_t q_elems =
      static_cast<std::size_t>(max_rows) * kHeads * kKvRank;
  const std::size_t q_all_elems =
      static_cast<std::size_t>(max_rows) * kHeads * kQk;
  const std::size_t out_elems = q_elems;
  std::vector<float> host_cache(cache_elems);
  std::uint32_t rng = 12345;
  for (auto& v : host_cache)
    v = RandValue(rng);
  std::vector<float> host_q(q_elems), host_qall(q_all_elems);
  for (auto& v : host_q)
    v = RandValue(rng);
  for (auto& v : host_qall)
    v = RandValue(rng);
  float* cache = nullptr;
  float* q = nullptr;
  float* q_all = nullptr;
  float* out = nullptr;
  float* ref = nullptr;
  float* score_scratch = nullptr;
  float* inv_scratch = nullptr;
  // Rotate whole KV buffers beyond the 32 MiB MALL even for compressed rows.
  constexpr std::size_t kRing = 64ULL << 20;
  const auto capacity =
      std::max(cache_elems * sizeof(float), precision ? 2 * kRing : 0);
  Check(hipMalloc(&cache, capacity), "cache alloc");
  Check(hipMalloc(&q, q_elems * sizeof(float)), "q alloc");
  Check(hipMalloc(&q_all, q_all_elems * sizeof(float)), "q_all alloc");
  Check(hipMalloc(&out, out_elems * sizeof(float)), "out alloc");
  Check(hipMalloc(&ref, out_elems * sizeof(float)), "ref alloc");
  Check(hipMalloc(&score_scratch,
                  static_cast<std::size_t>(max_ctx) * kHeads * sizeof(float)),
        "score alloc");
  Check(hipMalloc(&inv_scratch, kHeads * sizeof(float)), "inv alloc");
  float* split_scratch = nullptr;
  std::size_t split_elems = 0;
  if (!split_counts.empty()) {
    std::uint32_t max_split = 1;
    for (auto s : split_counts)
      max_split = std::max(max_split, s);
    unsigned split_rows = 1;
    if (verify && !precision)
      for (auto rows : rows_list)
        if (rows <= 64 && rows <= max_ctx)
          split_rows = std::max(split_rows, rows);
    split_elems = std::size_t(split_rows) * kHeads * max_split * 514;
    Check(hipMalloc(&split_scratch, split_elems * sizeof(float)),
          "split alloc");
  }
  if (!precision)
    Check(hipMemcpy(cache, host_cache.data(), cache_elems * sizeof(float),
                    hipMemcpyHostToDevice),
          "cache upload");
  Check(hipMemcpy(q, host_q.data(), q_elems * sizeof(float),
                  hipMemcpyHostToDevice),
        "q upload");
  Check(hipMemcpy(q_all, host_qall.data(), q_all_elems * sizeof(float),
                  hipMemcpyHostToDevice),
        "qall upload");
  Check(hipDeviceSynchronize(), "sync");

  int failures = 0;
  if (verify && !precision) {
    unsigned fused_checks = 0;
    for (auto ctx : contexts) {
      for (auto rows : rows_list) {
        if (rows >= 1 && rows <= 64 && rows <= ctx) {
          // Include short prefixes and empty splits. End both the cache and
          // the batched partials at their allocation boundaries.
          const float* kv = cache + std::size_t(max_ctx - ctx) * kKvDim;
          for (auto splits : split_counts) {
            const auto elems = std::size_t(rows) * kHeads * splits * 514;
            failures +=
                !VerifyFusedRows(q, q_all, kv, ctx, rows, splits, ref, out,
                                 split_scratch + (split_elems - elems));
            ++fused_checks;
          }
        }
        if (rows > ctx || ctx - rows < 32)
          continue;
        const std::uint32_t pos = ctx - rows;
        const auto call = [&](int variant, float* dst) {
          if (variant >= 9 && rows == 1) {
            const std::uint32_t vh = variant == 10   ? 16
                                     : variant == 11 ? 8
                                     : variant == 12 ? 4
                                                     : 32;
            LaunchLingMlaTwoPhase(q, q_all, cache, pos, kHeads, dst,
                                  score_scratch, inv_scratch, max_ctx, vh);
          } else {
            LaunchLingMlaAttentionVariant(q, q_all, kQk, 128, kRope, cache, pos,
                                          kKvRank, kHeads, dst, rows, variant);
          }
        };
        call(0, ref);
        Check(hipDeviceSynchronize(), "ref sync");
        std::vector<float> host_ref(static_cast<std::size_t>(rows) * kHeads *
                                    kKvRank);
        Check(hipMemcpy(host_ref.data(), ref, host_ref.size() * sizeof(float),
                        hipMemcpyDeviceToHost),
              "ref copy");
        for (int variant : variants) {
          if (variant == 0)
            continue;
          call(variant, out);
          Check(hipDeviceSynchronize(), "variant sync");
          std::vector<float> host_out(host_ref.size());
          Check(hipMemcpy(host_out.data(), out, host_out.size() * sizeof(float),
                          hipMemcpyDeviceToHost),
                "variant copy");
          const bool exact = std::memcmp(host_out.data(), host_ref.data(),
                                         host_ref.size() * sizeof(float)) == 0;
          if (!exact) {
            ++failures;
            std::fprintf(stderr,
                         "MISMATCH ctx=%u rows=%u variant=%d (not bit-exact)\n",
                         ctx, rows, variant);
          }
        }
      }
    }
    if (fused_checks)
      std::printf("FP32 fused rows vs scalar replay: %u cases\n", fused_checks);
    std::printf("bit-exact check: %s (%d failures)\n",
                failures == 0 ? "PASS" : "FAIL", failures);
    if (failures != 0)
      return 1;
  }
  if (!precision)
    std::printf("context rows variant us ns_per_history_token minimal_GBps\n");
  for (auto ctx : contexts) {
    for (auto rows : rows_list) {
      if (rows > ctx || ctx - rows < 32)
        continue;
      const std::uint32_t pos = ctx - rows;
      for (int variant : variants) {
        const auto run = [&] {
          if (variant >= 9 && rows == 1) {
            const std::uint32_t vh = variant == 10   ? 16
                                     : variant == 11 ? 8
                                     : variant == 12 ? 4
                                                     : 32;
            LaunchLingMlaTwoPhase(q, q_all, cache, pos, kHeads, out,
                                  score_scratch, inv_scratch, max_ctx, vh);
          } else {
            LaunchLingMlaAttentionVariant(q, q_all, kQk, 128, kRope, cache, pos,
                                          kKvRank, kHeads, out, rows, variant);
          }
        };
        const double us = TimeUs(run, reps);
        // Necessary minimal latent KV bytes for this row set (each query row
        // reads its prefix; shared keys across rows are counted per row).
        double min_bytes = 0;
        for (std::uint32_t r = 0; r < rows; ++r)
          min_bytes +=
              static_cast<double>(pos + r + 1) * kKvDim * sizeof(float);
        const double ns_per_tok = rows == 1 ? us * 1000.0 / ctx : 0.0;
        const double gbps = min_bytes / (us * 1e-6) / 1e9;
        std::printf("%u %u %d %.2f %.2f %.2f\n", ctx, rows, variant, us,
                    ns_per_tok, gbps);
      }
    }
  }
  if (!split_counts.empty()) {
    if (precision) {
      std::printf(
          "# Drift vs %s on original KV; FP64 checks use stored KV. "
          "KV_GBps counts one cache read over fused+merge time.\n",
          verify ? "CPU FP64" : "fused FP32");
      std::printf(
          "storage fixture context split KV_bytes us KV_GBps "
          "fp32_speedup max_abs mean_abs rel_l2 cosine\n");
    } else
      std::printf(
          "method context split us max_abs mean_abs rel_l2 cosine exact_us "
          "speedup\n");
    const auto compare_splits = [&](std::uint32_t ctx, bool stress) {
      // Keep the ragged tail at the end of the allocation.
      const std::size_t offset =
          static_cast<std::size_t>(max_ctx - ctx) * kKvDim;
      const float* kv = cache + offset;
      const auto pos = ctx - 1;
      const auto run_exact = [&] {
        // Match the single-row dispatch in ling_gpu.cpp.
        if (ctx >= 64)
          LaunchLingMlaTwoPhase(q, q_all, kv, pos, kHeads, ref, score_scratch,
                                inv_scratch, max_ctx, 32);
        else
          LaunchLingMlaAttentionVariant(q, q_all, kQk, 128, kRope, kv, pos,
                                        kKvRank, kHeads, ref, 1, 0);
      };
      const auto download = [](const float* src) {
        std::vector<float> result(kHeads * kKvRank);
        Check(hipMemcpy(result.data(), src, result.size() * sizeof(float),
                        hipMemcpyDeviceToHost),
              "split copy");
        return result;
      };
      std::vector<double> oracle;
      if (verify)
        oracle = Reference(host_q.data(), host_qall.data(),
                           host_cache.data() + offset, ctx);
      const auto check_oracle = [&](const char* method, unsigned splits,
                                    const std::vector<float>& result,
                                    const std::vector<double>& expected) {
        const auto err = Compare(expected, result);
        const bool ok = err.max_abs <= 2e-6 && err.rel_l2 <= 5e-5;
        std::printf(
            "FP64%s %s %s ctx=%u splits=%u max_abs=%.6g rel_l2=%.6g %s\n",
            precision ? "(stored)" : "", stress ? "peaked" : "random", method,
            ctx, splits, err.max_abs, err.rel_l2, ok ? "PASS" : "FAIL");
        failures += !ok;
      };
      const auto replay = [&](const auto& run, unsigned splits,
                              const auto& result) {
        const auto bytes = result.size() * sizeof(float);
        Check(hipMemset(out, 0xff, bytes), "poison output");
        Check(hipMemset(split_scratch, 0xff,
                        kHeads * splits * 514ULL * sizeof(float)),
              "poison partials");
        run();
        Check(hipGetLastError(), "replay launch");
        return std::memcmp(result.data(), download(out).data(), bytes) == 0;
      };
      const int timed_reps = stress ? 0 : reps;
      if (precision) {
        const auto* src = host_cache.data() + offset;
        std::vector<double> baseline_us;
        std::vector<std::vector<float>> baseline;
        using F = LingMlaKvFormat;
        for (auto format : {F::Fp32, F::Fp16Latent, F::Fp16, F::Bf16}) {
          const bool fp32 = format == F::Fp32;
          const char* name = fp32                      ? "FP32"
                             : format == F::Fp16Latent ? "FP16+FP32"
                             : format == F::Fp16       ? "FP16"
                                                       : "BF16";
          const auto elements = std::size_t(ctx) * kKvDim;
          std::vector<float> rounded;
          std::vector<std::uint16_t> packed;
          std::vector<double> stored;
          if (!fp32) {
            if (verify)
              rounded.assign(src, src + elements);
            packed = PackKv(format, src, ctx, rounded);
            if (verify)
              stored = Reference(host_q.data(), host_qall.data(),
                                 rounded.data(), ctx);
          }
          const auto bytes = fp32 ? elements * sizeof(float)
                                  : packed.size() * sizeof(std::uint16_t);
          const auto copies = stress ? 1 : (kRing + bytes - 1) / bytes;
          auto* ring =
              reinterpret_cast<char*>(cache) + capacity - copies * bytes;
          const void* input =
              fp32 ? static_cast<const void*>(src) : packed.data();
          Check(hipMemcpy(ring, input, bytes, hipMemcpyHostToDevice),
                "KV upload");
          for (std::size_t n = 1; n < copies; n *= 2)
            Check(hipMemcpy(ring + n * bytes, ring,
                            std::min(n, copies - n) * bytes,
                            hipMemcpyDeviceToDevice),
                  "KV rotate");
          std::size_t slot = 0;
          for (std::size_t i = 0; i < split_counts.size(); ++i) {
            const auto splits = split_counts[i];
            const auto run = [&] {
              LaunchLingMlaFusedSplitKvBench(q, q_all, ring + slot * bytes,
                                             format, pos, out, split_scratch,
                                             splits);
              slot = (slot + 1) % copies;
            };
            const double us = TimeUs(run, timed_reps);
            const auto result = download(out);
            if (fp32) {
              baseline_us.push_back(us);
              if (!verify)
                baseline.push_back(result);
            }
            const auto err =
                verify ? Compare(oracle, result) : Compare(baseline[i], result);
            std::printf("%s %s %u %u %zu %.2f %.2f %.3f %.6g %.6g %.6g %.9f\n",
                        name, stress ? "peaked-untimed" : "random", ctx, splits,
                        bytes, us, stress ? 0 : bytes / (us * 1000),
                        stress ? 0 : baseline_us[i] / us, err.max_abs,
                        err.mean_abs, err.rel_l2, err.cosine);
            if (verify) {
              check_oracle(name, splits, result, fp32 ? oracle : stored);
              // End the ragged replay at the allocation boundary.
              slot = copies - 1;
              if (!replay(run, splits, result)) {
                std::fprintf(stderr, "%s replay mismatch ctx=%u splits=%u\n",
                             name, ctx, splits);
                ++failures;
              }
            }
          }
        }
        return;
      }
      const double exact_us = TimeUs(run_exact, timed_reps);
      const auto exact = download(ref);
      if (verify)
        check_oracle("EXACT", 1, exact, oracle);
      for (auto splits : split_counts) {
        for (bool fused : {false, true}) {
          if (!fused && splits == 1)
            continue;  // The staged launcher falls back to Exact here.
          const char* method = fused ? "FUSED" : "SPLIT";
          const auto run = [&] {
            if (fused)
              LaunchLingMlaFusedSplitKv(q, q_all, kv, pos, out, split_scratch,
                                        splits);
            else
              LaunchLingMlaTwoPhaseSplitKv(q, q_all, kv, pos, kHeads, out,
                                           score_scratch, inv_scratch, max_ctx,
                                           split_scratch, splits);
          };
          const double us = TimeUs(run, timed_reps);
          const auto result = download(out);
          const auto err = Compare(exact, result);
          if (!stress)
            std::printf("%s %u %u %.2f %.6g %.6g %.6g %.9f %.2f %.3f\n", method,
                        ctx, splits, us, err.max_abs, err.mean_abs, err.rel_l2,
                        err.cosine, exact_us, exact_us / us);
          if (verify) {
            check_oracle(method, splits, result, oracle);
            if (!replay(run, splits, result) ||
                (splits == 1 &&
                 std::memcmp(result.data(), exact.data(),
                             result.size() * sizeof(float)) != 0)) {
              std::fprintf(stderr,
                           "%s replay or unsplit mismatch ctx=%u splits=%u\n",
                           method, ctx, splits);
              ++failures;
            }
          }
        }
      }
    };
    for (auto ctx : contexts)
      compare_splits(ctx, false);
    if (verify) {
      // The timing inputs have nearly uniform probabilities. Exercise large
      // max corrections, tied scores (head 0) and RoPE alone (head 1) too.
      for (unsigned i = 0; i < kHeads * kKvRank; ++i)
        host_q[i] *= i < 2 * kKvRank ? 0.0F : 512.0F;
      for (unsigned i = 0; i < kHeads * kQk; ++i)
        host_qall[i] *= i < kQk ? 0.0F : 512.0F;
      Check(hipMemcpy(q, host_q.data(), kHeads * kKvRank * sizeof(float),
                      hipMemcpyHostToDevice),
            "stress q upload");
      Check(hipMemcpy(q_all, host_qall.data(), kHeads * kQk * sizeof(float),
                      hipMemcpyHostToDevice),
            "stress qall upload");
      compare_splits(std::min(max_ctx, 257U), true);
    }
  }
  return failures == 0 ? 0 : 1;
}
