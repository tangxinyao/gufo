// P2 MLA prefill experiment. From post-RoPE Q and the compact FP32 cache
// through the per-head V output (before the common gate/output projection).
// Absorbed timings include both production head projections; non-absorbed
// includes re-expanding the entire visible history on EVERY invocation.
// ling32_mla_wmma_bench --depths 8192,16384,32768 --rows 8,33,128,512 --reps 5
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

#include "src/models/ling32_air/kernels/ling_batch.hpp"
#include "src/models/ling32_air/kernels/ling_kernels.hpp"
#include "src/models/ling32_air/tests/ling_mla_absorbed.hpp"
#include "src/models/ling32_air/tests/ling_mla_expanded.hpp"

namespace {

using namespace gufo::models::ling32_air::test;

void Check(hipError_t status) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(status));
    std::exit(1);
  }
}

template<class T = float>
struct Buffer {
  T* data;
  explicit Buffer(size_t count) { Check(hipMalloc(&data, count * sizeof(T))); }
  explicit Buffer(const std::vector<T>& x) : Buffer(x.size()) {
    Check(
        hipMemcpy(data, x.data(), x.size() * sizeof(T), hipMemcpyHostToDevice));
  }
  std::vector<T> Read(size_t count) const {
    std::vector<T> x(count);
    Check(hipMemcpy(x.data(), data, count * sizeof(T), hipMemcpyDeviceToHost));
    return x;
  }
  ~Buffer() { Check(hipFree(data)); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

template<class Launch>
double MedianUs(Launch launch, int reps) {
  hipEvent_t start, stop;
  Check(hipEventCreate(&start));
  Check(hipEventCreate(&stop));
  launch();
  Check(hipDeviceSynchronize());
  std::vector<float> times(reps);
  for (float& ms : times) {
    Check(hipEventRecord(start));
    launch();
    Check(hipEventRecord(stop));
    Check(hipEventSynchronize(stop));
    Check(hipEventElapsedTime(&ms, start, stop));
  }
  Check(hipEventDestroy(stop));
  Check(hipEventDestroy(start));
  std::sort(times.begin(), times.end());
  return 500.0 * (times[(reps - 1) / 2] + times[reps / 2]);
}

// Dense, distinct synthetic heads with variance ~1/rank. Both layouts use
// identical FP16-representable coefficients. Only static weight packing is
// outside the timer, never any work on the cache or on the queries.
std::vector<float> Matrix(unsigned seed) {
  std::vector<float> w(kHeads * kNope * kRank);
  for (float& v : w) {
    seed = seed * 1664525u + 1013904223u;
    v = float(_Float16((float(seed >> 8) / 16777216.f - .5f) * .153f));
  }
  return w;
}

struct Heads {
  std::vector<float> k = Matrix(8317), v = Matrix(4297);
  Buffer<float> kb{k}, vb{v};
  Buffer<ExpandedMlaScratch> scratch{1};
  Heads() { Check(PackExpandedMla(kb.data, vb.data, scratch.data)); }
};

struct Expected {
  std::array<double, kRank> latent{};
  std::array<double, kNope> value{};
};

// Two-pass FP64 reference, including both projections. Use original weights
// and Q, not packed weights, GPU-projected queries or rounded expanded KV.
Expected Oracle(const Heads& heads, int head, const float* q_all,
                const float* cache, int length) {
  std::array<double, kRank> q{};
  for (int d = 0; d < kRank; ++d)
    for (int c = 0; c < kNope; ++c)
      q[d] += double(heads.k[(head * kRank + d) * kNope + c]) * q_all[c];
  std::vector<double> scores(length);
  for (int i = 0; i < length; ++i) {
    const float* k = cache + i * kKv;
    double dot = 0;
    for (int d = 0; d < kRank; ++d)
      dot += double(q[d]) * k[d];
    for (int d = 0; d < kRope; ++d)
      dot += double(q_all[kNope + d]) * k[kRank + d];
    scores[i] = dot / std::sqrt(double(kQk));
  }
  const double maximum = *std::max_element(scores.begin(), scores.end());
  double sum = 0;
  Expected out;
  for (int i = 0; i < length; ++i) {
    const double w = std::exp(scores[i] - maximum);
    sum += w;
    for (int d = 0; d < kRank; ++d)
      out.latent[d] += w * cache[i * kKv + d];
  }
  for (double& v : out.latent)
    v /= sum;
  for (int c = 0; c < kNope; ++c)
    for (int d = 0; d < kRank; ++d)
      out.value[c] += out.latent[d] * heads.v[(head * kNope + c) * kRank + d];
  return out;
}

struct Error {
  double max_abs = 0, diff2 = 0, ref2 = 0, got2 = 0, dot = 0;
  void Add(double ref, double got) {
    max_abs = std::max(max_abs, std::abs(ref - got));
    diff2 += (ref - got) * (ref - got);
    ref2 += ref * ref;
    got2 += got * got;
    dot += ref * got;
  }
  double Relative() const { return std::sqrt(diff2 / ref2); }
  double Cosine() const { return dot / std::sqrt(ref2 * got2); }
  bool Pass() const {
    return Relative() < 0.003 && Cosine() >= 0.999 && std::isfinite(max_abs);
  }
};

Error Compare(const std::vector<float>& ref, const std::vector<float>& got) {
  Error e;
  for (size_t i = 0; i < got.size(); ++i)
    e.Add(ref[i], got[i]);
  return e;
}

// Shift query grouping and shorten the first call's visible history. Poison
// the destination so that skipped writes cannot masquerade as an exact split.
template<class Launch>
bool SplitExact(int rows, Launch launch, float* out,
                const std::vector<float>& got) {
  if (rows == 1)
    return true;
  const size_t bytes = got.size() * sizeof(float);
  const int cut = std::min(3, rows - 1);
  Check(hipMemset(out, 0xff, bytes));
  launch(0, cut);
  launch(cut, rows - cut);
  std::vector<float> split(got.size());
  Check(hipMemcpy(split.data(), out, bytes, hipMemcpyDeviceToHost));
  return std::memcmp(split.data(), got.data(), bytes) == 0;
}

bool Run(const Heads& heads, int depth, int rows, int reps) {
  namespace ling = gufo::models::ling32_air::hip;
  const int length = depth + rows, queries = rows * kHeads;
  std::vector<float> cache(length * kKv), q_all(queries * kQk);
  // Unit-scale inputs exercise nonuniform softmax and rising tile maxima.
  unsigned seed = 12345;
  for (auto* a : {&cache, &q_all}) {
    for (float& v : *a) {
      seed = seed * 1664525u + 1013904223u;
      v = (float(seed >> 8) / 16777216.f - 0.5f) * 3.f;
    }
  }
  const size_t latent_count = queries * kRank, value_count = queries * kNope;
  Buffer<float> kv(cache), full(q_all), latent(latent_count), out(latent_count),
      value(value_count);
  const bool decode = rows == 1 && length >= 64;
  Buffer<float> scratch(decode ? (length + 1) * kHeads : 1);
  auto project_q = [&] {
    ling::LaunchLingHeads({heads.kb.data}, full.data, latent.data, rows, kHeads,
                          kNope, kRank, kQk);
    Check(hipGetLastError());
  };
  auto project_v = [&] {
    ling::LaunchLingHeads({heads.vb.data}, out.data, value.data, rows, kHeads,
                          kRank, kNope, kRank);
    Check(hipGetLastError());
  };
  auto baseline = [&] {
    project_q();
    if (decode) {
      ling::LaunchLingMlaTwoPhase(latent.data, full.data, kv.data, depth,
                                  kHeads, out.data, scratch.data,
                                  scratch.data + length * kHeads, length);
    } else {
      ling::LaunchLingMlaAttention(latent.data, full.data, kQk, kNope, kRope,
                                   kv.data, depth, kRank, kHeads, out.data,
                                   rows);
    }
    Check(hipGetLastError());
    project_v();
  };
  auto absorbed = [&](int first, int count) {
    const int start = first * kHeads;
    LaunchAbsorbedMlaWmma(latent.data + start * kRank, full.data + start * kQk,
                          kv.data, depth + first, count,
                          out.data + start * kRank);
    Check(hipGetLastError());
  };
  Buffer<float2> stats(queries);
  auto expanded = [&](int first, int count) {
    const int start = first * kHeads;
    Check(LaunchExpandedMlaWmma(full.data + start * kQk, kv.data, depth + first,
                                count, heads.scratch.data, stats.data + start,
                                value.data + start * kNope));
  };

  const double fp32 = MedianUs(baseline, reps);
  const auto ref = value.Read(value_count), ref_latent = out.Read(latent_count);
  Check(hipMemset(out.data, 0xff, latent_count * sizeof(float)));
  Check(hipMemset(value.data, 0xff, value_count * sizeof(float)));
  const double abs_us = MedianUs(
      [&] {
        project_q();
        absorbed(0, rows);
        project_v();
      },
      reps);
  const auto abs_v = value.Read(value_count),
             abs_latent = out.Read(latent_count);
  Check(hipMemset(value.data, 0xff, value_count * sizeof(float)));
  const double exp_us = MedianUs([&] { expanded(0, rows); }, reps);
  const auto exp_v = value.Read(value_count);
  const bool abs_split = SplitExact(rows, absorbed, out.data, abs_latent);
  const bool exp_split = SplitExact(rows, expanded, value.data, exp_v);

  Error cpu_fp32, cpu_abs, cpu_exp, cpu_latent;
  for (int h : {0, queries - 1}) {
    const auto expected = Oracle(heads, h % kHeads, q_all.data() + h * kQk,
                                 cache.data(), depth + h / kHeads + 1);
    for (int d = 0; d < kRank; ++d)
      cpu_latent.Add(expected.latent[d], abs_latent[h * kRank + d]);
    for (int c = 0; c < kNope; ++c) {
      const int i = h * kNope + c;
      cpu_fp32.Add(expected.value[c], ref[i]);
      cpu_abs.Add(expected.value[c], abs_v[i]);
      cpu_exp.Add(expected.value[c], exp_v[i]);
    }
  }
  // Prototype screening limits for these synthetic data, not an Exact gate.
  const Error latent_err = Compare(ref_latent, abs_latent);
  const Error a = Compare(ref, abs_v), e = Compare(ref, exp_v);
  const bool ok = abs_split && exp_split && latent_err.Pass() &&
                  cpu_latent.Pass() && cpu_fp32.Pass() && a.Pass() &&
                  cpu_abs.Pass() && e.Pass() && cpu_exp.Pass();
  auto split = [rows](bool pass) {
    return rows == 1 ? "n/a" : pass ? "yes" : "no";
  };
  std::printf(
      "%d %d %.2f %.2f %.2f %.3f %.3f %.3f %.6g %.6g %.6g "
      "%.6g %.6g %.9f %.6g %s %.6g %.6g %.9f %.6g %s %s\n",
      depth, rows, fp32, abs_us, exp_us, fp32 / abs_us, fp32 / exp_us,
      abs_us / exp_us, cpu_fp32.Relative(), latent_err.Relative(),
      cpu_latent.Relative(), a.max_abs, a.Relative(), a.Cosine(),
      cpu_abs.Relative(), split(abs_split), e.max_abs, e.Relative(), e.Cosine(),
      cpu_exp.Relative(), split(exp_split), ok ? "PASS" : "FAIL");
  std::fflush(stdout);
  return ok;
}

[[noreturn]] void Usage() {
  std::fprintf(stderr,
               "usage: ling32_mla_wmma_bench [--depths N,...] [--rows N,...] "
               "[--reps N]\n");
  std::exit(2);
}

int Number(std::string_view s, int lo, int hi) {
  int n;
  const auto result = std::from_chars(s.data(), s.data() + s.size(), n);
  if (result.ec != std::errc{} || result.ptr != s.data() + s.size() || n < lo ||
      n > hi)
    Usage();
  return n;
}

std::vector<int> List(std::string_view s, int lo, int hi) {
  std::vector<int> result;
  for (;;) {
    const size_t comma = s.find(',');
    result.push_back(Number(s.substr(0, comma), lo, hi));
    if (comma == s.npos)
      return result;
    s.remove_prefix(comma + 1);
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<int> depths{0, 127, kChunk - 1}, rows{1, 3, 4, 8, 9, 32, 33};
  int reps = 3;
  for (int i = 1; i < argc; i += 2) {
    if (i + 1 == argc)
      Usage();
    const std::string_view arg = argv[i];
    if (arg == "--depths")
      depths = List(argv[i + 1], 0, 1048576);
    else if (arg == "--rows")
      rows = List(argv[i + 1], 1, 2048);
    else if (arg == "--reps")
      reps = Number(argv[i + 1], 1, 1000);
    else
      Usage();
  }
  const Heads heads;
  std::puts(
      "# synthetic post-RoPE Q + compact FP32 KV -> per-head V; median us\n"
      "# fp32/abs: FP32/WMMA attention + FP32 head projections; exp: WMMA "
      "incl. KV expansion (1024 keys/chunk, 16 MiB)\n"
      "# cpu: sampled FP64; other errors vs FP32; latent: absorbed WMMA "
      "before V projection; split: byte-exact across query partitions\n"
      "depth rows fp32_us abs_us exp_us fp32/abs fp32/exp abs/exp "
      "fp32_cpu_rel_l2 latent_rel_l2 latent_cpu_rel_l2 "
      "abs_max_abs abs_rel_l2 abs_cosine abs_cpu_rel_l2 latent_split_exact "
      "exp_max_abs exp_rel_l2 exp_cosine exp_cpu_rel_l2 exp_split_exact "
      "result");
  bool ok = true;
  for (int d : depths)
    for (int n : rows)
      ok &= Run(heads, d, n, reps);
  return ok ? 0 : 1;
}
