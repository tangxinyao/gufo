// Per-layer kernel validation against the F32 CPU reference:
//   ling32_kernel_test GGUF
// Runs one KDA layer, one MLA layer, the dense FFN and two clamped MoE layers
// on a deterministic hidden vector through the HIP kernels and compares with
// LingKdaForward / LingMlaForward / LingFfnForward on the same weights/state.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/ling32_air/kernels/ling_kernels.hpp"
#include "src/models/ling32_air/ling_cpu.hpp"
#include "src/models/ling32_air/ling_gpu.hpp"
#include "src/models/ling32_air/ling_mtp_backend.hpp"
#include "src/models/ling32_air/ling_weights.hpp"

namespace {

using namespace gufo::models::ling32_air;

int g_failures = 0;

bool CheckRouting() {
  using gufo::models::ling32_air::hip::LaunchLingMoeRoute;
  const auto refused = [](unsigned experts, unsigned groups, unsigned keep,
                          unsigned top) {
    try {
      LaunchLingMoeRoute(nullptr, nullptr, experts, groups, keep, top, 1.0F,
                         nullptr, nullptr);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  if (!refused(1025, 1, 1, 8) || !refused(512, 0, 1, 8) ||
      !refused(512, 256, 1, 1) || !refused(511, 8, 4, 8) ||
      !refused(512, 8, 9, 8) || !refused(512, 8, 4, 0) ||
      !refused(512, 8, 4, 33) || !refused(32, 8, 1, 5)) {
    return false;
  }
  try {
    gufo::models::ling32_air::hip::LaunchLingExpertGemv(
        LingTensor{}, nullptr, nullptr, 1, true, nullptr);
    return false;
  } catch (const std::invalid_argument&) {
    // Dense storage must never be interpreted as packed expert rows.
  }
  struct Route {
    float logits[1024], bias[1024], weights[32];
    std::uint32_t indices[32];
  };
  Route* device = nullptr;
  if (hipMalloc(&device, sizeof(Route)) != hipSuccess) {
    return false;
  }
  const auto check = [&](unsigned n, unsigned top) {
    Route data{};
    // Equal logits: bias wins selection only. The last group wins, then
    // group zero breaks a tie. Exercise both ends of lane 31's bit mask.
    data.bias[n - 1] = data.bias[31] = 1.0F;
    data.bias[n - 2] = 2.0F;
    if (hipMemcpy(device, &data, sizeof(data), hipMemcpyHostToDevice) !=
        hipSuccess) {
      return false;
    }
    LaunchLingMoeRoute(device->logits, device->bias, n, 8, 2, top, 2.5F,
                       device->indices, device->weights);
    if (hipMemcpy(&data, device, sizeof(data), hipMemcpyDeviceToHost) !=
        hipSuccess) {
      return false;
    }
    for (unsigned i = 0; i < top; ++i) {
      const unsigned expected = i == 0   ? n - 2
                                : i == 1 ? 31
                                : i == 2 ? n - 1
                                         : i - 3;
      if (data.indices[i] != expected || data.weights[i] != 2.5F / top) {
        return false;
      }
    }
    return true;
  };
  const bool ok = check(512, 8) && check(1024, 32);
  return hipFree(device) == hipSuccess && ok;
}

bool CheckKvRows(LingGpuModel& gpu) {
  const auto row = gpu.KvRowBytes();
  const auto last = gpu.MaxContext() - 1;
  const auto slot = gpu.KvSlotCount() - 1;
  std::vector<std::byte> src(2 * row, std::byte{0x21});
  src[row] = std::byte{0x42};
  std::vector<std::byte> dst(src.size());
  gpu.CopyKvRowsIn(0, slot, last - 1, src);
  gpu.CopyKvRowsOut(0, slot, last, std::span(dst).subspan(row));
  gpu.CopyKvRowsOut(0, slot, last - 1, std::span(dst).first(row));
  if (dst != src) {
    return false;
  }
  const auto refused = [&](unsigned s, unsigned pos, std::size_t bytes) {
    try {
      gpu.CopyKvRowsIn(0, s, pos, std::span(src).first(bytes));
    } catch (const std::out_of_range&) {
      return true;
    }
    return false;
  };
  const bool ok = refused(slot, last, 2 * row) &&
                  refused(slot, last, row - 1) && refused(slot, last, 0) &&
                  refused(slot + 1, 0, row) && refused(slot, last + 1, row);
  gpu.Reset();
  return ok;
}

void RmsNormHost(std::span<const float> x, const LingTensor& weight, float eps,
                 std::vector<float>* out) {
  double sum = 0.0;
  for (float v : x) {
    sum += static_cast<double>(v) * v;
  }
  const float inv = static_cast<float>(
      1.0 / std::sqrt(sum / static_cast<double>(x.size()) + eps));
  out->resize(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    (*out)[i] = x[i] * inv * weight.Get(i);
  }
}

float Compare(const char* name, const std::vector<float>& cpu,
              const std::vector<float>& gpu) {
  if (cpu.size() != gpu.size()) {
    std::fprintf(stderr, "%s: size mismatch %zu vs %zu\n", name, cpu.size(),
                 gpu.size());
    ++g_failures;
    return 1.0F;
  }
  float max_abs = 0.0F;
  float max_ref = 0.0F;
  for (std::size_t i = 0; i < cpu.size(); ++i) {
    max_abs = std::max(max_abs, std::fabs(cpu[i] - gpu[i]));
    max_ref = std::max(max_ref, std::fabs(cpu[i]));
  }
  const float rel = max_abs / std::max(1.0F, max_ref);
  std::printf("  %-22s max|d| %.3e  max|cpu| %.3e  rel %.3e  %s\n", name,
              max_abs, max_ref, rel, rel <= 2.0e-3F ? "OK" : "FAIL");
  if (!(rel <= 2.0e-3F)) {
    ++g_failures;
  }
  return rel;
}

std::vector<float> InputVector(std::uint32_t n) {
  std::vector<float> x(n);
  for (std::uint32_t i = 0; i < n; ++i) {
    x[i] = 0.45F * std::sin(0.37F * static_cast<float>(i)) +
           0.25F * std::cos(0.11F * static_cast<float>(i));
  }
  return x;
}

}  // namespace

int main(int argc, char** argv) {
  if (!CheckRouting()) {
    std::fprintf(stderr, "grouped routing failed\n");
    return 1;
  }
  const char* path = argc > 1 ? argv[1] : std::getenv("GUFO_LING32_GGUF");
  if (path == nullptr || *path == '\0') {
    std::printf("ling32_kernel_test: no model path, skipped\n");
    return 77;
  }
  std::string error;
  const auto reader = gufo::core::GgufReader::OpenFile(path, &error);
  if (!reader) {
    std::fprintf(stderr, "open failed: %s\n", error.c_str());
    return 1;
  }
  const auto weights = LingWeights::Bind(*reader, &error);
  if (!weights.has_value()) {
    std::fprintf(stderr, "bind failed: %s\n", error.c_str());
    return 1;
  }
  const auto& c = weights->config;
  auto gpu = LingGpuModel::Load(*reader, *weights, 16, &error);
  if (!gpu) {
    std::fprintf(stderr, "gpu load failed: %s\n", error.c_str());
    return 1;
  }
  std::printf("GPU model uploaded %.2f GiB\n",
              static_cast<double>(gpu->UploadedBytes()) / (1ULL << 30));
  if (!CheckKvRows(*gpu)) {
    std::fprintf(stderr, "KV row transfer failed\n");
    return 1;
  }
  const auto x = InputVector(c.hidden_size);

  // KDA layer 3.
  {
    const std::uint32_t layer = 3;
    LingCpuState state(c, 4);
    std::vector<float> normed;
    RmsNormHost(x, weights->layers[layer].attn_norm, c.rms_eps, &normed);
    std::vector<float> cpu(c.hidden_size);
    LingKdaForward(c, weights->layers[layer].kda, state, layer, normed, cpu, 0);
    std::vector<float> gpu_out;
    gpu->DebugAttentionLayer(layer, x, &gpu_out);
    Compare("KDA layer 3", cpu, gpu_out);
  }
  // MLA layer 5.
  {
    const std::uint32_t layer = 5;
    LingCpuState state(c, 4);
    std::vector<float> normed;
    RmsNormHost(x, weights->layers[layer].attn_norm, c.rms_eps, &normed);
    std::vector<float> cpu(c.hidden_size);
    LingMlaForward(c, weights->layers[layer].mla, state, layer, normed, cpu, 0,
                   0, 0, 0);
    std::vector<float> gpu_out;
    gpu->DebugAttentionLayer(layer, x, &gpu_out);
    Compare("MLA layer 5", cpu, gpu_out);
  }
  // Dense FFN layer 0.
  {
    const std::uint32_t layer = 0;
    std::vector<float> normed;
    RmsNormHost(x, weights->layers[layer].ffn_norm, c.rms_eps, &normed);
    std::vector<float> cpu(c.hidden_size);
    LingFfnForward(c, weights->layers[layer], layer, normed, cpu);
    std::vector<float> gpu_out;
    gpu->DebugFfnLayer(layer, x, &gpu_out);
    Compare("dense FFN layer 0", cpu, gpu_out);
  }
  // MoE layers: unclamped layer 2 and clamped layer 41.
  for (const std::uint32_t layer : {2U, 41U}) {
    std::vector<float> normed;
    RmsNormHost(x, weights->layers[layer].ffn_norm, c.rms_eps, &normed);
    std::vector<float> cpu(c.hidden_size);
    LingFfnForward(c, weights->layers[layer], layer, normed, cpu);
    std::vector<float> gpu_out;
    gpu->DebugFfnLayer(layer, x, &gpu_out);
    char name[64];
    std::snprintf(name, sizeof(name), "MoE FFN layer %u", layer);
    Compare(name, cpu, gpu_out);
  }
  // MTP layer: CPU reference vs GPU kernels on the same token/hidden/pos.
  if (weights->mtp.has_value()) {
    gpu->ResetMtp();
    LingCpuState state(c, 4);
    std::vector<float> cpu_logits(c.vocab_size);
    std::vector<float> cpu_next(c.hidden_size);
    LingCpuMtpForward(*weights, state, 678, x, 0, cpu_logits, cpu_next);
    std::vector<float> gpu_logits;
    std::vector<float> gpu_next;
    gpu->MtpForward(678, x, 0, &gpu_logits, &gpu_next);
    Compare("MTP hidden", cpu_next, gpu_next);
    Compare("MTP logits", cpu_logits, gpu_logits);
  }
  // MTP kv-only path matches the full layer's written KV row, and batched
  // MTP row catch-up matches scalar row-by-row MTP KV writes.
  if (weights->mtp.has_value()) {
    const auto hidden = c.hidden_size;
    const std::vector<std::uint32_t> tokens = {678, 7706, 300, 11406, 341};
    std::vector<float> hidden_rows(tokens.size() * hidden);
    for (std::size_t i = 0; i < hidden_rows.size(); ++i) {
      hidden_rows[i] = x[i % hidden] * 0.5F;
    }
    const auto slot =
        static_cast<std::uint32_t>(gpu->KvSlotForLayer(c.n_layer));
    const auto row_bytes = gpu->KvRowBytes();
    const auto read_rows = [&](std::uint32_t rows) {
      std::vector<std::byte> bytes(row_bytes * rows);
      gpu->CopyKvRowsOut(0, slot, 0, bytes);
      return bytes;
    };
    gpu->ResetMtp();
    for (std::size_t p = 0; p < tokens.size(); ++p) {
      std::vector<float> prev(hidden, 0.0F);
      if (p != 0) {
        std::memcpy(prev.data(), hidden_rows.data() + (p - 1) * hidden,
                    hidden * sizeof(float));
      }
      const auto axis = static_cast<std::uint32_t>(p);
      gpu->RestoreDraftAxis(0, {axis, axis, axis});
      gpu->MtpForward(tokens[p], prev, axis, nullptr, nullptr);
    }
    const auto scalar_kv = read_rows(static_cast<std::uint32_t>(tokens.size()));

    std::vector<float> batch_hidden(tokens.size() * hidden, 0.0F);
    for (std::size_t p = 1; p < tokens.size(); ++p) {
      std::memcpy(batch_hidden.data() + p * hidden,
                  hidden_rows.data() + (p - 1) * hidden,
                  hidden * sizeof(float));
    }
    gpu->ResetMtp();
    gpu->MtpForwardRowsKv(tokens, batch_hidden, 0);
    const auto batch_kv = read_rows(static_cast<std::uint32_t>(tokens.size()));
    if (scalar_kv != batch_kv) {
      std::fprintf(stderr, "MTP batched KV catch-up is not bit-exact\n");
      ++g_failures;
    }

    gpu->ResetMtp();
    std::vector<float> h0(hidden, 0.0F);
    std::vector<float> logits, next_hidden;
    gpu->MtpForward(tokens[0], h0, 0, &logits, &next_hidden);
    const auto full_kv = read_rows(1);
    std::vector<std::uint32_t> expected;
    for (unsigned i = 0; i < 3; ++i) {
      if (i != 0) {
        auto previous = next_hidden;
        gpu->MtpForward(expected.back(), previous, i, &logits, &next_hidden);
      }
      expected.push_back(static_cast<std::uint32_t>(
          std::max_element(logits.begin(), logits.end()) - logits.begin()));
    }
    const auto chain_kv = read_rows(3);
    gpu->ResetMtp();
    std::vector<std::uint32_t> drafts(expected.size());
    gpu->MtpGreedy(tokens[0], h0, 0, drafts);
    if (drafts != expected || read_rows(3) != chain_kv) {
      std::fprintf(stderr, "MTP device chain differs from full logits/KV\n");
      ++g_failures;
    }
    gpu->ResetMtp();
    gpu->MtpForward(tokens[0], h0, 0, nullptr, nullptr);
    const auto kv_only = read_rows(1);
    if (full_kv != kv_only) {
      std::fprintf(stderr, "MTP kv-only path differs from full layer KV\n");
      ++g_failures;
    }
  }
  // MTP draft backend on IDraftBackend: prime, propose, feedback, next round.
  if (weights->mtp.has_value()) {
    using gufo::speculative::DraftTargetContext;
    const std::vector<std::uint32_t> prompt = {678, 7706, 300, 11406, 341};
    gpu->Reset();
    std::vector<float> logits;
    std::vector<std::vector<float>> prompt_h(prompt.size());
    for (std::size_t i = 0; i < prompt.size(); ++i) {
      gpu->ForwardTokenWithHidden(prompt[i], static_cast<std::uint32_t>(i),
                                  &logits, &prompt_h[i]);
    }
    std::vector<float> all_h(prompt.size() * c.hidden_size);
    for (std::size_t i = 0; i < prompt.size(); ++i) {
      std::copy(prompt_h[i].begin(), prompt_h[i].end(),
                all_h.begin() + i * c.hidden_size);
    }
    std::uint32_t first = 0;
    for (std::uint32_t v = 1; v < logits.size(); ++v) {
      if (logits[v] > logits[first])
        first = v;
    }
    LingMtpDraftBackend backend(gpu.get(), 2);
    const DraftTargetContext ctx{.prompt_tokens = prompt,
                                 .prompt_hidden_states = all_h,
                                 .hidden_size = c.hidden_size,
                                 .first_token = first};
    if (!backend.PrimeTargetContext(ctx)) {
      std::fprintf(stderr, "MTP backend prime failed: %s\n",
                   backend.LastError().c_str());
      ++g_failures;
    } else {
      std::vector<std::uint32_t> seq = prompt;
      seq.push_back(first);
      const auto p1 = backend.Propose(seq, 5, 2);
      std::printf("  MTP backend propose: %zu drafts, first %u\n",
                  p1.tokens.size(), p1.tokens.empty() ? 0U : p1.tokens.front());
      // The adaptive controller starts with a single cautious draft and grows
      // only after sustained high acceptance windows.
      if (p1.tokens.size() != 1)
        ++g_failures;
      std::vector<float> h5;
      gpu->ForwardTokenWithHidden(first, 5, &logits, &h5);
      backend.UpdateTargetHidden(h5);
      backend.AcceptFeedback({}, first);
      seq.push_back(first);
      const auto p2 = backend.Propose(seq, 6, 1);
      if (p2.tokens.size() != 1) {
        std::fprintf(stderr, "MTP backend second propose failed\n");
        ++g_failures;
      }
    }
  }
  if (g_failures != 0) {
    std::fprintf(stderr, "%d kernel comparison(s) failed\n", g_failures);
    return 1;
  }
  std::printf("Ling kernel checks passed.\n");
  return 0;
}
