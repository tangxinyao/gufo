// Mode D (phase-specific precision) consistency test:
//   - prompt prefill is Q8_1 + INT8 WMMA for batches and the matching Q8_1
//     scalar kernel for width-1 tails, so splitting a prompt at any width is
//     bit-exact;
//   - committed decode and speculative verification stay exact FP32, so
//     verification rows match scalar ForwardToken bit for bit;
//   - committed KDA/MLA state and host cache restore reproduce the frontier.
//
// Usage: ling32_phase_test --model GGUF

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/ling32_air/ling_continuation_adapter.hpp"
#include "src/models/ling32_air/ling_gpu.hpp"
#include "src/models/ling32_air/ling_weights.hpp"

namespace {

using namespace gufo::models::ling32_air;

int g_failures = 0;

bool Exact(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         (a.empty() ||
          std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

std::uint32_t HostArgmax(std::span<const float> v) {
  std::uint32_t best = 0;
  for (std::uint32_t i = 1; i < v.size(); ++i)
    if (v[i] > v[best])
      best = i;
  return best;
}

// Copy the KDA and MLA KV state for a prefix into host byte vectors.
struct HostState {
  std::vector<std::uint8_t> kda;
  std::vector<std::vector<std::byte>> kv;
};

HostState CaptureState(LingGpuModel& gpu, std::uint32_t rows) {
  HostState s;
  s.kda.resize(gpu.KdaStateBytes());
  gpu.CopyKdaStateOut(0, s.kda.data());
  const auto& cfg = gpu.config();
  s.kv.resize(cfg.n_layer);
  const std::size_t row_bytes = gpu.KvRowBytes();
  for (std::uint32_t il = 0; il < cfg.n_layer; ++il) {
    const auto slot = gpu.KvSlotForLayer(il);
    if (slot < 0)
      continue;
    auto& kv = s.kv[il];
    kv.resize(row_bytes * rows);
    gpu.CopyKvRowsOut(0, slot, 0, kv);
  }
  return s;
}

void RestoreState(LingGpuModel& gpu, const HostState& s) {
  gpu.CopyKdaStateIn(0, s.kda.data());
  const auto& cfg = gpu.config();
  for (std::uint32_t il = 0; il < cfg.n_layer; ++il) {
    const auto slot = gpu.KvSlotForLayer(il);
    if (slot < 0)
      continue;
    gpu.CopyKvRowsIn(0, slot, 0, s.kv[il]);
  }
}

namespace cache = gufo::cache;

struct CacheIO final : cache::MutationGuard, cache::Stream {
  void BeforeOverwrite(cache::ComponentId, cache::Rows, cache::Rows) override {}
  void BeforeRelease(cache::ComponentId, cache::Rows,
                     cache::Rows) noexcept override {}
  cache::TransferResult Synchronize() noexcept override {
    return cache::TransferResult::kSucceeded;
  }
};

// Reuse the whole-state oracle above. Only the cache's staging piece, not
// another full recurrent-state buffer, is needed to exercise arbitrary slices.
void TestCachePieces(LingGpuModel& gpu, const HostState& saved,
                     const std::vector<std::uint32_t>& seq,
                     const std::vector<float>& frontier,
                     const std::vector<float>& hidden,
                     const std::vector<float>& next_logits) {
  const auto require = [](bool ok) {
    if (!ok)
      throw std::runtime_error("Ling cache piece check failed");
  };
  const auto wait = [&](cache::Completion done) {
    require(done.Wait() == cache::TransferResult::kSucceeded);
  };
  CacheIO io;
  const auto& cfg = gpu.config();
  const bool mtp = gpu.KvSlotForLayer(cfg.n_layer) >= 0;
  LingContinuationAdapter adapter(&gpu, gpu.MaxContext(), {1}, mtp,
                                  /*persistent_identity=*/true);
  require(adapter.GetCapabilities().persistent_encoding);
  LingContinuationAdapter local(&gpu, gpu.MaxContext(), {2}, mtp);
  require(!local.GetCapabilities().persistent_encoding);
  auto slot = adapter.CreateSlot(io);
  auto& session = adapter.GetSession(*slot);
  gpu.Reset();
  RestoreState(gpu, saved);
  session.SetEvaluatedState(seq, frontier);
  const auto last = std::span(hidden).last(cfg.hidden_size);
  if (mtp) {
    std::vector<float> shifted(hidden.size());
    std::copy(hidden.begin(), hidden.end() - cfg.hidden_size,
              shifted.begin() + cfg.hidden_size);
    gpu.MtpForwardRowsKv(seq, shifted, 0);
    session.SetDraftHidden(last);
  }
  const auto axis = gpu.DraftAxis(0);
  const auto positions = adapter.Positions(*slot);
  const auto components = adapter.Components();
  std::vector<std::vector<std::byte>> buffers(components.size());
  const auto kda = std::as_bytes(std::span(saved.kda));
  constexpr std::size_t piece = 1U << 20;
  std::vector<std::byte> scratch(piece);
  // The first private components must partition the whole-state oracle.
  // Bound the contiguous backing run without adding any page charges.
  const auto page = adapter.BackingPlan(2ULL << 30).at(0).block_bytes;
  const auto pages = [page](std::size_t n) { return (n + page - 1) / page; };
  std::vector<std::span<const std::byte>> shards(components.size());
  auto remaining = kda;
  std::size_t shard_pages = 0;
  cache::ComponentId recurrent{};
  for (const auto& d : components) {
    auto& data = buffers[d.id.value - 1];
    if (cache::HasRows(d.kind)) {
      data.resize(seq.size() * d.row_bytes);
      wait(adapter.CopyRowsOut(*slot, d.id, 0, seq.size(), data, io));
    } else if (!remaining.empty()) {
      require(d.state_bytes && d.state_bytes <= remaining.size() &&
              d.state_bytes <= (8U << 20));
      const auto shard = remaining.first(d.state_bytes);
      shards[d.id.value - 1] = shard;
      remaining = remaining.subspan(shard.size());
      shard_pages += pages(shard.size());
      if (!recurrent.value) {
        recurrent = d.id;
        // A valid whole-image offset can still cross this component's end.
        try {
          wait(adapter.CapturePrivatePiece(*slot, d.id, shard.size() - 1,
                                           std::span(scratch).first(2), io));
          require(false);
        } catch (const std::invalid_argument&) {
        }
      }
      for (std::size_t at = 0; at < shard.size(); at += piece) {
        auto dst = std::span(scratch).first(std::min(piece, shard.size() - at));
        wait(adapter.CapturePrivatePiece(*slot, d.id, at, dst, io));
        require(std::ranges::equal(dst, shard.subspan(at, dst.size())));
      }
    } else {
      data.resize(d.state_bytes);
      auto dst = std::span(data);
      for (const auto at : {0U, 3U, 19U}) {
        const auto end = at == 0 ? 3 : at == 3 ? 19 : data.size();
        wait(adapter.CapturePrivatePiece(*slot, d.id, at,
                                         dst.subspan(at, end - at), io));
      }
    }
  }
  require(recurrent.value != 0 && remaining.empty() &&
          shard_pages == pages(kda.size()));
  adapter.BeginRestore(*slot, positions);
  try {
    wait(
        adapter.LoadPrivatePiece(*slot, recurrent, SIZE_MAX, kda.first(1), io));
    require(false);
  } catch (const std::invalid_argument&) {
  }
  try {
    wait(adapter.LoadPrivatePiece(*slot, recurrent, 0, kda.first(1), io));
    require(false);
  } catch (const std::logic_error&) {
  }
  require(!slot->IsValid() && !adapter.Validate(*slot, positions));
  for (const bool gap : {true, false}) {
    require(adapter.Invalidate(*slot));
    adapter.BeginRestore(*slot, positions);
    for (const auto& d : components) {
      const auto data = std::span(buffers[d.id.value - 1]);
      if (cache::HasRows(d.kind)) {
        wait(adapter.CopyRowsIn(*slot, d.id, 1, seq.size(),
                                data.subspan(d.row_bytes), io));
        wait(
            adapter.CopyRowsIn(*slot, d.id, 0, 1, data.first(d.row_bytes), io));
      } else if (const auto shard = shards[d.id.value - 1]; !shard.empty()) {
        // Reverse order, unaligned, including a piece spanning conv and SSM.
        for (std::size_t end = shard.size(); end;) {
          const auto n = std::min(piece - 1, end);
          end -= n;
          // Same byte total, but duplicate a byte and miss the first one.
          const auto at = gap && d.id == recurrent && !end ? 1 : end;
          wait(adapter.LoadPrivatePiece(*slot, d.id, at, shard.subspan(at, n),
                                        io));
        }
      } else {
        wait(adapter.LoadPrivatePiece(*slot, d.id, 13, data.subspan(13), io));
        wait(adapter.LoadPrivatePiece(*slot, d.id, 0, data.first(13), io));
      }
    }
    require(adapter.Validate(*slot, positions) == !gap);
    if (gap)
      require(!slot->IsValid() && !adapter.Validate(*slot, positions));
  }
  require(slot->IsValid() && session.Tokens() == seq &&
          Exact(session.Logits(), frontier));
  if (mtp) {
    const auto restored = gpu.DraftAxis(0);
    session.SetDraftFlushHook([] {
      throw std::runtime_error("flushed stale live draft after restore");
    });
    session.FlushDraft();
    require(std::ranges::equal(last, session.DraftHidden()) &&
            axis.temporal == restored.temporal &&
            axis.height == restored.height && axis.width == restored.width);
  }
  std::string error;
  require(session.Evaluate(HostArgmax(frontier), &error) &&
          Exact(session.Logits(), next_logits));
  std::printf("phase bounded cache restore + failure latch: PASS\n");
}

void TestPromptSplit(LingGpuModel& gpu, const std::vector<std::uint32_t>& seq) {
  const std::uint32_t pos = 0;
  gpu.Reset();
  std::vector<float> whole_logits, whole_hidden;
  gpu.ForwardRows(seq, pos, &whole_logits, &whole_hidden, true, 0, false,
                  nullptr, LingForwardPhase::kPrefill);
  // Capture whole-prefill KDA/KV for comparison.
  const HostState whole =
      CaptureState(gpu, static_cast<std::uint32_t>(seq.size()));

  const std::uint32_t widths[] = {1, 7, 1, 5, 13, 5};
  gpu.Reset();
  std::vector<float> split_logits, split_hidden;
  std::uint32_t offset = 0;
  for (const auto w : widths) {
    if (offset + w > seq.size())
      break;
    std::vector<float> chunk_logits, chunk_hidden;
    gpu.ForwardRows(std::span<const std::uint32_t>(seq).subspan(offset, w),
                    pos + offset, &chunk_logits, &chunk_hidden, true, 0, false,
                    nullptr, LingForwardPhase::kPrefill);
    split_logits.insert(split_logits.end(), chunk_logits.begin(),
                        chunk_logits.end());
    split_hidden.insert(split_hidden.end(), chunk_hidden.begin(),
                        chunk_hidden.end());
    offset += w;
  }
  bool ok = offset == seq.size() && Exact(whole_logits, split_logits) &&
            Exact(whole_hidden, split_hidden);
  if (ok) {
    const HostState split =
        CaptureState(gpu, static_cast<std::uint32_t>(seq.size()));
    ok = whole.kda == split.kda && whole.kv.size() == split.kv.size();
    for (std::size_t i = 0; ok && i < whole.kv.size(); ++i)
      ok = whole.kv[i] == split.kv[i];
  }
  if (!ok) {
    std::fprintf(stderr, "phase prompt split widths: FAIL\n");
    ++g_failures;
  } else {
    std::printf("phase prompt split widths (WMMA + scalar tails): PASS\n");
  }
}

void TestDecodeVerify(LingGpuModel& gpu,
                      const std::vector<std::uint32_t>& seq) {
  const std::uint32_t pos = static_cast<std::uint32_t>(seq.size());
  gpu.Reset();
  std::vector<float> frontier, hidden;
  gpu.ForwardRows(seq, 0, &frontier, &hidden, false, 0, false, nullptr,
                  LingForwardPhase::kPrefill);
  gpu.SaveState(pos, 0);
  const auto tok1 = HostArgmax(frontier);
  const std::uint32_t tok2 = 198;
  const std::uint32_t tok3 = 33;
  // Exact scalar reference path for committed decode.
  std::vector<float> s1l, s1h, s2l, s2h, s3l, s3h;
  gpu.ForwardTokenWithHidden(tok1, pos, &s1l, &s1h);
  gpu.ForwardTokenWithHidden(tok2, pos + 1, &s2l, &s2h);
  gpu.ForwardTokenWithHidden(tok3, pos + 2, &s3l, &s3h);

  // Mode D verification is exact batched; restore the prefill frontier and
  // verify two rows with recording.
  gpu.RestoreState(0, false);
  const std::vector<std::uint32_t> cand = {tok1, tok2};
  std::vector<float> v_logits, v_hidden;
  std::vector<std::uint32_t> ids;
  gpu.ForwardRows(cand, pos, &v_logits, &v_hidden, true, 0, true, &ids,
                  LingForwardPhase::kExact);
  bool ok =
      ids.size() == 2 && ids[0] == HostArgmax(s1l) && ids[1] == HostArgmax(s2l);
  if (ok) {
    ok = std::memcmp(v_logits.data(), s1l.data(), s1l.size() * sizeof(float)) ==
             0 &&
         std::memcmp(v_logits.data() + s1l.size(), s2l.data(),
                     s2l.size() * sizeof(float)) == 0 &&
         std::memcmp(v_hidden.data(), s1h.data(), s1h.size() * sizeof(float)) ==
             0 &&
         std::memcmp(v_hidden.data() + s1h.size(), s2h.data(),
                     s2h.size() * sizeof(float)) == 0;
  }
  // Commit the verified prefix and continue exact decode.
  if (ok) {
    gpu.RestoreState(0, true);
    ok = gpu.CommitRecordedPrefix(cand, pos, 0);
    if (ok) {
      std::vector<float> cl, ch;
      gpu.ForwardTokenWithHidden(tok3, pos + 2, &cl, &ch);
      ok = Exact(cl, s3l) && Exact(ch, s3h);
    }
  }
  if (!ok) {
    std::fprintf(stderr, "phase exact decode/verify + rollback commit: FAIL\n");
    ++g_failures;
  } else {
    std::printf("phase exact decode/verify + rollback commit: PASS\n");
  }

  // Host cache restore must reproduce the frontier decode bit for bit.
  gpu.Reset();
  gpu.ForwardRows(seq, 0, &frontier, &hidden, false, 0, false, nullptr,
                  LingForwardPhase::kPrefill);
  const HostState saved = CaptureState(gpu, pos);
  std::vector<float> l0, h0;
  gpu.ForwardTokenWithHidden(tok1, pos, &l0, &h0);
  gpu.Reset();
  RestoreState(gpu, saved);
  std::vector<float> l1, h1;
  gpu.ForwardTokenWithHidden(tok1, pos, &l1, &h1);
  if (!Exact(l0, l1) || !Exact(h0, h1)) {
    std::fprintf(stderr, "phase host cache restore: FAIL\n");
    ++g_failures;
  } else {
    std::printf("phase host cache restore: PASS\n");
  }

  TestCachePieces(gpu, saved, seq, frontier, hidden, l0);

  // Quantify the expected cross-history difference: prefilling tok1 through
  // Q8_1 prompt ingestion versus exact decode after a Q8_1 prompt.
  gpu.Reset();
  std::vector<float> gen_logits, gen_hidden;
  gpu.ForwardRows(seq, 0, &frontier, &hidden, false, 0, false, nullptr,
                  LingForwardPhase::kPrefill);
  gpu.ForwardTokenWithHidden(tok1, pos, &gen_logits, &gen_hidden);
  std::vector<std::uint32_t> extended = seq;
  extended.push_back(tok1);
  gpu.Reset();
  std::vector<float> pre_logits, pre_hidden;
  gpu.ForwardRows(extended, 0, &pre_logits, &pre_hidden, false, 0, false,
                  nullptr, LingForwardPhase::kPrefill);
  double max_abs = 0.0;
  for (std::size_t i = 0; i < gen_logits.size(); ++i)
    max_abs =
        std::max(max_abs, std::fabs(double(gen_logits[i] - pre_logits[i])));
  const auto gen_top = HostArgmax(gen_logits);
  const auto pre_top = HostArgmax(pre_logits);
  std::printf(
      "phase cross-history: top1 %s (exact-suffix %u vs prefill %u), "
      "max|d| %.4g\n",
      gen_top == pre_top ? "same" : "different", gen_top, pre_top, max_abs);
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--model" && i + 1 < argc)
      model_path = argv[++i];
  }
  if (model_path.empty()) {
    if (const char* env = std::getenv("GUFO_LING32_GGUF"))
      model_path = env;
  }
  if (model_path.empty()) {
    std::fprintf(stderr, "ling32_phase_test: --model required\n");
    return argc == 1 ? 77 : 2;
  }
  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(model_path, &error);
  if (!reader) {
    std::fprintf(stderr, "open failed: %s\n", error.c_str());
    return 1;
  }
  const auto weights = LingWeights::Bind(*reader, &error);
  if (!weights.has_value()) {
    std::fprintf(stderr, "bind failed: %s\n", error.c_str());
    return 1;
  }
  auto gpu = LingGpuModel::Load(*reader, *weights, 256, &error, false, true, 1,
                                LingQuantExperiment::kPhasePrecision);
  if (!gpu) {
    std::fprintf(stderr, "gpu load failed: %s\n", error.c_str());
    return 1;
  }
  const std::uint32_t pool[] = {678,   7706, 300, 11406, 341,   198,   1640,
                                90827, 268,  13,  3901,  13187, 46998, 40977};
  std::vector<std::uint32_t> seq(32);
  for (std::uint32_t i = 0; i < seq.size(); ++i)
    seq[i] = pool[i % 14];
  TestPromptSplit(*gpu, seq);
  TestDecodeVerify(*gpu, seq);
  if (g_failures != 0) {
    std::fprintf(stderr, "%d phase test(s) failed\n", g_failures);
    return 1;
  }
  std::printf("ALL PHASE TESTS PASS\n");
  return 0;
}
