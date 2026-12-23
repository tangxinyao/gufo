#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "gufo/ext/adapter.hpp"
#include "src/models/ling32_air/ling_gpu.hpp"

namespace gufo::models::ling32_air {

/// Per-session execution state the runner and the continuation cache share:
/// the GPU model's session index plus the host-side token sequence and the
/// frontier logits. The model's KDA recurrent state and MLA KV cache live on
/// the device and are serialized by the adapter on checkpoint/restore.
class LingSession {
public:
  LingSession(LingGpuModel* model, std::uint32_t session,
              std::uint32_t max_context);

  [[nodiscard]] LingGpuModel& Model() const { return *model_; }
  [[nodiscard]] std::uint32_t SessionIndex() const noexcept { return session_; }
  [[nodiscard]] std::uint32_t MaxContext() const noexcept {
    return max_context_;
  }

  [[nodiscard]] std::uint32_t Position() const noexcept { return position_; }
  [[nodiscard]] const std::vector<std::uint32_t>& Tokens() const noexcept {
    return tokens_;
  }
  [[nodiscard]] const std::vector<float>& Logits() const noexcept {
    return logits_;
  }
  [[nodiscard]] bool HasLogits() const noexcept { return !logits_.empty(); }
  [[nodiscard]] std::vector<float> CopyLogits() const { return logits_; }
  void SetDraftHidden(std::span<const float> hidden) {
    draft_hidden_.assign(hidden.begin(), hidden.end());
    live_draft_ = true;
  }
  [[nodiscard]] std::span<const float> DraftHidden() const {
    return draft_hidden_;
  }

  void Reset();
  /// Installed by the adapter slot: runs before Sync/Evaluate overwrite rows
  /// [first, end).
  void SetWriteHook(
      std::function<void(std::uint64_t first, std::uint64_t end)> hook) {
    write_hook_ = std::move(hook);
  }
  /// Installed by the runner state: catches up lazy MTP KV rows before a
  /// cache snapshot copies the draft slot.
  void SetDraftFlushHook(std::function<void()> hook) {
    draft_flush_hook_ = std::move(hook);
  }
  void FlushDraft() const {
    // Never flush a previous request's lazy rows over a restored checkpoint.
    if (live_draft_ && draft_flush_hook_) {
      draft_flush_hook_();
    }
  }
  /// Reconcile after a cache restore: the adapter has already loaded tokens,
  /// logits and the device recurrent/KV state; this fixes the position book-
  /// keeping. The device session is reset before the adapter loads.
  void OnRestored(std::uint32_t position, std::vector<std::uint32_t> tokens,
                  std::vector<float> logits, std::vector<float> draft_hidden);
  /// Replaces the host-side token/logit bookkeeping after a speculative pass
  /// drove the device state directly. `tokens.size()` becomes Position().
  void SetEvaluatedState(std::vector<std::uint32_t> tokens,
                         std::vector<float> logits);
  /// Appends tokens a speculative step just evaluated to the retained
  /// sequence and publishes the resulting frontier logits.
  void AppendEvaluatedTokens(std::span<const std::uint32_t> tokens,
                             std::vector<float> logits);
  /// Announces a device write range to the component-cache guard.
  void AnnounceWrite(std::uint64_t first, std::uint64_t end) {
    if (write_hook_) {
      write_hook_(first, end);
    }
  }

  /// Prefills `tokens[offset, end)` at device positions `offset..end`; the
  /// session's position must equal `offset`. On success Position() == end and
  /// Logits() holds the last token's logits. Returns false and fills `error`
  /// on failure (the session is then invalid).
  bool Sync(std::span<const std::uint32_t> tokens, std::size_t offset,
            std::size_t end, std::string* error);
  /// Evaluates one token at Position(), appends it and captures the frontier
  /// logits. Returns false and fills `error` on failure.
  bool Evaluate(std::uint32_t token, std::string* error);

private:
  LingGpuModel* model_;
  std::uint32_t session_;
  std::uint32_t max_context_;
  std::uint32_t position_{0};
  std::vector<std::uint32_t> tokens_;
  std::vector<float> logits_;
  std::vector<float> draft_hidden_;
  bool live_draft_{false};
  std::function<void(std::uint64_t, std::uint64_t)> write_hook_;
  std::function<void()> draft_flush_hook_;
};

enum class LingContinuationPart : std::uint8_t {
  kTokens,
  kKv,   // one MLA layer's KV rows (kv_dim floats per token)
  kKda,  // the whole recurrent state (conv history + S matrix, F32)
  kLogits,
  kDraft,
};

struct LingContinuationComponent {
  cache::ComponentDescriptor descriptor;
  LingContinuationPart part;
  std::uint32_t layer{0};  // kKv: n_layer denotes the draft slot.
};

/// Serves Ling-3.2-air sessions to the component cache. The token sequence and
/// each trunk MLA layer's KV rows are append rows (one KV row per token per
/// layer); the recurrent KDA state and the frontier logits are one private
/// component each. MTP adds one append-only KV component and one private
/// frontier (position, M-RoPE axes and normalized target hidden).
class LingContinuationAdapter final : public cache::Adapter {
public:
  LingContinuationAdapter(LingGpuModel* model, std::uint32_t context,
                          cache::Identity identity, bool mtp = false,
                          bool persistent_identity = false);
  ~LingContinuationAdapter() override;

  [[nodiscard]] LingSession& GetSession(cache::Slot&);
  [[nodiscard]] std::uint32_t SessionIndex(const cache::Slot&) const;

  [[nodiscard]] std::vector<cache::BackingClass> BackingPlan(
      std::size_t ram_bytes) const override;
  [[nodiscard]] cache::Capabilities GetCapabilities() const override;
  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
      const override;
  [[nodiscard]] cache::Identity CompatibilityIdentity() const override;
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard&) override;
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot&) const override;
  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(
      const cache::Slot&, cache::Rows first, cache::Rows end) const override;
  void BeginRestore(cache::Slot&,
                    std::span<const cache::ComponentPosition>) override;
  [[nodiscard]] cache::Completion CapturePrivate(const cache::Slot&,
                                                 cache::ComponentId,
                                                 std::span<std::byte>,
                                                 cache::Stream&) override;
  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot&, cache::ComponentId,
                                              std::span<const std::byte>,
                                              cache::Stream&) override;
  [[nodiscard]] cache::Completion CapturePrivatePiece(const cache::Slot&,
                                                      cache::ComponentId,
                                                      std::size_t offset,
                                                      std::span<std::byte>,
                                                      cache::Stream&) override;
  [[nodiscard]] cache::Completion LoadPrivatePiece(cache::Slot&,
                                                   cache::ComponentId,
                                                   std::size_t offset,
                                                   std::span<const std::byte>,
                                                   cache::Stream&) override;
  [[nodiscard]] cache::Completion CopyRowsOut(
      const cache::Slot&, cache::ComponentId, cache::Rows first,
      cache::Rows end, std::span<std::byte>, cache::Stream&) override;
  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot&, cache::ComponentId,
                                             cache::Rows first, cache::Rows end,
                                             std::span<const std::byte>,
                                             cache::Stream&) override;
  [[nodiscard]] bool Validate(
      cache::Slot&, std::span<const cache::ComponentPosition>) override;
  [[nodiscard]] bool Invalidate(cache::Slot&) noexcept override;

private:
  class State;
  [[nodiscard]] State& As(cache::Slot&) const;
  [[nodiscard]] const State& As(const cache::Slot&) const;
  [[nodiscard]] const LingContinuationComponent& Component(
      cache::ComponentId) const;
  [[nodiscard]] std::vector<cache::ComponentPosition> PositionsAt(
      cache::Rows tokens) const;
  [[nodiscard]] cache::Rows Capacity(const LingContinuationComponent&) const;

  LingGpuModel* model_;
  std::uint32_t context_;
  std::uint32_t next_session_{0};
  std::vector<LingContinuationComponent> components_;
  std::vector<cache::ComponentDescriptor> descriptors_;
  cache::Identity identity_;
  bool persistent_identity_;
};

}  // namespace gufo::models::ling32_air
