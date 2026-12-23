#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/models/ling32_air/ling_config.hpp"
#include "src/models/ling32_air/ling_precision.hpp"
#include "src/models/ling32_air/ling_weights.hpp"

namespace gufo::core {
class GgufReader;
}

namespace gufo::models::ling32_air {

/// Experimental projection paths for isolated WMMA/quantization experiments.
/// Production runner always uses kExact.
enum class LingForwardPhase : std::uint32_t {
  kAuto,
  kPrefill,
  kExact,
  kTrialDecode,
};

/// Only test executables supply these. Keep the MLA WMMA kernels
/// in the test executables, not in the extension or the precision presets.
struct LingPrecisionTrials {
  static constexpr unsigned kMaxSplits = 1024;
  unsigned gate_up_min_hot = 0;
  void (*mla_prefill)(const float* latent, const float* query,
                      const float* cache, unsigned pos, unsigned rows,
                      float* out) = nullptr;
  unsigned mla_decode_splits = 0;
  void (*mla_expanded)(const float* kb, const float* vb, const float* query,
                       const float* cache, unsigned pos, unsigned rows,
                       void* scratch, void* stats, float* out, unsigned slot,
                       void* pack_cache) = nullptr;
  std::size_t mla_expanded_scratch_floats = 0;

  // Adaptive uses the expanded trial's shape checks and workspace. Supply
  // its narrow-chunk fallback separately from the fixed absorbed trial.
  static constexpr unsigned kExpandedMinRows = 512;
  // gfx1151: one 32-head workgroup per split. Switch only where the
  // full-model and HTTP measurements agree; 16K retries were noisy.
  static constexpr unsigned kLongDepth = 32768;
  static constexpr unsigned kShortSplits = 32;
  static constexpr unsigned kLongSplits = 40;
  bool mla_adaptive_decode = false;
  decltype(mla_prefill) mla_adaptive_absorbed = nullptr;
  void* mla_pack_cache = nullptr;  // Borrowed from the evaluator for this load.
};

enum class LingQuantExperiment : std::uint32_t {
  kExact = 0,
  kWmmaBatched = 1,
  kUnifiedQ8 = 2,
  kPhasePrecision = 3,
};

/// Dispatch and cost observability for the experimental precision policy.
/// Counters are cheap and always accumulated when a non-Exact policy is
/// active; GPU timing fields are populated only with `profile_dispatch`.
struct LingDispatchStats {
  std::uint64_t exact_kernel_invocations = 0;
  std::uint64_t wmma_int8_kernel_invocations = 0;
  std::uint64_t wmma_fp16_kernel_invocations = 0;
  std::uint64_t wmma_eligible_ops = 0;
  std::uint64_t wmma_executed_ops = 0;
  std::uint64_t fallback_ops = 0;
  std::uint64_t activation_quant_calls = 0;
  std::uint64_t activation_quant_bytes = 0;
  double activation_quant_ms = 0.0;
  std::uint64_t activation_fp16_cast_calls = 0;
  std::uint64_t activation_fp16_cast_bytes = 0;
  double activation_fp16_cast_ms = 0.0;
  std::uint64_t weight_conversion_calls = 0;
  double weight_conversion_ms = 0.0;
  std::uint64_t temporary_q8_scratch_bytes = 0;
  std::uint64_t temporary_fp16_scratch_bytes = 0;
  std::uint64_t temporary_expert_wmma_bytes = 0;
  std::uint64_t expert_down_route_count = 0;
  std::uint64_t expert_down_group_count = 0;
  std::uint64_t expert_down_tile_padding_slots = 0;
  // One call per dispatched layer/chunk, not estimated hot routes or tiles.
  std::uint64_t trial_gate_up_calls = 0;
  std::uint64_t trial_mla_prefill_calls = 0;
  std::uint64_t trial_mla_expanded_calls = 0;
  std::uint64_t trial_mla_decode_calls = 0;
  std::uint64_t trial_mla_decode_32_calls = 0;
  std::uint64_t trial_mla_decode_40_calls = 0;
  std::uint64_t trial_mla_decode_64_calls = 0;
  std::map<std::string, std::uint64_t> fallback_reasons;
};

/// Per-position M-RoPE axes for a prompt; image prompts differ on the height
/// and width axes and shift following text by the image span delta.
struct LingPromptAxis {
  std::uint32_t temporal{0};
  std::uint32_t height{0};
  std::uint32_t width{0};
};

/// An image token embedding injected at one physical KV position.
struct LingImageEmbeddingInput {
  std::uint32_t position{0};
  std::span<const float> embedding;
};

/// Diagnostic route sample from one MoE call (test/tooling only).
struct LingRouteSample {
  std::uint32_t layer{0};
  std::uint32_t rows{0};
  std::vector<std::uint32_t> experts;
  std::vector<float> weights;
  std::vector<float> router_logits;  // [rows][n_expert] diagnostic dump
};

/// Captured post-layer residual stream for numerical validation (tooling only).
struct LingLayerActivation {
  std::uint32_t layer{0};
  std::uint32_t rows{0};
  std::vector<float> values;
};

/// Captured projection input rows for numerical error attribution (tooling
/// only). `inputs` holds the first min(rows, cap) activation rows in FP32,
/// row-major `[captured_rows][k]`.
struct LingProjectionCapture {
  std::uint32_t layer{0};
  LingProjectionClass cls{LingProjectionClass::kDenseFfn};
  std::uint32_t rows{0};
  std::uint32_t captured_rows{0};
  std::uint32_t k{0};
  std::uint32_t m{0};
  std::uint32_t weight_type{0};
  std::uint32_t invocation{0};
  std::string name;
  std::uint64_t tensor_bytes{0};
  std::vector<float> inputs;
};

/// Diagnostic forced routing entry. Only tooling uses this; the production
/// path never installs forced routes.
struct LingForcedRoute {
  std::uint32_t layer{0};
  std::uint32_t row{0};
  std::uint32_t slot{0};
  std::uint32_t expert{0};
  float weight{0.0F};
};

/// GPU text runtime for Ling-3.2-air: uploads the bound GGUF tensors to the
/// HIP device, runs the KDA / gated MLA / MoE layers with the Ling kernels and
/// the shared Qwen quantized GEMV operators, and returns host logits.
class LingGpuModel {
public:
  /// `session_count` independent recurrent/KV state slots (each session's
  /// KDA state + MLA KV cache) share the uploaded weights and serialized
  /// execution scratch. Sessions run one at a time under the model mutex.
  [[nodiscard]] static std::unique_ptr<LingGpuModel> Load(
      const core::GgufReader& reader, const LingWeights& host_weights,
      std::uint32_t max_context, std::string* error,
      bool stream_experts = false, bool prefetch_experts = true,
      std::uint32_t session_count = 1,
      LingQuantExperiment quant_experiment = LingQuantExperiment::kExact,
      std::uint32_t chunk_rows = 0, LingPrecisionPolicy precision_policy = {},
      bool profile_dispatch = false, LingPrecisionTrials trials = {});
  ~LingGpuModel();
  LingGpuModel(const LingGpuModel&) = delete;
  LingGpuModel& operator=(const LingGpuModel&) = delete;

  [[nodiscard]] std::uint32_t SessionCount() const noexcept;
  void Reset(std::uint32_t session = 0, bool synchronize = false);
  /// Snapshots the recurrent state (KDA conv history + S) and the MLA KV
  /// frontier, so RestoreState can roll back to `position`.
  void SaveState(std::uint32_t position, std::uint32_t session = 0);
  /// Restores the snapshot taken by the last SaveState: KDA state is copied
  /// back and the MLA KV cache is truncated to the saved frontier.
  void RestoreState(std::uint32_t session = 0,
                    bool retain_tentative_kv = false);
  /// After restoring the KDA backup, replay only the recorded recurrent
  /// operands of this verified prefix. MLA rows already occupy their slots.
  bool CommitRecordedPrefix(std::span<const std::uint32_t> tokens,
                            std::uint32_t start_pos, std::uint32_t session);
  void ForwardToken(std::uint32_t token, std::uint32_t pos,
                    std::vector<float>* logits, std::uint32_t session = 0);
  /// Like ForwardToken, also returning the post-output-norm hidden state that
  /// the MTP layer consumes (`h_nextn`).
  void ForwardTokenWithHidden(std::uint32_t token, std::uint32_t pos,
                              std::vector<float>* logits,
                              std::vector<float>* hidden,
                              std::uint32_t session = 0);
  /// Forward with explicit M-RoPE axes (temporal, height, width) for image
  /// tokens; `pos` is the KV cache position. Text passes t=h=w=pos.
  void ForwardTokenMrope(std::uint32_t token, std::uint32_t pos_t,
                         std::uint32_t pos_h, std::uint32_t pos_w,
                         std::uint32_t pos, std::vector<float>* logits,
                         std::vector<float>* hidden = nullptr,
                         std::uint32_t session = 0);
  /// Installs the current prompt's per-position M-RoPE axes (indexed by
  /// physical position from zero), the delta applied to later generated text
  /// positions, and image token embeddings keyed by physical position.
  /// Passing empty spans clears the layout. The model copies every input.
  void SetSessionPromptInputs(std::uint32_t session,
                              std::span<const LingPromptAxis> axes,
                              std::int32_t tail_delta,
                              std::span<const LingImageEmbeddingInput> images);
  /// Runs the single MTP draft layer on `token` at `pos` with the target
  /// hidden state it pairs with, returning draft logits and its normalized
  /// output hidden state. Uses the MTP layer's own KV slot.
  void MtpForward(std::uint32_t token, std::span<const float> target_hidden,
                  std::uint32_t pos, std::vector<float>* logits,
                  std::vector<float>* hidden_nextn, std::uint32_t session = 0);
  /// Propose a greedy draft chain, keeping its hidden rows and logits on GPU.
  void MtpGreedy(std::uint32_t token, std::span<const float> hidden,
                 std::uint32_t pos, std::span<std::uint32_t> drafts,
                 std::uint32_t session = 0);
  /// Batched MTP KV catch-up: runs the single MTP layer for `tokens` at
  /// consecutive positions `start_pos..` with one target hidden row per token
  /// and writes the MTP KV rows only (no logits). Used after a wide lookup
  /// verification commits accepted rows without running the draft chain.
  void MtpForwardRowsKv(std::span<const std::uint32_t> tokens,
                        std::span<const float> target_hidden_rows,
                        std::uint32_t start_pos, std::uint32_t session = 0);
  /// MTP shares the last target row's rotation. Keep its axes with the
  /// session so the phase survives restore and interleaved execution.
  LingPromptAxis DraftAxis(std::uint32_t session);
  void RestoreDraftAxis(std::uint32_t session, LingPromptAxis axis);
  /// Zeroes the MTP layer's KV cache slot.
  void ResetMtp(std::uint32_t session = 0);
  /// Runs consecutive causal rows. Optional outputs are overwritten: all
  /// normalized hidden rows, and either all logits or only the frontier.
  /// When `argmax` is non-null, every row's greedy argmax is written there;
  /// a single-chunk pass keeps its device logits available to
  /// CopyVerificationLogitsRow until the next forward.
  void ForwardRows(std::span<const std::uint32_t> tokens,
                   std::uint32_t start_pos, std::vector<float>* logits,
                   std::vector<float>* hidden, bool all_logits,
                   std::uint32_t session = 0, bool record = false,
                   std::vector<std::uint32_t>* argmax = nullptr,
                   LingForwardPhase phase = LingForwardPhase::kAuto);
  /// Rows per batched layer pass (the resident packed-model chunk size).
  [[nodiscard]] std::uint32_t MaxChunkRows() const noexcept;
  /// Copies one logits row from the last single-chunk ForwardRows(..., argmax)
  /// pass while its device buffer is still current.
  void CopyVerificationLogitsRow(std::uint32_t row, std::vector<float>* logits,
                                 std::uint32_t session = 0);
  /// Feeds every token at consecutive positions starting at `start_pos` and
  /// appends one vocabulary logits row per position to `all_logits`.
  void ForwardPrompt(std::span<const std::uint32_t> tokens,
                     std::uint32_t start_pos, std::vector<float>* all_logits,
                     std::uint32_t session = 0);
  /// Copies the logits of the last executed token (device `logits` buffer) to
  /// host. Useful after a `ForwardPrompt(..., nullptr)` prefill.
  void CopyLastLogits(std::uint32_t session, std::vector<float>* logits);
  /// Copies the last executed token's post-output-norm hidden state
  /// (`h_nextn`).
  void CopyLastHidden(std::uint32_t session, std::vector<float>* hidden);

  /// Test/tooling hook: capture each MoE call's selected experts on the host.
  /// Enabling clears previously captured samples; production never enables it.
  void SetRouteCapture(bool enabled);
  std::vector<LingRouteSample> TakeRouteSamples();
  /// Test/tooling hook: capture the post-layer residual stream for the listed
  /// trunk layers on every batched layer pass. Production never enables it.
  void SetLayerCapture(std::span<const std::uint32_t> layers);
  std::vector<LingLayerActivation> TakeLayerCaptures();
  /// Test/tooling hook: capture dense projection inputs (first `max_rows`
  /// rows of each invocation) at the listed layers. Production never enables.
  void SetProjectionCapture(std::span<const std::uint32_t> layers,
                            std::uint32_t max_rows);
  std::vector<LingProjectionCapture> TakeProjectionCaptures();
  /// Test/tooling hook: overwrite MoE routing with a fixed table. When
  /// `recompute_weights` is true the expert indices are forced from the table
  /// and route weights are recomputed from the current router logits for those
  /// experts (M2 diagnostic); otherwise both indices and weights come from
  /// the table (M3 diagnostic). Production never installs forced routes.
  void SetForcedRoutes(std::span<const LingForcedRoute> routes,
                       bool recompute_weights);
  void ClearForcedRoutes();
  /// Experimental precision policy and dispatch counters (see
  /// LingDispatchStats). The production default exposes zero counters.
  [[nodiscard]] LingPrecisionPolicy PrecisionPolicy() const noexcept;
  [[nodiscard]] LingDispatchStats GetDispatchStats() const;
  void ResetDispatchStats();

  // Host serialization for the continuation cache. All sizes are byte counts.
  [[nodiscard]] std::size_t KdaStateBytes() const noexcept;
  [[nodiscard]] std::size_t KvRowBytes() const noexcept;
  [[nodiscard]] std::size_t KvDim() const noexcept;
  [[nodiscard]] std::uint32_t KvSlotCount() const noexcept;
  /// The KV cache slot index of trunk layer `il` (0..n_layer-1), or -1 for a
  /// KDA layer. The MTP layer's slot is `KvSlotForLayer(n_layer)`.
  [[nodiscard]] std::int32_t KvSlotForLayer(std::uint32_t il) const noexcept;
  /// Copies a session's whole recurrent state (KDA conv history + S matrix,
  /// F32) to `host` (`KdaStateBytes()` bytes), device to host.
  void CopyKdaStateOut(std::uint32_t session, void* host);
  /// Host to device restore of the whole recurrent state.
  void CopyKdaStateIn(std::uint32_t session, const void* host);
  /// Byte slices of the same representation, including unaligned slices
  /// straddling the two device allocations.
  void CopyKdaStateOut(std::uint32_t session, std::size_t offset,
                       std::span<std::byte> host);
  void CopyKdaStateIn(std::uint32_t session, std::size_t offset,
                      std::span<const std::byte> host);
  /// Contiguous whole MLA KV rows starting at `pos`, within one slot.
  void CopyKvRowsOut(std::uint32_t session, std::uint32_t slot,
                     std::uint32_t pos, std::span<std::byte> host);
  void CopyKvRowsIn(std::uint32_t session, std::uint32_t slot,
                    std::uint32_t pos, std::span<const std::byte> host);

  [[nodiscard]] const LingConfig& config() const noexcept { return config_; }
  [[nodiscard]] std::uint64_t UploadedBytes() const noexcept {
    return uploaded_bytes_;
  }
  /// Host bytes prefaulted by the route-prediction prefetch worker (streaming
  /// mode with prefetch enabled); 0 otherwise.
  [[nodiscard]] std::uint64_t PrefetchedBytes() const noexcept;
  /// Blocks until every queued prefetch job has finished.
  void DrainPrefetch();
  [[nodiscard]] std::uint32_t MaxContext() const noexcept {
    return max_context_;
  }

  /// Kernel validation hooks: run one attention or FFN layer on `x` with a
  /// clean layer state and return its output (without the residual add).
  /// `x` is the hidden input before the layer's pre-norm.
  void DebugAttentionLayer(std::uint32_t layer, std::span<const float> x,
                           std::vector<float>* out);
  void DebugFfnLayer(std::uint32_t layer, std::span<const float> x,
                     std::vector<float>* out);

private:
  struct Impl;
  explicit LingGpuModel(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
  LingConfig config_;
  std::uint32_t max_context_ = 0;
  std::uint64_t uploaded_bytes_ = 0;
};

}  // namespace gufo::models::ling32_air
