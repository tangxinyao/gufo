#if defined(ENGINE_ENABLE_HIP)
#include "src/models/ling32_air/ling_gpu.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <gufo/ext/experimental/ggml_gemm.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/mapped_prefetch.hpp>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/families/qwen/kernels/ops/gemm.hpp"
#include "src/families/qwen/kernels/ops/norm_residual.hpp"
#include "src/families/qwen/kernels/ops/prefill_fp16.hpp"
#include "src/families/qwen/kernels/ops/token.hpp"
#include "src/models/ling32_air/kernels/ling_batch.hpp"
#include "src/models/ling32_air/kernels/ling_kernels.hpp"
#include "src/models/ling32_air/kernels/ling_q8_experiment.hpp"
#include "src/models/ling32_air/kernels/ling_wmma_experts.hpp"
#include "src/models/ling32_air/ling_cpu.hpp"

namespace gufo::models::ling32_air {
namespace {

void CheckHip(hipError_t error, const char* what) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string("ling32_air: ") + what + ": " +
                             hipGetErrorString(error));
  }
}

void* AllocDevice(std::size_t bytes) {
  void* ptr = nullptr;
  const hipError_t status = hipMalloc(&ptr, std::max<std::size_t>(bytes, 1));
  if (status != hipSuccess) {
    CheckHip(status, "hipMalloc");
  }
  return ptr;
}

// Duplicate a mapped tensor into an F32 host buffer (used for Q5_0 and for the
// per-head MLA k_b / v_b matrices whose K width is not K-quant block aligned).
std::shared_ptr<std::vector<float>> WidenToF32(const LingTensor& tensor) {
  const std::size_t elements = static_cast<std::size_t>(tensor.Elements());
  const std::size_t row_len = static_cast<std::size_t>(tensor.ne[0]);
  auto out = std::make_shared<std::vector<float>>(elements);
  std::size_t written = 0;
  for (std::uint64_t slice = 0; slice < tensor.ne[2]; ++slice) {
    for (std::uint64_t row = 0; row < tensor.ne[1]; ++row) {
      const void* src = tensor.Row(slice, row);
      if (tensor.type == GgmlType::kF32) {
        std::memcpy(out->data() + written, src, row_len * sizeof(float));
      } else if (tensor.type == GgmlType::kBF16 ||
                 tensor.type == GgmlType::kF16) {
        quant::Dequantize(tensor.type, src, out->data() + written, row_len);
      } else {
        quant::Dequantize(tensor.type, src, out->data() + written, row_len);
      }
      written += row_len;
    }
  }
  return out;
}

bool IsExpertTensor(std::string_view name) {
  return name.ends_with(".ffn_gate_exps.weight") ||
         name.ends_with(".ffn_up_exps.weight") ||
         name.ends_with(".ffn_down_exps.weight");
}

// Shape thresholds for the Selective WMMA policy, chosen from the real-model
// chunk sweep (FP16 WMMA beats Exact from 64 rows upward; 16/32 rows stay
// Exact) and the expert-down chunk sweep (WMMA is faster from 64 rows upward).
// The `selective-wmma` preset keeps expert down Exact because its measured
// accuracy loss was too large; `--ling-expert-down selective` remains an
// explicit experimental override.
constexpr std::size_t kLingQ8ActTileBytes = 576;
constexpr std::uint32_t kSelectiveDenseMinRows = 64;
constexpr std::uint32_t kSelectiveExpertDownMinRows = 64;

}  // namespace

struct LingGpuModel::Impl {
  LingConfig config;
  std::uint32_t max_context = 0;
  LingWeights gpu_weights;  // data pointers replaced by device pointers
  LingQuantExperiment quant_experiment = LingQuantExperiment::kExact;
  LingForwardPhase quant_phase = LingForwardPhase::kAuto;
  LingPrecisionPolicy policy;
  LingPrecisionTrials trials;
  bool policy_active = false;
  bool profile_dispatch = false;
  LingDispatchStats stats;
  void* q8_scratch = nullptr;
  std::size_t q8_scratch_bytes = 0;
  const float* q8_cache_x = nullptr;
  std::uint32_t q8_cache_rows = 0;
  std::uint32_t q8_cache_dim = 0;
  bool q8_cache_valid = false;
  void* fp16_scratch = nullptr;
  std::size_t fp16_scratch_bytes = 0;
  const float* fp16_cache_x = nullptr;
  std::uint32_t fp16_cache_rows = 0;
  std::uint32_t fp16_cache_dim = 0;
  bool fp16_cache_valid = false;
  unsigned* route_plan_wide = nullptr;
  void* expert_wmma_scratch = nullptr;
  std::size_t expert_wmma_scratch_bytes = 0;
  float* expert_wmma_sums = nullptr;
  unsigned expert_wmma_scratch_groups = 0;
  unsigned expert_wmma_scratch_k = 0;
  void* expert_fp16_scratch = nullptr;
  std::size_t expert_fp16_scratch_bytes = 0;
  unsigned expert_fp16_scratch_groups = 0;
  unsigned expert_fp16_scratch_k = 0;

  std::vector<void*> allocations;

  // Recurrent/KV state. Each session owns its own KDA conv history, KDA
  // recurrent S matrix and MLA KV cache; the weights and per-call scratch are
  // shared and guarded by `exec_mu`.
  std::uint32_t conv_range = 0;
  std::uint32_t ssm_head_elems = 0;
  std::uint32_t kv_dim = 0;
  std::vector<std::int32_t> kv_slot;
  std::uint32_t mla_slots = 0;
  struct SessionState {
    float* conv_state = nullptr;
    float* ssm_state = nullptr;
    float* kv_state = nullptr;
    float* conv_state_backup = nullptr;
    float* ssm_state_backup = nullptr;
    std::uint32_t saved_kv_pos = 0;
    // Prompt-layout overrides and image embeddings for the active request.
    LingPromptAxis draft_axis;
    float* operands = nullptr;
    std::uint32_t operand_rows = 0;
    float* verification_logits = nullptr;
    std::uint32_t verification_capacity = 0;
    std::uint32_t verification_rows = 0;
    bool verification_valid = false;
    std::vector<std::uint32_t> recorded;
    bool replay_ready = false;
    std::vector<LingPromptAxis> prompt_axes;
    std::int32_t tail_delta = 0;
    std::unordered_map<std::uint32_t, std::vector<float>> image_embeddings;
  };
  std::vector<SessionState> sessions;
  std::uint32_t current = 0;
  std::mutex exec_mu;
  // Convenience aliases to the active session's buffers (set by SelectSession).
  float* conv_state = nullptr;
  float* ssm_state = nullptr;
  float* kv_state = nullptr;
  float* conv_state_backup = nullptr;
  float* ssm_state_backup = nullptr;
  std::uint32_t saved_kv_pos = 0;

  void SelectSession(std::uint32_t session) {
    if (session >= sessions.size()) {
      throw std::out_of_range("ling32_air: invalid session index");
    }
    SessionState& s = sessions[session];
    conv_state = s.conv_state;
    ssm_state = s.ssm_state;
    kv_state = s.kv_state;
    conv_state_backup = s.conv_state_backup;
    ssm_state_backup = s.ssm_state_backup;
    saved_kv_pos = s.saved_kv_pos;
    current = session;
  }

  void CommitSession() { sessions[current].saved_kv_pos = saved_kv_pos; }

  std::size_t ConvBytes() const noexcept {
    return sizeof(float) * config.block_count * conv_range;
  }
  std::size_t SsmBytes() const noexcept {
    return sizeof(float) * config.block_count * config.n_head * ssm_head_elems;
  }

  template<class Byte, class Copy>
  void CopyKdaPiece(std::uint32_t session, std::size_t offset,
                    std::span<Byte> host, Copy copy) {
    const std::size_t conv = ConvBytes();
    const std::size_t total = conv + SsmBytes();
    if (offset > total || host.size() > total - offset) {
      throw std::out_of_range("ling32_air: invalid KDA byte range");
    }
    SelectSession(session);
    if (offset < conv && !host.empty()) {
      const auto n = std::min(host.size(), conv - offset);
      copy(reinterpret_cast<std::byte*>(conv_state) + offset, host.first(n));
      host = host.subspan(n);
      offset += n;
    }
    if (!host.empty()) {
      copy(reinterpret_cast<std::byte*>(ssm_state) + (offset - conv), host);
    }
  }

  /// Resolves a physical position's M-RoPE axes and optional image embedding
  /// from the active session's installed prompt layout.
  const float* ResolvePromptInput(std::uint32_t pos, std::uint32_t* pos_t,
                                  std::uint32_t* pos_h, std::uint32_t* pos_w) {
    const auto& session = sessions[current];
    if (pos < session.prompt_axes.size()) {
      const auto& axis = session.prompt_axes[pos];
      *pos_t = axis.temporal;
      *pos_h = axis.height;
      *pos_w = axis.width;
    } else if (session.tail_delta != 0) {
      const std::int64_t shifted =
          static_cast<std::int64_t>(pos) + session.tail_delta;
      if (shifted < 0 || shifted > std::numeric_limits<std::uint32_t>::max()) {
        throw std::out_of_range("ling32_air: shifted M-RoPE position");
      }
      *pos_t = *pos_h = *pos_w = static_cast<std::uint32_t>(shifted);
    } else {
      *pos_t = *pos_h = *pos_w = pos;
    }
    const auto found = session.image_embeddings.find(pos);
    return found == session.image_embeddings.end() ? nullptr
                                                   : found->second.data();
  }

  const float* FindImageEmbedding(std::uint32_t pos) {
    const auto& map = sessions[current].image_embeddings;
    const auto found = map.find(pos);
    return found == map.end() ? nullptr : found->second.data();
  }

  // Scratch.
  float* hidden = nullptr;
  float* normed = nullptr;
  float* attn_out_buf = nullptr;
  float* ffn_out_buf = nullptr;
  float* embed_buf = nullptr;
  float* raw_q = nullptr;
  float* raw_k = nullptr;
  float* raw_v = nullptr;
  float* qconv = nullptr;
  float* kconv = nullptr;
  float* vconv = nullptr;
  float* fraw = nullptr;
  float* beta_logits = nullptr;
  float* kda_o = nullptr;
  float* kda_o_normed = nullptr;
  float* kda_g = nullptr;
  float* kda_act = nullptr;
  float* q_all = nullptr;
  float* q_a_buf = nullptr;
  float* q_a_normed = nullptr;
  float* kv_all = nullptr;
  float* kv_norm_buf = nullptr;
  float* q_latent = nullptr;
  float* ctx_latent = nullptr;
  float* v_out = nullptr;
  float* mla_gate_buf = nullptr;
  float* mla_attn_buf = nullptr;
  std::uint32_t phase_owner = std::numeric_limits<std::uint32_t>::max();
  float* rope_cos = nullptr;
  float* rope_sin = nullptr;
  float* gate_buf = nullptr;
  float* up_buf = nullptr;
  float* act_buf = nullptr;
  float* down_buf = nullptr;
  float* router_logits = nullptr;
  std::uint32_t* route_idx = nullptr;
  std::uint32_t* route_plan = nullptr;
  std::uint32_t* route_plan_scratch = nullptr;
  std::uint32_t* argmax_buf = nullptr;
  float* route_w = nullptr;
  float* logits = nullptr;
  float* target_hidden = nullptr;
  float* mtp_input_hidden = nullptr;
  float* mtp_concat = nullptr;
  float* mtp_cur = nullptr;
  float* mtp_next_hidden = nullptr;
  float* mtp_hidden_rows = nullptr;
  float* mtp_embed_rows = nullptr;
  float* mtp_e_rows = nullptr;
  float* mtp_h_rows = nullptr;
  float* mtp_concat_rows = nullptr;
  float* mtp_cur_rows = nullptr;
  bool stream_experts = false;
  bool prefetch_experts = true;
  bool capture_routes = false;
  std::uint32_t chunk_row_start = 0;
  std::vector<LingRouteSample> route_samples;
  std::vector<std::uint32_t> capture_layers;
  std::vector<LingLayerActivation> layer_captures;
  std::vector<std::uint32_t> projection_capture_layers;
  std::uint32_t projection_capture_max_rows = 0;
  std::vector<LingProjectionCapture> projection_captures;
  std::map<std::string, std::uint32_t> projection_capture_counts;
  bool forced_routes_enabled = false;
  bool forced_recompute_weights = false;
  std::vector<std::map<std::uint32_t, std::vector<LingForcedRoute>>>
      forced_routes;
  LingWeights stream_host_weights;
  void* expert_stage_gate = nullptr;
  void* expert_stage_up = nullptr;
  void* expert_stage_down = nullptr;
  std::size_t expert_stage_gate_bytes = 0;
  std::size_t expert_stage_up_bytes = 0;
  std::size_t expert_stage_down_bytes = 0;

  // Route-prediction prefetch (streaming). The previous token's per-layer
  // routing predicts this token's experts; a worker pool prefaults those
  // slices so the synchronous expert copies below hit the page cache instead
  // of the SSD. Prefetch is a pure hint: it never changes the computed output.
  struct PrefetchJob {
    const void* ptr = nullptr;
    std::size_t bytes = 0;
  };
  std::vector<std::vector<std::uint32_t>> prev_route;
  bool prev_route_valid = false;
  std::mutex prefetch_mu;
  std::condition_variable prefetch_cv;
  std::deque<PrefetchJob> prefetch_queue;
  std::vector<std::jthread> prefetch_workers;
  std::atomic<bool> prefetch_stop{false};
  std::atomic<std::size_t> prefetch_in_flight{0};
  std::atomic<std::uint64_t> prefetch_bytes{0};

  [[nodiscard]] const LingLayerWeights& Layer(std::uint32_t il) const {
    if (il < config.n_layer) {
      return gpu_weights.layers[il];
    }
    return gpu_weights.mtp->layer;
  }

  void Alloc(float** out, std::size_t floats, bool zero = false) {
    void* ptr = AllocDevice(floats * sizeof(float));
    allocations.push_back(ptr);
    *out = static_cast<float*>(ptr);
    if (zero) {
      CheckHip(hipMemsetAsync(ptr, 0, floats * sizeof(float)), "zero");
    }
  }

  void AllocU32(std::uint32_t** out, std::size_t count) {
    void* ptr = AllocDevice(count * sizeof(std::uint32_t));
    allocations.push_back(ptr);
    *out = static_cast<std::uint32_t*>(ptr);
  }

  void EnqueuePrefetch(const void* ptr, std::size_t bytes) {
    if (ptr == nullptr || bytes == 0) {
      return;
    }
    {
      std::lock_guard<std::mutex> lock(prefetch_mu);
      prefetch_queue.push_back({ptr, bytes});
    }
    prefetch_cv.notify_one();
  }

  static void PrefetchWorker(Impl* self) {
    while (true) {
      PrefetchJob job;
      {
        std::unique_lock<std::mutex> lock(self->prefetch_mu);
        self->prefetch_cv.wait(lock, [self] {
          return self->prefetch_stop.load(std::memory_order_relaxed) ||
                 !self->prefetch_queue.empty();
        });
        if (self->prefetch_queue.empty()) {
          if (self->prefetch_stop.load(std::memory_order_relaxed)) {
            return;
          }
          continue;
        }
        job = self->prefetch_queue.front();
        self->prefetch_queue.pop_front();
        self->prefetch_in_flight.fetch_add(1, std::memory_order_relaxed);
      }
      try {
        ::gufo::core::PrefaultMappedRange(job.ptr, job.bytes);
        self->prefetch_bytes.fetch_add(job.bytes, std::memory_order_relaxed);
      } catch (...) {
        // Best effort: a failed prefault only means the copy faults later.
      }
      self->prefetch_in_flight.fetch_sub(1, std::memory_order_relaxed);
      self->prefetch_cv.notify_all();
    }
  }

  void DrainPrefetch() {
    std::unique_lock<std::mutex> lock(prefetch_mu);
    prefetch_cv.wait(lock, [this] {
      return prefetch_queue.empty() &&
             prefetch_in_flight.load(std::memory_order_relaxed) == 0;
    });
  }

  /// Prefaults the gate/up/down slices of `il`'s predicted experts (the
  /// previous token's routing for that layer).
  void PrefetchLayerExperts(std::uint32_t il) {
    if (!stream_experts || !prefetch_experts || !prev_route_valid ||
        il >= prev_route.size()) {
      return;
    }
    const LingMoeWeights* moe = nullptr;
    if (il < stream_host_weights.layers.size() &&
        !stream_host_weights.layers[il].is_dense) {
      moe = &stream_host_weights.layers[il].moe;
    } else if (il >= stream_host_weights.layers.size() &&
               stream_host_weights.mtp.has_value()) {
      moe = &stream_host_weights.mtp->layer.moe;
    }
    if (moe == nullptr) {
      return;
    }
    for (const std::uint32_t e : prev_route[il]) {
      if (e >= moe->gate_exps.ne[2]) {
        continue;
      }
      EnqueuePrefetch(moe->gate_exps.Row(e, 0),
                      RowBytes(moe->gate_exps.type, moe->gate_exps.ne[0]) *
                          moe->gate_exps.ne[1]);
      EnqueuePrefetch(
          moe->up_exps.Row(e, 0),
          RowBytes(moe->up_exps.type, moe->up_exps.ne[0]) * moe->up_exps.ne[1]);
      EnqueuePrefetch(moe->down_exps.Row(e, 0),
                      RowBytes(moe->down_exps.type, moe->down_exps.ne[0]) *
                          moe->down_exps.ne[1]);
    }
  }

  ~Impl() {
    prefetch_stop.store(true, std::memory_order_relaxed);
    prefetch_cv.notify_all();
    for (auto& worker : prefetch_workers) {
      if (worker.joinable()) {
        worker.join();
      }
    }
    (void)hipDeviceSynchronize();
    for (void* ptr : allocations) {
      (void)hipFree(ptr);
    }
  }

  [[nodiscard]] const float* Row(const LingTensor& t, std::uint64_t slice,
                                 std::uint64_t row) const {
    return static_cast<const float*>(t.Row(slice, row));
  }

  void Gemv(const LingTensor& t, std::uint32_t slice, const float* x,
            std::uint32_t in_dim, std::uint32_t out_dim, float* y) {
    const void* ptr = t.Row(slice, 0);
    ::gufo::hip::LaunchGEMV(ptr, t.type, x, y, out_dim, in_dim);
  }

  static constexpr std::uint32_t kChunk = 512;
  static constexpr std::uint32_t kMaxRecordRows = 64;
  std::uint32_t chunk_capacity = 1;
  float* mla_scores = nullptr;
  float* mla_inv_sum = nullptr;
  std::uint32_t mla_score_stride = 0;

  bool QuantProjectionEligible(const LingTensor& t) const {
    return (t.type == GgmlType::kQ4_K || t.type == GgmlType::kQ6_K) &&
           t.ne[0] % 256 == 0 && t.ne[0] != 0 && t.ne[1] != 0 &&
           quant_experiment != LingQuantExperiment::kExact;
  }

  bool QuantProjectionActive(std::uint32_t rows) const {
    switch (quant_experiment) {
      case LingQuantExperiment::kExact:
        return false;
      case LingQuantExperiment::kWmmaBatched:
        return rows > 1;
      case LingQuantExperiment::kUnifiedQ8:
        return true;
      case LingQuantExperiment::kPhasePrecision:
        return quant_phase == LingForwardPhase::kPrefill;
    }
    return false;
  }

  void EnsureQ8Scratch(std::uint32_t rows, std::uint32_t in_dim) {
    const std::size_t bytes =
        ::gufo::hip::QuantizedActivationBytes(rows, in_dim);
    if (bytes <= q8_scratch_bytes)
      return;
    void* next = AllocDevice(bytes);
    allocations.push_back(next);
    q8_scratch = next;
    q8_scratch_bytes = bytes;
  }

  template<typename Launch>
  double TimedLaunch(Launch&& launch) {
    if (!profile_dispatch) {
      launch();
      return 0.0;
    }
    hipEvent_t start{};
    hipEvent_t stop{};
    (void)hipEventCreate(&start);
    (void)hipEventCreate(&stop);
    (void)hipEventRecord(start);
    launch();
    (void)hipEventRecord(stop);
    (void)hipEventSynchronize(stop);
    float ms = 0.0F;
    (void)hipEventElapsedTime(&ms, start, stop);
    (void)hipEventDestroy(start);
    (void)hipEventDestroy(stop);
    return static_cast<double>(ms);
  }

  void EnsureQuantizedActivation(const float* x, std::uint32_t rows,
                                 std::uint32_t in_dim) {
    if (q8_cache_valid && q8_cache_x == x && q8_cache_rows == rows &&
        q8_cache_dim == in_dim) {
      return;
    }
    EnsureQ8Scratch(rows, in_dim);
    const double ms = TimedLaunch([&] {
      if (rows == 1 &&
          (quant_experiment == LingQuantExperiment::kUnifiedQ8 ||
           quant_experiment == LingQuantExperiment::kPhasePrecision)) {
        hip::LaunchLingQuantizeActivationQ8_1Scalar(x, q8_scratch, in_dim);
      } else {
        ::gufo::hip::LaunchQuantizeActivationQ8_1FromFp32(x, q8_scratch, rows,
                                                          in_dim);
      }
    });
    if (policy_active) {
      ++stats.activation_quant_calls;
      stats.activation_quant_bytes +=
          ::gufo::hip::QuantizedActivationBytes(rows, in_dim);
      stats.activation_quant_ms += ms;
      stats.temporary_q8_scratch_bytes = q8_scratch_bytes;
    }
    q8_cache_x = x;
    q8_cache_rows = rows;
    q8_cache_dim = in_dim;
    q8_cache_valid = true;
  }

  void EnsureFp16Activation(const float* x, std::uint32_t rows,
                            std::uint32_t in_dim) {
    if (fp16_cache_valid && fp16_cache_x == x && fp16_cache_rows == rows &&
        fp16_cache_dim == in_dim) {
      return;
    }
    const std::size_t bytes =
        static_cast<std::size_t>(rows) * in_dim * sizeof(std::uint16_t);
    if (bytes > fp16_scratch_bytes) {
      void* next = AllocDevice(bytes);
      allocations.push_back(next);
      fp16_scratch = next;
      fp16_scratch_bytes = bytes;
    }
    const double ms = TimedLaunch([&] {
      ::gufo::hip::LaunchFloatToFp16(
          x, fp16_scratch, static_cast<std::size_t>(rows) * in_dim, nullptr);
    });
    if (policy_active) {
      ++stats.activation_fp16_cast_calls;
      stats.activation_fp16_cast_bytes += bytes;
      stats.activation_fp16_cast_ms += ms;
      stats.temporary_fp16_scratch_bytes = fp16_scratch_bytes;
    }
    fp16_cache_x = x;
    fp16_cache_rows = rows;
    fp16_cache_dim = in_dim;
    fp16_cache_valid = true;
  }

  unsigned EnsureWidePlan() {
    const unsigned groups = hip::LingExpertPlanGroupsWide(
        chunk_capacity * config.n_expert_used, config.n_expert);
    if (!route_plan_wide)
      AllocU32(&route_plan_wide, groups * hip::kExpertTileWide);
    return groups;
  }

  void EnsureExpertFp16Scratch(unsigned k) {
    const unsigned groups = EnsureWidePlan();
    const std::size_t bytes = hip::LingExpertDownFp16ScratchBytes(groups, k);
    if (expert_fp16_scratch == nullptr || bytes > expert_fp16_scratch_bytes ||
        k != expert_fp16_scratch_k) {
      void* scratch = AllocDevice(bytes);
      allocations.push_back(scratch);
      expert_fp16_scratch = scratch;
      expert_fp16_scratch_bytes = bytes;
      expert_fp16_scratch_groups = groups;
      expert_fp16_scratch_k = k;
    }
  }

  void EnsureExpertWmmaScratch(unsigned k) {
    const unsigned groups = EnsureWidePlan();
    const std::size_t bytes = hip::LingExpertDownWmmaScratchBytes(groups, k);
    if (expert_wmma_scratch == nullptr || bytes > expert_wmma_scratch_bytes ||
        k != expert_wmma_scratch_k) {
      void* scratch = AllocDevice(bytes);
      allocations.push_back(scratch);
      expert_wmma_scratch = scratch;
      expert_wmma_scratch_bytes = bytes;
      expert_wmma_scratch_groups = groups;
      expert_wmma_scratch_k = k;
      const std::size_t q8_bytes =
          static_cast<std::size_t>(groups) * (k / 32) * kLingQ8ActTileBytes;
      expert_wmma_sums =
          reinterpret_cast<float*>(static_cast<char*>(scratch) + q8_bytes);
      stats.temporary_expert_wmma_bytes =
          bytes + static_cast<std::size_t>(groups) * hip::kExpertTileWide *
                      sizeof(unsigned);
    }
  }

  void InvalidateQuantCache() {
    q8_cache_valid = false;
    fp16_cache_valid = false;
  }

  void RecordFallback(const char* reason) {
    ++stats.fallback_ops;
    ++stats.fallback_reasons[reason];
  }

  void CaptureProjection(const LingTensor& t, const float* x,
                         std::uint32_t rows, std::uint32_t layer,
                         LingProjectionClass cls, const char* name) {
    if (projection_capture_max_rows == 0 ||
        std::find(projection_capture_layers.begin(),
                  projection_capture_layers.end(),
                  layer) == projection_capture_layers.end() ||
        !IsDenseProjectionClass(cls)) {
      return;
    }
    const std::string key = std::to_string(layer) + "/" +
                            std::string(LingProjectionClassName(cls)) + "/" +
                            (name != nullptr ? name : "");
    const std::uint32_t invocation = projection_capture_counts[key]++;
    const std::uint32_t captured = std::min(rows, projection_capture_max_rows);
    LingProjectionCapture sample;
    sample.layer = layer;
    sample.cls = cls;
    sample.rows = rows;
    sample.captured_rows = captured;
    sample.k = static_cast<std::uint32_t>(t.ne[0]);
    sample.m = static_cast<std::uint32_t>(t.ne[1]);
    sample.weight_type = static_cast<std::uint32_t>(t.type);
    sample.invocation = invocation;
    sample.name = name != nullptr ? name : "";
    sample.tensor_bytes = t.size_bytes;
    if (captured > 0 && sample.k > 0) {
      sample.inputs.resize(static_cast<std::size_t>(captured) * sample.k);
      CheckHip(hipMemcpy(sample.inputs.data(), x,
                         sample.inputs.size() * sizeof(float),
                         hipMemcpyDeviceToHost),
               "projection capture");
    }
    projection_captures.push_back(std::move(sample));
  }

  void ProjectExact(const LingTensor& t, const float* x, float* y,
                    std::uint32_t rows) {
    if (rows == 1) {
      Gemv(t, 0, x, t.ne[0], t.ne[1], y);
    } else {
      hip::LaunchLingProjection(t, x, y, rows, t.ne[0], t.ne[1]);
    }
  }

  void ProjectPolicy(const LingTensor& t, const float* x, float* y,
                     std::uint32_t rows, std::uint32_t layer,
                     LingProjectionClass cls) {
    const std::uint32_t trunk_layers = config.n_layer;
    if (!IsDenseProjectionClass(cls) ||
        quant_phase != LingForwardPhase::kPrefill ||
        !policy.DenseClassEnabled(cls, layer, trunk_layers)) {
      ProjectExact(t, x, y, rows);
      ++stats.exact_kernel_invocations;
      return;
    }
    ++stats.wmma_eligible_ops;
    const bool eligible_type =
        (t.type == GgmlType::kQ4_K || t.type == GgmlType::kQ6_K) &&
        t.ne[0] % 256 == 0 && t.ne[0] != 0 && t.ne[1] != 0;
    if (!eligible_type) {
      RecordFallback("ineligible_type_or_shape");
      ProjectExact(t, x, y, rows);
      ++stats.exact_kernel_invocations;
      return;
    }
    if (rows < 2) {
      RecordFallback("single_row_prefill");
      ProjectExact(t, x, y, rows);
      ++stats.exact_kernel_invocations;
      return;
    }
    LingPrecisionChoice choice = policy.dense_projections;
    if (choice == LingPrecisionChoice::kSelective) {
      if (rows < policy.selective_min_rows) {
        RecordFallback("rows_below_selective_threshold");
        ProjectExact(t, x, y, rows);
        ++stats.exact_kernel_invocations;
        return;
      }
      // Measured at the real shapes: FP16 WMMA matches or beats INT8 WMMA
      // from 64 rows upward while retaining much lower numerical error.
      choice = LingPrecisionChoice::kWmmaFp16;
    }
    if (choice == LingPrecisionChoice::kWmmaFp16) {
      EnsureFp16Activation(x, rows, t.ne[0]);
      ::gufo::hip::LaunchBatchedQuantGEMMFp16(t.type, t.data, fp16_scratch, y,
                                              rows, t.ne[1], t.ne[0], nullptr);
      ++stats.wmma_fp16_kernel_invocations;
    } else {
      EnsureQuantizedActivation(x, rows, t.ne[0]);
      ::gufo::hip::LaunchBatchedQuantGEMMPreQuantized(
          t.type, t.data, q8_scratch, y, rows, t.ne[1], t.ne[0]);
      ++stats.wmma_int8_kernel_invocations;
    }
    ++stats.wmma_executed_ops;
  }

  void Project(const LingTensor& t, const float* x, float* y,
               std::uint32_t rows, std::uint32_t layer, LingProjectionClass cls,
               const char* name = nullptr) {
    CaptureProjection(t, x, rows, layer, cls, name);
    if (policy_active) {
      ProjectPolicy(t, x, y, rows, layer, cls);
      return;
    }
    const bool quant =
        QuantProjectionEligible(t) && QuantProjectionActive(rows);
    if (rows == 1) {
      if (quant && (quant_experiment == LingQuantExperiment::kUnifiedQ8 ||
                    quant_experiment == LingQuantExperiment::kPhasePrecision)) {
        EnsureQuantizedActivation(x, 1, t.ne[0]);
        hip::LaunchLingQ8ScalarProjection(t, q8_scratch, y, 1, t.ne[0],
                                          t.ne[1]);
        return;
      }
      Gemv(t, 0, x, t.ne[0], t.ne[1], y);
    } else {
      if (quant) {
        EnsureQuantizedActivation(x, rows, t.ne[0]);
        ::gufo::hip::LaunchBatchedQuantGEMMPreQuantized(
            t.type, t.data, q8_scratch, y, rows, t.ne[1], t.ne[0]);
        return;
      }
      hip::LaunchLingProjection(t, x, y, rows, t.ne[0], t.ne[1]);
    }
  }

  void Norm(const float* x, const LingTensor& weight, float* y,
            std::uint32_t rows, std::uint32_t stride) {
    const auto dim = static_cast<std::uint32_t>(weight.ne[0]);
    if (rows == 1) {
      ::gufo::hip::LaunchRMSNorm(x, static_cast<const float*>(weight.data), y,
                                 dim, config.rms_eps);
    } else {
      hip::LaunchLingNorm(x, static_cast<const float*>(weight.data), y, rows,
                          dim, config.rms_eps, stride);
    }
  }

  std::size_t OperandStride(std::uint32_t rows) const {
    return static_cast<std::size_t>(rows) *
           (4ULL * config.KdaInnerSize() + config.n_head);
  }

  void RunKda(std::uint32_t il, const float* x, float* out,
              std::uint32_t rows = 1, float* operands = nullptr,
              std::uint32_t operand_rows = 0) {
    const auto& k = Layer(il).kda;
    const std::uint32_t inner = config.KdaInnerSize();
    const std::uint32_t stride_rows = operand_rows ? operand_rows : rows;
    // Project directly into the rollback record; no extra copy or state
    // rounding.
    float* q = operands ? operands + il * OperandStride(stride_rows) : raw_q;
    float* key = operands ? q + stride_rows * inner : raw_k;
    float* value = operands ? key + stride_rows * inner : raw_v;
    float* f = operands ? value + stride_rows * inner : fraw;
    float* beta = operands ? f + stride_rows * inner : beta_logits;
    bool fused_g = false;
    if (x) {
      bool fused = false;
      if (rows == 1 && quant_experiment == LingQuantExperiment::kExact) {
        hip::LingFusedGemvMatrix fused_matrices[6] = {
            {k.attn_q.data, k.attn_q.type, q, inner},
            {k.attn_k.data, k.attn_k.type, key, inner},
            {k.attn_v.data, k.attn_v.type, value, inner},
            {k.f_a.data, k.f_a.type, f, inner},
            {k.beta.data, k.beta.type, beta, config.n_head},
            {k.g_a.data, k.g_a.type, kda_g, inner},
        };
        const std::uint32_t count = out != nullptr ? 6U : 5U;
        fused = hip::LaunchLingFusedGemv(fused_matrices, count, x,
                                         config.hidden_size);
        fused_g = fused && out != nullptr;
      }
      if (!fused) {
        Project(k.attn_q, x, q, rows, il, LingProjectionClass::kKdaInput,
                "attn_q");
        Project(k.attn_k, x, key, rows, il, LingProjectionClass::kKdaInput,
                "attn_k");
        Project(k.attn_v, x, value, rows, il, LingProjectionClass::kKdaInput,
                "attn_v");
        Project(k.f_a, x, f, rows, il, LingProjectionClass::kKdaInput, "f_a");
        Project(k.beta, x, beta, rows, il, LingProjectionClass::kKdaInput,
                "beta");
      }
    }
    float* hist = conv_state + static_cast<std::size_t>(il) * conv_range;
    hip::LaunchLingConvSiLU(
        q, key, value, static_cast<const float*>(k.conv_q.data),
        static_cast<const float*>(k.conv_k.data),
        static_cast<const float*>(k.conv_v.data), hist, qconv, kconv, vconv,
        inner, config.ssm_conv_kernel, nullptr, rows);
    float* state = ssm_state + static_cast<std::size_t>(il) * config.n_head *
                                   ssm_head_elems;
    hip::LaunchLingKdaRecurrence(
        qconv, kconv, vconv, f, static_cast<const float*>(k.ssm_dt.data),
        static_cast<const float*>(k.ssm_a.data), beta, state, kda_o,
        config.n_head, config.kda_head_dim, config.kda_gate_lower_bound,
        config.rms_eps, nullptr, rows);
    if (!out)
      return;
    if (!fused_g)
      Project(k.g_a, x, kda_g, rows, il, LingProjectionClass::kKdaGate, "g_a");
    hip::LaunchLingNormGateMul(kda_o, static_cast<const float*>(k.o_norm.data),
                               kda_g, kda_act, rows * config.n_head,
                               config.kda_head_dim, config.rms_eps);
    Project(k.attn_output, kda_act, out, rows, il,
            LingProjectionClass::kKdaOutput, "attn_output");
    InvalidateQuantCache();
  }

  void RunMla(std::uint32_t il, const float* x, float* out, std::uint32_t pos,
              std::uint32_t rows = 1) {
    const auto& m = Layer(il).mla;
    const std::uint32_t n_head = config.n_head;
    const std::uint32_t qk_head_dim = config.qk_nope_dim + config.rope_dim;
    const std::uint32_t kv_rank = config.kv_lora_rank;
    const std::uint32_t rope_dim = config.rope_dim;
    const std::uint32_t kv_dim = kv_rank + rope_dim;
    const std::uint32_t v_head = config.v_head_dim;
    const bool reuse_quant = quant_experiment != LingQuantExperiment::kExact;
    float* cache_base =
        kv_state + static_cast<std::size_t>(kv_slot[il]) * max_context * kv_dim;
    auto* k_pe = kv_all + kv_rank;
    if (out == nullptr) {
      // Draft catch-up/repair writes only the new latent KV row: none of the
      // query projections, query RoPE or gate outputs are consumed.
      Project(m.kv_a_mqa, x, kv_all, rows, il, LingProjectionClass::kMlaKv,
              "kv_a_mqa");
      Norm(kv_all, m.kv_a_norm, kv_norm_buf, rows, kv_dim);
      hip::LaunchLingRopeKv(rope_cos, rope_sin, k_pe, config.qk_nope_dim,
                            rope_dim, config.mrope, kv_dim, rows);
      hip::LaunchLingKvWrite(
          cache_base + static_cast<std::size_t>(pos) * kv_dim, kv_norm_buf,
          k_pe, kv_rank, rope_dim, rows);
      InvalidateQuantCache();
      return;
    }
    bool fused_gate = false;
    if (!reuse_quant) {
      bool fused = false;
      if (rows == 1 && config.q_lora_rank == 0) {
        hip::LingFusedGemvMatrix fused_matrices[3] = {
            {m.attn_q.data, m.attn_q.type, q_all, config.MlaQSize()},
            {m.kv_a_mqa.data, m.kv_a_mqa.type, kv_all, kv_dim},
            {m.gate.data, m.gate.type, mla_gate_buf, n_head},
        };
        fused =
            hip::LaunchLingFusedGemv(fused_matrices, 3, x, config.hidden_size);
        fused_gate = fused;
      }
      if (!fused) {
        if (config.q_lora_rank == 0) {
          Project(m.attn_q, x, q_all, rows, il, LingProjectionClass::kMlaQuery,
                  "attn_q");
        } else {
          Project(m.q_a, x, q_a_buf, rows, il, LingProjectionClass::kMlaQuery,
                  "q_a");
          Norm(q_a_buf, m.q_a_norm, q_a_normed, rows, config.q_lora_rank);
          Project(m.q_b, q_a_normed, q_all, rows, il,
                  LingProjectionClass::kMlaQuery, "q_b");
        }
        Project(m.kv_a_mqa, x, kv_all, rows, il, LingProjectionClass::kMlaKv,
                "kv_a_mqa");
      }
    } else if (config.q_lora_rank == 0) {
      Project(m.attn_q, x, q_all, rows, il, LingProjectionClass::kMlaQuery,
              "attn_q");
      Project(m.kv_a_mqa, x, kv_all, rows, il, LingProjectionClass::kMlaKv,
              "kv_a_mqa");
      if (out != nullptr)
        Project(m.gate, x, mla_gate_buf, rows, il,
                LingProjectionClass::kMlaGate, "gate");
    } else {
      // Project matrices sharing x before q_b switches the cache to
      // q_a_normed, so one Q8_1 quantization serves all of them.
      Project(m.q_a, x, q_a_buf, rows, il, LingProjectionClass::kMlaQuery,
              "q_a");
      Project(m.kv_a_mqa, x, kv_all, rows, il, LingProjectionClass::kMlaKv,
              "kv_a_mqa");
      if (out != nullptr)
        Project(m.gate, x, mla_gate_buf, rows, il,
                LingProjectionClass::kMlaGate, "gate");
      Norm(q_a_buf, m.q_a_norm, q_a_normed, rows, config.q_lora_rank);
      Project(m.q_b, q_a_normed, q_all, rows, il,
              LingProjectionClass::kMlaQuery, "q_b");
    }
    Norm(kv_all, m.kv_a_norm, kv_norm_buf, rows, kv_dim);
    hip::LaunchLingRope(rope_cos, rope_sin, q_all, k_pe, n_head, qk_head_dim,
                        config.qk_nope_dim, rope_dim, config.mrope, kv_dim,
                        rows);
    hip::LaunchLingKvWrite(cache_base + static_cast<std::size_t>(pos) * kv_dim,
                           kv_norm_buf, k_pe, kv_rank, rope_dim, rows);
    if (out == nullptr) {
      InvalidateQuantCache();
      return;
    }
    const bool trial_prefill = quant_phase == LingForwardPhase::kPrefill &&
                               il < config.n_layer && rows > 1;
    // At 8K/16K/32K absorbed won at 33 and 128 rows; only pay for
    // expansion from the measured 512-row win. Decide per physical chunk.
    const bool adaptive = trials.mla_expanded && trials.mla_adaptive_absorbed;
    const auto absorbed =
        adaptive ? trials.mla_adaptive_absorbed : trials.mla_prefill;
    const bool expanded =
        trials.mla_expanded && trial_prefill &&
        (!adaptive || rows >= LingPrecisionTrials::kExpandedMinRows);
    if (!expanded)
      hip::LaunchLingHeads(m.k_b, q_all, q_latent, rows, n_head,
                           config.qk_nope_dim, kv_rank, qk_head_dim);
    if (!reuse_quant && !fused_gate)
      Project(m.gate, x, mla_gate_buf, rows, il, LingProjectionClass::kMlaGate,
              "gate");
    // Every query is bounded by its own physical frontier, not the chunk end.
    if (expanded) {
      // Bypass both absorbed projections. Reuse their idle buffers for the
      // expansion workspace and two FP32 softmax scalars per query/head.
      trials.mla_expanded(static_cast<const float*>(m.k_b.data),
                          static_cast<const float*>(m.v_b.data), q_all,
                          cache_base, pos, rows, q_latent, ctx_latent, v_out,
                          kv_slot[il], trials.mla_pack_cache);
      ++stats.trial_mla_expanded_calls;
    } else if (absorbed && trial_prefill) {
      absorbed(q_latent, q_all, cache_base, pos, rows, ctx_latent);
      ++stats.trial_mla_prefill_calls;
    } else if (trials.mla_decode_splits &&
               quant_phase == LingForwardPhase::kTrialDecode &&
               il < config.n_layer) {
      // Verification and rollback must use the same split count at each
      // position as scalar AR, even when a block straddles the crossover.
      // Reuse the existing score buffer, never allocate a context per row.
      for (unsigned first = 0; first < rows;) {
        const auto start = pos + first;
        unsigned splits = trials.mla_decode_splits;
        unsigned count = std::min(rows - first, kMaxRecordRows);
        if (trials.mla_adaptive_decode &&
            start < LingPrecisionTrials::kLongDepth) {
          splits = std::min(splits, LingPrecisionTrials::kShortSplits);
          count = std::min(count, LingPrecisionTrials::kLongDepth - start);
        }
        count =
            std::min(count, std::max(1U, mla_score_stride / (514U * splits)));
        const auto head = static_cast<std::size_t>(first) * n_head;
        if (count == 1) {
          hip::LaunchLingMlaFusedSplitKv(
              q_latent + head * kv_rank, q_all + head * qk_head_dim, cache_base,
              start, ctx_latent + head * kv_rank, mla_scores, splits);
        } else {
          hip::LaunchLingMlaFusedSplitKvRows(
              q_latent + head * kv_rank, q_all + head * qk_head_dim, cache_base,
              start, ctx_latent + head * kv_rank, mla_scores, splits, count);
        }
        ++stats.trial_mla_decode_calls;
        stats.trial_mla_decode_32_calls += splits == 32;
        stats.trial_mla_decode_40_calls += splits == 40;
        stats.trial_mla_decode_64_calls += splits == 64;
        first += count;
      }
    } else if (rows == 1 && pos + 1 >= 64 && mla_scores != nullptr) {
      hip::LaunchLingMlaTwoPhase(q_latent, q_all, cache_base, pos, n_head,
                                 ctx_latent, mla_scores, mla_inv_sum,
                                 mla_score_stride, 32);
    } else {
      hip::LaunchLingMlaAttention(q_latent, q_all, qk_head_dim,
                                  config.qk_nope_dim, rope_dim, cache_base, pos,
                                  kv_rank, n_head, ctx_latent, rows);
    }
    if (!expanded)
      hip::LaunchLingHeads(m.v_b, ctx_latent, v_out, rows, n_head, kv_rank,
                           v_head, kv_rank);
    hip::LaunchLingMlaGateScale(v_out, mla_gate_buf, mla_attn_buf,
                                rows * n_head, v_head);
    Project(m.attn_output, mla_attn_buf, out, rows, il,
            LingProjectionClass::kMlaOutput, "attn_output");
    InvalidateQuantCache();
  }

  void RunDense(std::uint32_t il, const float* x, float* out,
                std::uint32_t rows) {
    const auto& d = Layer(il).dense;
    bool fused = false;
    if (rows == 1 && quant_experiment == LingQuantExperiment::kExact) {
      fused = hip::LaunchLingFusedSwiGluGemv(d.gate, d.up, x, act_buf,
                                             config.hidden_size, config.n_ff,
                                             config.ClampShexp(il));
    }
    if (!fused) {
      Project(d.gate, x, gate_buf, rows, il, LingProjectionClass::kDenseFfn,
              "ffn_gate");
      Project(d.up, x, up_buf, rows, il, LingProjectionClass::kDenseFfn,
              "ffn_up");
      hip::LaunchLingSwiGluClamp(gate_buf, up_buf, act_buf, rows * config.n_ff,
                                 config.ClampShexp(il));
    }
    Project(d.down, act_buf, out, rows, il, LingProjectionClass::kDenseFfn,
            "ffn_down");
    InvalidateQuantCache();
  }

  float* KvRows(std::uint32_t slot, std::uint32_t pos, std::size_t bytes) {
    const std::size_t row = kv_dim * sizeof(float);
    if (slot >= mla_slots || pos >= max_context || bytes == 0 ||
        bytes % row != 0 || bytes / row > max_context - pos) {
      throw std::out_of_range("ling32_air: KV rows out of range");
    }
    return kv_state +
           (static_cast<std::size_t>(slot) * max_context + pos) * kv_dim;
  }

  void RunMoe(std::uint32_t il, const float* x, float* out,
              std::uint32_t rows = 1) {
    const auto& m = Layer(il).moe;
    const std::uint32_t hidden = config.hidden_size;
    Project(m.gate_inp, x, router_logits, rows, il,
            LingProjectionClass::kRouter, "gate_inp");
    hip::LaunchLingMoeRoute(
        router_logits, static_cast<const float*>(m.exp_probs_b.data),
        config.n_expert, config.n_group, config.n_group_used,
        config.n_expert_used, config.expert_weights_scale, route_idx, route_w,
        nullptr, rows);
    if (forced_routes_enabled && il < forced_routes.size() &&
        !forced_routes[il].empty() &&
        quant_phase == LingForwardPhase::kPrefill) {
      const auto& table = forced_routes[il];
      const std::uint32_t routes = config.n_expert_used;
      std::vector<std::uint32_t> indices(static_cast<std::size_t>(rows) *
                                         routes);
      std::vector<float> weights(static_cast<std::size_t>(rows) * routes);
      bool complete = true;
      for (std::uint32_t r = 0; r < rows && complete; ++r) {
        const auto it = table.find(r);
        if (it == table.end() || it->second.size() < routes) {
          complete = false;
          break;
        }
        for (std::uint32_t s = 0; s < routes; ++s) {
          const auto& entry = it->second[s];
          indices[static_cast<std::size_t>(r) * routes + s] = entry.expert;
          weights[static_cast<std::size_t>(r) * routes + s] = entry.weight;
        }
      }
      if (complete) {
        CheckHip(hipMemcpy(route_idx, indices.data(),
                           indices.size() * sizeof(std::uint32_t),
                           hipMemcpyHostToDevice),
                 "forced route indices");
        if (forced_recompute_weights) {
          hip::LaunchLingMoeRouteForcedWeights(
              router_logits, route_idx, config.n_expert, routes,
              config.expert_weights_scale, route_w, nullptr, rows);
        } else {
          CheckHip(
              hipMemcpy(route_w, weights.data(), weights.size() * sizeof(float),
                        hipMemcpyHostToDevice),
              "forced route weights");
        }
      }
    }
    if (capture_routes && chunk_row_start == 0) {
      LingRouteSample sample;
      sample.layer = il;
      sample.rows = rows;
      sample.experts.resize(static_cast<std::size_t>(rows) *
                            config.n_expert_used);
      sample.weights.resize(static_cast<std::size_t>(rows) *
                            config.n_expert_used);
      sample.router_logits.resize(static_cast<std::size_t>(rows) *
                                  config.n_expert);
      CheckHip(hipMemcpy(sample.experts.data(), route_idx,
                         sample.experts.size() * sizeof(std::uint32_t),
                         hipMemcpyDeviceToHost),
               "route capture");
      CheckHip(hipMemcpy(sample.weights.data(), route_w,
                         sample.weights.size() * sizeof(float),
                         hipMemcpyDeviceToHost),
               "route weight capture");
      CheckHip(hipMemcpy(sample.router_logits.data(), router_logits,
                         sample.router_logits.size() * sizeof(float),
                         hipMemcpyDeviceToHost),
               "router logits capture");
      route_samples.push_back(std::move(sample));
    }
    const auto packed = [](const LingTensor& t) {
      return t.type == GgmlType::kQ4_K || t.type == GgmlType::kQ6_K;
    };
    if (!stream_experts && packed(m.gate_exps) && packed(m.up_exps) &&
        packed(m.down_exps)) {
      const auto routes = config.n_expert_used;
      const auto count = rows * routes;
      const bool tiled = rows >= 8 && count <= hip::kMaxRoutes &&
                         config.n_expert <= hip::kMaxPlanExperts;
      const bool trial_gate =
          trials.gate_up_min_hot && tiled &&
          quant_phase == LingForwardPhase::kPrefill && il < config.n_layer &&
          m.gate_exps.type == m.up_exps.type &&
          m.gate_exps.ne == m.up_exps.ne && m.gate_exps.ne[0] == hidden &&
          hidden % 256 == 0 && m.gate_exps.ne[1] == config.n_ff_exp &&
          config.n_ff_exp % 64 == 0 && m.gate_exps.ne[2] == config.n_expert;
      const auto plan_all = [&] {
        hip::PlanLingExperts(route_idx, count, route_plan, config.n_expert,
                             route_plan_scratch);
      };
      if (tiled && !trial_gate)
        plan_all();
      const auto expert = [&](const LingTensor& weights, const float* input,
                              bool shared, float* output) {
        if (tiled) {
          hip::LaunchLingTiledExperts(weights, input, output, route_idx,
                                      route_plan, count, shared ? routes : 1,
                                      config.n_expert);
        } else {
          hip::LaunchLingExpertGemv(weights, input, route_idx, routes, shared,
                                    output, nullptr, rows);
        }
      };
      bool routed_swiglu = false;
      if (trial_gate) {
        // Down's FP32 [rows, routes, hidden] output is dead until Gate/Up
        // finishes on this stream. Borrow it for [rows, hidden] halfs, never
        // the cached FP16 input used by the shared expert projections.
        hip::LaunchLingGroupedGateUpFp16(
            m.gate_exps, m.up_exps, x, act_buf, route_idx, count, routes,
            config.ClampExp(il), trials.gate_up_min_hot, route_plan_wide,
            route_plan, down_buf, route_plan_scratch);
        ++stats.trial_gate_up_calls;
        routed_swiglu = true;
      } else if (tiled && m.gate_exps.type == m.up_exps.type &&
                 (m.gate_exps.type == GgmlType::kQ4_K ||
                  m.gate_exps.type == GgmlType::kQ6_K)) {
        hip::LaunchLingTiledExpertsGateUp(m.gate_exps, m.up_exps, x, act_buf,
                                          route_idx, route_plan, count, routes,
                                          config.ClampExp(il), config.n_expert);
        routed_swiglu = true;
      } else if (!tiled && quant_experiment == LingQuantExperiment::kExact) {
        routed_swiglu = hip::LaunchLingExpertGateUpSwiGlu(
            m.gate_exps, m.up_exps, x, route_idx, routes, config.n_ff_exp,
            hidden, act_buf, config.ClampExp(il), rows);
        if (!routed_swiglu) {
          expert(m.gate_exps, x, true, gate_buf);
          expert(m.up_exps, x, true, up_buf);
        }
      } else {
        expert(m.gate_exps, x, true, gate_buf);
        expert(m.up_exps, x, true, up_buf);
      }
      if (!routed_swiglu) {
        hip::LaunchLingSwiGluClamp(gate_buf, up_buf, act_buf,
                                   rows * routes * config.n_ff_exp,
                                   config.ClampExp(il));
      }
      bool use_wmma_down = false;
      if (policy_active && policy.expert_down != LingPrecisionChoice::kExact &&
          quant_phase == LingForwardPhase::kPrefill &&
          policy.ExpertDownLayerEnabled(il, config.n_layer)) {
        ++stats.wmma_eligible_ops;
        const bool down_type_ok =
            packed(m.down_exps) && m.down_exps.ne[0] % 256 == 0 &&
            m.down_exps.ne[0] != 0 && m.down_exps.ne[1] != 0;
        const bool shape_ok = rows >= 2 && count <= hip::kMaxRoutes &&
                              config.n_expert <= hip::kMaxWideExperts;
        LingPrecisionChoice choice = policy.expert_down;
        const char* fallback_reason = nullptr;
        if (!down_type_ok) {
          fallback_reason = "ineligible_expert_type_or_shape";
        } else if (!shape_ok) {
          fallback_reason = "expert_rows_or_plan_below_wmma";
        } else if (choice == LingPrecisionChoice::kSelective &&
                   rows < policy.expert_selective_min_rows) {
          fallback_reason = "rows_below_selective_threshold";
        }
        const auto plan_down = [&] {
          // A split plan omits cold routes. Only the complete 16-slot plan
          // from an all-hot Gate/Up can also index the Down inputs.
          if (!trial_gate ||
              !hip::CanReuseLingGateUpPlan(m.gate_exps, m.down_exps,
                                           trials.gate_up_min_hot))
            hip::PlanLingExpertsWide(route_idx, count, route_plan_wide,
                                     config.n_expert, route_plan_scratch);
        };
        if (fallback_reason != nullptr) {
          RecordFallback(fallback_reason);
        } else if (choice == LingPrecisionChoice::kWmmaFp16 ||
                   (choice == LingPrecisionChoice::kSelective &&
                    policy.expert_down_selective_fp16)) {
          use_wmma_down = true;
          EnsureExpertFp16Scratch(static_cast<unsigned>(m.down_exps.ne[0]));
          plan_down();
          hip::LaunchLingTiledExpertsDownFp16(
              m.down_exps, act_buf, down_buf, route_idx, route_plan_wide, count,
              expert_fp16_scratch_groups, expert_fp16_scratch, config.n_expert);
          ++stats.wmma_fp16_kernel_invocations;
          ++stats.wmma_executed_ops;
          stats.expert_down_route_count += count;
          stats.expert_down_group_count +=
              hip::LingExpertPlanGroupsWide(count, config.n_expert);
          stats.temporary_expert_wmma_bytes =
              expert_fp16_scratch_bytes +
              static_cast<std::size_t>(expert_fp16_scratch_groups) *
                  hip::kExpertTileWide * sizeof(unsigned);
        } else {
          use_wmma_down = true;
          EnsureExpertWmmaScratch(static_cast<unsigned>(m.down_exps.ne[0]));
          plan_down();
          hip::LaunchLingTiledExpertsDownWmma(
              m.down_exps, act_buf, down_buf, route_idx, route_plan_wide, count,
              expert_wmma_scratch_groups, expert_wmma_scratch, expert_wmma_sums,
              config.n_expert);
          ++stats.wmma_int8_kernel_invocations;
          ++stats.wmma_executed_ops;
          stats.expert_down_route_count += count;
          stats.expert_down_group_count +=
              hip::LingExpertPlanGroupsWide(count, config.n_expert);
          stats.temporary_expert_wmma_bytes =
              expert_wmma_scratch_bytes +
              static_cast<std::size_t>(expert_wmma_scratch_groups) *
                  hip::kExpertTileWide * sizeof(unsigned);
        }
      }
      if (use_wmma_down) {
        // Done by the grouped WMMA path above.
      } else {
        // The trial leaves only cold routes (or nothing) in route_plan.
        // Exact Down always needs a complete narrow plan.
        if (trial_gate)
          plan_all();
        expert(m.down_exps, act_buf, false, down_buf);
        if (policy_active)
          ++stats.exact_kernel_invocations;
      }
      hip::LaunchLingExpertSum(down_buf, route_w, routes, hidden, out, nullptr,
                               rows);
    } else {
      RunSerialExperts(il, x, out);
    }
    bool fused_shared = false;
    if (rows == 1 && quant_experiment == LingQuantExperiment::kExact) {
      fused_shared = hip::LaunchLingFusedSwiGluGemv(
          m.gate_shexp, m.up_shexp, x, act_buf, hidden, config.n_ff_shexp,
          config.ClampShexp(il));
    }
    if (!fused_shared) {
      Project(m.gate_shexp, x, gate_buf, rows, il,
              LingProjectionClass::kSharedExpert, "gate_shexp");
      Project(m.up_shexp, x, up_buf, rows, il,
              LingProjectionClass::kSharedExpert, "up_shexp");
      hip::LaunchLingSwiGluClamp(gate_buf, up_buf, act_buf,
                                 rows * config.n_ff_shexp,
                                 config.ClampShexp(il));
    }
    Project(m.down_shexp, act_buf, down_buf, rows, il,
            LingProjectionClass::kSharedExpert, "down_shexp");
    hip::LaunchLingVaxpy(out, down_buf, 1.0F, rows * hidden);
    InvalidateQuantCache();
  }

  // Streaming needs host indices to stage the selected slices. Other storage
  // formats retain LaunchGEMV's original format-specific dot products.
  void RunSerialExperts(std::uint32_t il, const float* x, float* out) {
    const auto& m = Layer(il).moe;
    const auto hidden = config.hidden_size;
    std::uint32_t host_idx[32];
    float host_w[32];
    CheckHip(hipMemcpy(host_idx, route_idx,
                       config.n_expert_used * sizeof(std::uint32_t),
                       hipMemcpyDeviceToHost),
             "route idx download");
    CheckHip(hipMemcpy(host_w, route_w, config.n_expert_used * sizeof(float),
                       hipMemcpyDeviceToHost),
             "route w download");
    if (stream_experts && il < prev_route.size()) {
      // Record this layer's routing as the next token's prediction.
      prev_route[il].assign(host_idx, host_idx + config.n_expert_used);
      prev_route_valid = true;
    }
    CheckHip(hipMemsetAsync(out, 0, hidden * sizeof(float)), "zero moe out");
    const LingLayerWeights* host_layer = nullptr;
    if (stream_experts) {
      host_layer = il < stream_host_weights.layers.size()
                       ? &stream_host_weights.layers[il]
                       : &stream_host_weights.mtp->layer;
    }
    for (std::uint32_t j = 0; j < config.n_expert_used; ++j) {
      const std::uint32_t e = host_idx[j];
      const float w = host_w[j];
      if (stream_experts) {
        const auto& hm = host_layer->moe;
        const std::size_t gate_bytes =
            RowBytes(hm.gate_exps.type, hm.gate_exps.ne[0]) *
            static_cast<std::size_t>(hm.gate_exps.ne[1]);
        const std::size_t up_bytes =
            RowBytes(hm.up_exps.type, hm.up_exps.ne[0]) *
            static_cast<std::size_t>(hm.up_exps.ne[1]);
        const std::size_t down_bytes =
            RowBytes(hm.down_exps.type, hm.down_exps.ne[0]) *
            static_cast<std::size_t>(hm.down_exps.ne[1]);
        // Prefault the down slice now: its page faults overlap the gate/up
        // copies and the SwiGLU below.
        if (prefetch_experts) {
          EnqueuePrefetch(hm.down_exps.Row(e, 0), down_bytes);
        }
        CheckHip(hipMemcpy(expert_stage_gate, hm.gate_exps.Row(e, 0),
                           gate_bytes, hipMemcpyHostToDevice),
                 "stream gate");
        CheckHip(hipMemcpy(expert_stage_up, hm.up_exps.Row(e, 0), up_bytes,
                           hipMemcpyHostToDevice),
                 "stream up");
        ::gufo::hip::LaunchGEMV(expert_stage_gate, hm.gate_exps.type, x,
                                gate_buf, config.n_ff_exp, hidden);
        ::gufo::hip::LaunchGEMV(expert_stage_up, hm.up_exps.type, x, up_buf,
                                config.n_ff_exp, hidden);
        hip::LaunchLingSwiGluClamp(gate_buf, up_buf, act_buf, config.n_ff_exp,
                                   config.ClampExp(il));
        CheckHip(hipMemcpy(expert_stage_down, hm.down_exps.Row(e, 0),
                           down_bytes, hipMemcpyHostToDevice),
                 "stream down");
        ::gufo::hip::LaunchGEMV(expert_stage_down, hm.down_exps.type, act_buf,
                                down_buf, hidden, config.n_ff_exp);
        hip::LaunchLingVaxpy(out, down_buf, w, hidden);
      } else {
        Gemv(m.gate_exps, e, x, hidden, config.n_ff_exp, gate_buf);
        Gemv(m.up_exps, e, x, hidden, config.n_ff_exp, up_buf);
        hip::LaunchLingSwiGluClamp(gate_buf, up_buf, act_buf, config.n_ff_exp,
                                   config.ClampExp(il));
        Gemv(m.down_exps, e, act_buf, config.n_ff_exp, hidden, down_buf);
        hip::LaunchLingVaxpy(out, down_buf, w, hidden);
      }
    }
  }

  void RunFfn(std::uint32_t il, const float* x, float* out,
              std::uint32_t rows = 1) {
    if (Layer(il).is_dense) {
      RunDense(il, x, out, rows);
    } else {
      RunMoe(il, x, out, rows);
    }
  }

  void UploadRope(std::uint32_t pos_t, std::uint32_t pos_h, std::uint32_t pos_w,
                  std::uint32_t row = 0) {
    const auto table = BuildLingRopeTable(config, pos_t, pos_h, pos_w);
    sessions[current].draft_axis = {pos_t, pos_h, pos_w};
    phase_owner = current;
    const auto phase = row * (config.rope_dim / 2);
    CheckHip(
        hipMemcpyAsync(rope_cos + phase, table.cos.data(),
                       table.cos.size() * sizeof(float), hipMemcpyHostToDevice),
        "rope cos");
    CheckHip(
        hipMemcpyAsync(rope_sin + phase, table.sin.data(),
                       table.sin.size() * sizeof(float), hipMemcpyHostToDevice),
        "rope sin");
  }

  void RunToken(std::uint32_t token, std::uint32_t pos_t, std::uint32_t pos_h,
                std::uint32_t pos_w, std::uint32_t pos,
                const float* host_embedding = nullptr) {
    // Prefetch this token's predicted expert slices (previous token's routing)
    // on the worker pool while the embedding and early layers compute.
    if (stream_experts && prefetch_experts && prev_route_valid) {
      for (std::uint32_t il = 0; il < config.n_layer; ++il) {
        if (!Layer(il).is_dense) {
          PrefetchLayerExperts(il);
        }
      }
    }
    UploadRope(pos_t, pos_h, pos_w);
    Embed(token, host_embedding, hidden);
    RunLayers(pos, 1, true, true);
  }

  void Embed(std::uint32_t token, const float* host_embedding, float* dst) {
    if (host_embedding != nullptr) {
      CheckHip(hipMemcpyAsync(dst, host_embedding,
                              config.hidden_size * sizeof(float),
                              hipMemcpyHostToDevice),
               "image embedding upload");
    } else {
      ::gufo::hip::LaunchEmbeddingLookup(gpu_weights.token_embd.data,
                                         gpu_weights.token_embd.type, token,
                                         dst, config.hidden_size);
    }
  }

  void RunLayers(std::uint32_t pos, std::uint32_t rows, bool all_logits,
                 bool frontier, float* operands = nullptr,
                 std::uint32_t operand_rows = 0) {
    const auto width = config.hidden_size;
    chunk_row_start = pos;
    for (std::uint32_t il = 0; il < config.n_layer; ++il) {
      const auto& l = Layer(il);
      Norm(hidden, l.attn_norm, normed, rows, width);
      if (l.is_kda) {
        RunKda(il, normed, attn_out_buf, rows, operands, operand_rows);
      } else {
        RunMla(il, normed, attn_out_buf, pos, rows);
      }
      hip::LaunchLingVaxpy(hidden, attn_out_buf, 1.0F, rows * width);
      Norm(hidden, l.ffn_norm, normed, rows, width);
      RunFfn(il, normed, ffn_out_buf, rows);
      hip::LaunchLingVaxpy(hidden, ffn_out_buf, 1.0F, rows * width);
      if (!capture_layers.empty() &&
          std::find(capture_layers.begin(), capture_layers.end(), il) !=
              capture_layers.end()) {
        LingLayerActivation sample;
        sample.layer = il;
        sample.rows = rows;
        sample.values.resize(static_cast<std::size_t>(rows) * width);
        CheckHip(hipMemcpy(sample.values.data(), hidden,
                           sample.values.size() * sizeof(float),
                           hipMemcpyDeviceToHost),
                 "layer activation capture");
        layer_captures.push_back(std::move(sample));
      }
    }
    Norm(hidden, gpu_weights.output_norm, target_hidden, rows, width);
    if (all_logits) {
      Project(gpu_weights.output, target_hidden, logits, rows, config.n_layer,
              LingProjectionClass::kLmHead, "output");
    } else if (frontier) {
      Project(gpu_weights.output, target_hidden + (rows - 1) * width, logits, 1,
              config.n_layer, LingProjectionClass::kLmHead, "output");
    }
  }

  void RunMtpRowsKv(std::span<const std::uint32_t> tokens,
                    std::span<const float> hidden_rows, std::uint32_t pos) {
    const auto& mtp = *gpu_weights.mtp;
    const std::uint32_t rows = static_cast<std::uint32_t>(tokens.size());
    const std::uint32_t hidden_n = config.hidden_size;
    if (rows == 0)
      return;
    CheckHip(hipMemcpyAsync(
                 mtp_hidden_rows, hidden_rows.data(),
                 static_cast<std::size_t>(rows) * hidden_n * sizeof(float),
                 hipMemcpyHostToDevice),
             "mtp rows hidden upload");
    for (std::uint32_t i = 0; i < rows; ++i) {
      const std::uint32_t p = pos + i;
      std::uint32_t t = p, h = p, w = p;
      const float* emb = ResolvePromptInput(p, &t, &h, &w);
      float* dst = mtp_embed_rows + static_cast<std::size_t>(i) * hidden_n;
      if (emb != nullptr) {
        CheckHip(hipMemcpyAsync(dst, emb, hidden_n * sizeof(float),
                                hipMemcpyHostToDevice),
                 "mtp row image embedding upload");
      } else {
        ::gufo::hip::LaunchEmbeddingLookup(gpu_weights.token_embd.data,
                                           gpu_weights.token_embd.type,
                                           tokens[i], dst, hidden_n);
      }
      UploadRope(t, h, w, i);
    }
    Norm(mtp_embed_rows, mtp.enorm, mtp_e_rows, rows, hidden_n);
    Norm(mtp_hidden_rows, mtp.hnorm, mtp_h_rows, rows, hidden_n);
    hip::LaunchLingConcat2(mtp_e_rows, mtp_h_rows, mtp_concat_rows, rows,
                           hidden_n);
    InvalidateQuantCache();
    Project(mtp.eh_proj, mtp_concat_rows, mtp_cur_rows, rows, config.n_layer,
            LingProjectionClass::kMtp, "eh_proj");
    InvalidateQuantCache();
    Norm(mtp_cur_rows, mtp.layer.attn_norm, normed, rows, hidden_n);
    RunMla(config.n_layer, normed, nullptr, pos, rows);
  }

  void RunMtp(std::uint32_t token, std::uint32_t pos, const float* hidden,
              bool kv_only) {
    std::uint32_t t = pos, h = pos, w = pos;
    const float* host_embedding = ResolvePromptInput(pos, &t, &h, &w);
    if (phase_owner != current) {
      const auto axis = sessions[current].draft_axis;
      UploadRope(axis.temporal, axis.height, axis.width);
    }
    const auto& mtp = *gpu_weights.mtp;
    const std::uint32_t hidden_n = config.hidden_size;
    if (host_embedding != nullptr) {
      CheckHip(hipMemcpyAsync(embed_buf, host_embedding,
                              hidden_n * sizeof(float), hipMemcpyHostToDevice),
               "mtp image embedding upload");
    } else {
      ::gufo::hip::LaunchEmbeddingLookup(gpu_weights.token_embd.data,
                                         gpu_weights.token_embd.type, token,
                                         embed_buf, hidden_n);
    }
    ::gufo::hip::LaunchRMSNorm(embed_buf,
                               static_cast<const float*>(mtp.enorm.data),
                               mtp_concat, hidden_n, config.rms_eps);
    ::gufo::hip::LaunchRMSNorm(hidden,
                               static_cast<const float*>(mtp.hnorm.data),
                               mtp_concat + hidden_n, hidden_n, config.rms_eps);
    Gemv(mtp.eh_proj, 0, mtp_concat, 2 * hidden_n, hidden_n, mtp_cur);
    ::gufo::hip::LaunchRMSNorm(
        mtp_cur, static_cast<const float*>(mtp.layer.attn_norm.data), normed,
        hidden_n, config.rms_eps);
    RunMla(config.n_layer, normed, kv_only ? nullptr : attn_out_buf, pos);
    if (kv_only)
      return;
    hip::LaunchLingVaxpy(mtp_cur, attn_out_buf, 1.0F, hidden_n);
    ::gufo::hip::LaunchRMSNorm(
        mtp_cur, static_cast<const float*>(mtp.layer.ffn_norm.data), normed,
        hidden_n, config.rms_eps);
    RunFfn(config.n_layer, normed, ffn_out_buf);
    hip::LaunchLingVaxpy(mtp_cur, ffn_out_buf, 1.0F, hidden_n);
    ::gufo::hip::LaunchRMSNorm(
        mtp_cur, static_cast<const float*>(mtp.layer_out_norm.data),
        mtp_next_hidden, hidden_n, config.rms_eps);
    Gemv(gpu_weights.output, 0, mtp_next_hidden, hidden_n, config.vocab_size,
         logits);
  }
};

namespace {

template<class T>
T* DevPtr(std::vector<void*>& allocs, std::size_t count, bool zero = false) {
  void* ptr = AllocDevice(count * sizeof(T));
  allocs.push_back(ptr);
  if (zero) {
    CheckHip(hipMemsetAsync(ptr, 0, count * sizeof(T)), "zero");
  }
  return static_cast<T*>(ptr);
}

}  // namespace

std::unique_ptr<LingGpuModel> LingGpuModel::Load(
    const core::GgufReader& reader, const LingWeights& host_weights,
    std::uint32_t max_context, std::string* error, bool stream_experts,
    bool prefetch_experts, std::uint32_t session_count,
    LingQuantExperiment quant_experiment, std::uint32_t chunk_rows,
    LingPrecisionPolicy precision_policy, bool profile_dispatch,
    LingPrecisionTrials trials) {
  if (session_count == 0) {
    if (error != nullptr) {
      *error = "ling32_air: session count must be at least one";
    }
    return nullptr;
  }
  if (!precision_policy.IsExact() &&
      quant_experiment != LingQuantExperiment::kExact) {
    if (error != nullptr) {
      *error =
          "ling32_air: legacy quant experiment cannot be combined with the "
          "precision policy";
    }
    return nullptr;
  }
  try {
    auto impl = std::make_unique<Impl>();
    impl->config = host_weights.config;
    const auto& shape = impl->config;
    if (trials.gate_up_min_hot > hip::kExpertTile + 1 ||
        trials.mla_decode_splits > LingPrecisionTrials::kMaxSplits ||
        (trials.mla_expanded &&
         (trials.mla_prefill || !trials.mla_expanded_scratch_floats ||
          shape.v_head_dim != 128)) ||
        ((trials.mla_prefill || trials.mla_expanded ||
          trials.mla_decode_splits) &&
         (shape.n_head != 32 || shape.kv_lora_rank != 512 ||
          shape.qk_nope_dim != 128 || shape.rope_dim != 64))) {
      throw std::invalid_argument("unsupported Ling precision trial or shape");
    }
    impl->trials = trials;
    impl->max_context = max_context;
    impl->stream_experts = stream_experts;
    impl->prefetch_experts = prefetch_experts && stream_experts;
    impl->quant_experiment = quant_experiment;
    impl->policy = precision_policy;
    impl->policy_active = !precision_policy.IsExact();
    impl->profile_dispatch = profile_dispatch;
    impl->stream_host_weights = host_weights;
    impl->gpu_weights = host_weights;
    impl->gpu_weights.widened.clear();
    std::vector<std::shared_ptr<const std::vector<float>>> widened_host;
    // Widen Q5_0 and the per-head MLA value/key matrices to F32.
    ForEachTensorMutable(
        impl->gpu_weights, [&](const std::string& name, LingTensor& t) {
          const bool mla_b = name.ends_with(".attn_k_b.weight") ||
                             name.ends_with(".attn_v_b.weight");
          if (t.type != GgmlType::kF32 &&
              (t.type == GgmlType::kQ5_0 || t.type == GgmlType::kF16 ||
               (mla_b && t.type != GgmlType::kF32))) {
            auto widened = WidenToF32(t);
            widened_host.push_back(widened);
            t.data = widened->data();
            t.type = GgmlType::kF32;
            t.size_bytes = widened->size() * sizeof(float);
          }
        });
    // Upload every mapped tensor through the streaming uploader.
    struct Region {
      std::uintptr_t base;
      std::size_t size;
      void* dev;
    };
    std::vector<Region> regions;
    std::string upload_error;
    auto upload = ::gufo::hip::WeightUpload::Create(reader.GetMappedRegions(),
                                                    &upload_error);
    if (!upload) {
      if (error != nullptr) {
        *error = "weight upload: " + upload_error;
      }
      return nullptr;
    }
    bool ok = true;
    for (const auto& tensor : reader.GetTensors()) {
      if (tensor.size_bytes == 0) {
        continue;
      }
      if (stream_experts && IsExpertTensor(tensor.name)) {
        continue;
      }
      void* dev = AllocDevice(tensor.size_bytes);
      impl->allocations.push_back(dev);
      regions.push_back({reinterpret_cast<std::uintptr_t>(tensor.data),
                         tensor.size_bytes, dev});
      if (!upload->CopyMapped(tensor.data, tensor.size_bytes, dev,
                              &upload_error)) {
        ok = false;
        break;
      }
    }
    if (!upload->Finish(&upload_error) || !ok) {
      if (error != nullptr) {
        *error = "weight upload: " + upload_error;
      }
      return nullptr;
    }
    std::sort(regions.begin(), regions.end(),
              [](const Region& a, const Region& b) { return a.base < b.base; });
    // Upload widened tensors separately and register them as regions.
    const auto upload_widened = [&](const auto& list) {
      for (const auto& widened : list) {
        const std::size_t bytes = widened->size() * sizeof(float);
        void* dev = AllocDevice(bytes);
        impl->allocations.push_back(dev);
        CheckHip(hipMemcpy(dev, widened->data(), bytes, hipMemcpyHostToDevice),
                 "widened upload");
        regions.push_back(
            {reinterpret_cast<std::uintptr_t>(widened->data()), bytes, dev});
      }
    };
    upload_widened(host_weights.widened);
    upload_widened(widened_host);
    std::sort(regions.begin(), regions.end(),
              [](const Region& a, const Region& b) { return a.base < b.base; });
    // Keep widened host buffers alive until the copy above completes.
    const auto lookup = [&](const void* host_ptr, std::size_t size) -> void* {
      const auto addr = reinterpret_cast<std::uintptr_t>(host_ptr);
      auto it = std::upper_bound(
          regions.begin(), regions.end(), addr,
          [](std::uintptr_t v, const Region& r) { return v < r.base; });
      if (it == regions.begin()) {
        return nullptr;
      }
      --it;
      if (addr + size > it->base + it->size) {
        return nullptr;
      }
      return static_cast<char*>(it->dev) + (addr - it->base);
    };
    ForEachTensorMutable(
        impl->gpu_weights, [&](const std::string& name, LingTensor& t) {
          if (stream_experts && IsExpertTensor(name)) {
            // Keep the host mapping pointer; RunMoe copies expert slices from
            // stream_host_weights into the staging buffers on demand.
            return;
          }
          void* dev = lookup(t.data, t.size_bytes);
          if (dev == nullptr) {
            throw std::runtime_error("tensor not uploaded: " + name);
          }
          t.data = dev;
        });
    std::uint64_t uploaded = 0;
    ForEachTensor(impl->gpu_weights,
                  [&](const std::string& name, const LingTensor& t) {
                    if (stream_experts && IsExpertTensor(name)) {
                      return;
                    }
                    uploaded += t.size_bytes;
                  });
    for (const auto& widened : widened_host) {
      impl->gpu_weights.widened.push_back(widened);
    }
    for (const auto& widened : host_weights.widened) {
      impl->gpu_weights.widened.push_back(widened);
    }

    const auto& c = impl->config;
    impl->conv_range = 3 * (c.ssm_conv_kernel - 1) * c.KdaInnerSize();
    impl->ssm_head_elems = c.kda_head_dim * c.kda_head_dim;
    impl->kv_dim = c.kv_lora_rank + c.rope_dim;
    impl->kv_slot.assign(c.block_count, -1);
    for (std::uint32_t il = 0; il < c.block_count; ++il) {
      if (c.IsMla(il)) {
        impl->kv_slot[il] = static_cast<std::int32_t>(impl->mla_slots++);
      }
    }
    const std::size_t conv_floats =
        static_cast<std::size_t>(c.block_count) * impl->conv_range;
    const std::size_t ssm_floats = static_cast<std::size_t>(c.block_count) *
                                   c.n_head * impl->ssm_head_elems;
    const std::size_t kv_floats =
        static_cast<std::size_t>(impl->mla_slots) * max_context * impl->kv_dim;
    impl->sessions.resize(session_count);
    for (auto& session : impl->sessions) {
      impl->Alloc(&session.conv_state, conv_floats, true);
      impl->Alloc(&session.ssm_state, ssm_floats, true);
      impl->Alloc(&session.kv_state, kv_floats, true);
      impl->Alloc(&session.conv_state_backup, conv_floats, true);
      impl->Alloc(&session.ssm_state_backup, ssm_floats, true);
    }
    impl->mla_score_stride = max_context;
    // Split-KV partials and exact decode scores are mutually exclusive.
    const std::size_t split_stride = trials.mla_decode_splits * 514U;
    impl->Alloc(&impl->mla_scores,
                std::max<std::size_t>(max_context, split_stride) * c.n_head);
    impl->Alloc(&impl->mla_inv_sum, c.n_head);
    impl->SelectSession(0);
    const std::size_t inner = c.KdaInnerSize();
    const std::size_t q_dim = c.MlaQSize();
    const std::size_t kv_rank = c.kv_lora_rank;
    const std::size_t qk_dim = c.qk_nope_dim + c.rope_dim;
    // Serial expert staging cannot consume a second route list. Keep its
    // original path for streaming and non-resident formats.
    const auto packed = [](const LingTensor& t) {
      return t.type == GgmlType::kQ4_K || t.type == GgmlType::kQ6_K;
    };
    if (!stream_experts &&
        std::ranges::all_of(impl->gpu_weights.layers, [&](const auto& l) {
          return l.is_dense ||
                 (packed(l.moe.gate_exps) && packed(l.moe.up_exps) &&
                  packed(l.moe.down_exps));
        })) {
      const std::uint32_t requested =
          chunk_rows != 0 ? chunk_rows : Impl::kChunk;
      const std::uint32_t route_limit =
          std::max(1U, c.n_expert_used) <= hip::kMaxRoutes
              ? hip::kMaxRoutes / std::max(1U, c.n_expert_used)
              : 1U;
      impl->chunk_capacity = std::min(
          {requested, route_limit, hip::kMaxChunkRows, impl->max_context});
      if (impl->chunk_capacity == 0)
        impl->chunk_capacity = 1;
    }
    const auto scratch = [&](float*& buffer, std::size_t width) {
      impl->Alloc(&buffer, impl->chunk_capacity * width);
    };
    scratch(impl->hidden, c.hidden_size);
    scratch(impl->normed, c.hidden_size);
    scratch(impl->attn_out_buf, c.hidden_size);
    scratch(impl->ffn_out_buf, c.hidden_size);
    impl->Alloc(&impl->embed_buf, c.hidden_size);
    scratch(impl->raw_q, inner);
    scratch(impl->raw_k, inner);
    scratch(impl->raw_v, inner);
    scratch(impl->qconv, inner);
    scratch(impl->kconv, inner);
    scratch(impl->vconv, inner);
    scratch(impl->fraw, inner);
    scratch(impl->beta_logits, c.n_head);
    scratch(impl->kda_o, inner);
    scratch(impl->kda_o_normed, inner);
    scratch(impl->kda_g, inner);
    scratch(impl->kda_act, inner);
    scratch(impl->q_all, q_dim);
    scratch(impl->q_a_buf, std::max<std::uint32_t>(c.q_lora_rank, 1));
    scratch(impl->q_a_normed, std::max<std::uint32_t>(c.q_lora_rank, 1));
    scratch(impl->kv_all, impl->kv_dim);
    scratch(impl->kv_norm_buf, kv_rank);
    std::size_t q_floats = impl->chunk_capacity * c.n_head * kv_rank;
    if (trials.mla_expanded && impl->chunk_capacity > 1)
      q_floats = std::max(q_floats, trials.mla_expanded_scratch_floats);
    impl->Alloc(&impl->q_latent, q_floats);
    scratch(impl->ctx_latent, c.n_head * kv_rank);
    scratch(impl->v_out, c.n_head * c.v_head_dim);
    scratch(impl->mla_gate_buf, c.n_head);
    scratch(impl->mla_attn_buf, c.n_head * c.v_head_dim);
    scratch(impl->rope_cos, std::max<std::uint32_t>(c.rope_dim / 2, 1));
    scratch(impl->rope_sin, std::max<std::uint32_t>(c.rope_dim / 2, 1));
    const std::size_t routes = stream_experts ? 1 : c.n_expert_used;
    const auto ff_width =
        std::max<std::size_t>({c.n_ff, c.n_ff_shexp, routes * c.n_ff_exp});
    scratch(impl->gate_buf, ff_width);
    scratch(impl->up_buf, ff_width);
    scratch(impl->act_buf, ff_width);
    scratch(impl->down_buf, routes * c.hidden_size);
    scratch(impl->router_logits, c.n_expert);
    impl->AllocU32(&impl->route_idx, 32 * impl->chunk_capacity);
    if (impl->chunk_capacity >= 8 && c.n_expert <= hip::kMaxPlanExperts) {
      const unsigned count = impl->chunk_capacity * c.n_expert_used;
      impl->AllocU32(
          &impl->route_plan,
          hip::LingExpertPlanGroups(count, c.n_expert) * hip::kExpertTile);
      if (trials.gate_up_min_hot)
        impl->EnsureWidePlan();
      const auto words = hip::LingExpertPlanScratchWords(count, c.n_expert);
      if (words)
        impl->AllocU32(&impl->route_plan_scratch, words);
    }
    impl->AllocU32(&impl->argmax_buf, impl->chunk_capacity);
    scratch(impl->route_w, 32);
    scratch(impl->logits, c.vocab_size);
    scratch(impl->target_hidden, c.hidden_size);
    impl->Alloc(&impl->mtp_input_hidden, c.hidden_size);
    impl->Alloc(&impl->mtp_concat, 2 * c.hidden_size);
    impl->Alloc(&impl->mtp_cur, c.hidden_size);
    impl->Alloc(&impl->mtp_next_hidden, c.hidden_size);
    scratch(impl->mtp_hidden_rows, c.hidden_size);
    scratch(impl->mtp_embed_rows, c.hidden_size);
    scratch(impl->mtp_e_rows, c.hidden_size);
    scratch(impl->mtp_h_rows, c.hidden_size);
    scratch(impl->mtp_concat_rows, 2 * c.hidden_size);
    scratch(impl->mtp_cur_rows, c.hidden_size);
    if (stream_experts) {
      const auto layer_type =
          impl->gpu_weights.layers[0].is_kda ? GgmlType::kF32 : GgmlType::kF32;
      (void)layer_type;
      // Allocate staging for the largest expert projection slices. The expert
      // tensor types are known from the bound weights; use the first MoE layer.
      const LingMoeWeights* any_moe = nullptr;
      for (const auto& l : impl->gpu_weights.layers) {
        if (!l.is_dense) {
          any_moe = &l.moe;
          break;
        }
      }
      if (any_moe == nullptr && impl->gpu_weights.mtp.has_value()) {
        any_moe = &impl->gpu_weights.mtp->layer.moe;
      }
      if (any_moe == nullptr) {
        throw std::runtime_error("streaming requested without a MoE layer");
      }
      impl->expert_stage_gate_bytes =
          RowBytes(any_moe->gate_exps.type, any_moe->gate_exps.ne[0]) *
          static_cast<std::size_t>(any_moe->gate_exps.ne[1]);
      impl->expert_stage_up_bytes =
          RowBytes(any_moe->up_exps.type, any_moe->up_exps.ne[0]) *
          static_cast<std::size_t>(any_moe->up_exps.ne[1]);
      impl->expert_stage_down_bytes =
          RowBytes(any_moe->down_exps.type, any_moe->down_exps.ne[0]) *
          static_cast<std::size_t>(any_moe->down_exps.ne[1]);
      impl->expert_stage_gate = AllocDevice(impl->expert_stage_gate_bytes);
      impl->expert_stage_up = AllocDevice(impl->expert_stage_up_bytes);
      impl->expert_stage_down = AllocDevice(impl->expert_stage_down_bytes);
      impl->allocations.push_back(impl->expert_stage_gate);
      impl->allocations.push_back(impl->expert_stage_up);
      impl->allocations.push_back(impl->expert_stage_down);
      impl->prev_route.assign(c.block_count,
                              std::vector<std::uint32_t>(c.n_expert_used, 0));
      if (impl->prefetch_experts) {
        constexpr int kPrefetchWorkers = 4;
        impl->prefetch_workers.reserve(kPrefetchWorkers);
        for (int i = 0; i < kPrefetchWorkers; ++i) {
          impl->prefetch_workers.emplace_back(Impl::PrefetchWorker, impl.get());
        }
      }
    }
    (void)qk_dim;

    auto model =
        std::unique_ptr<LingGpuModel>(new LingGpuModel(std::move(impl)));
    model->config_ = host_weights.config;
    model->max_context_ = max_context;
    model->uploaded_bytes_ = uploaded;
    if (error != nullptr) {
      error->clear();
    }
    return model;
  } catch (const std::exception& ex) {
    if (error != nullptr) {
      *error = ex.what();
    }
    return nullptr;
  }
}

LingGpuModel::LingGpuModel(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
LingGpuModel::~LingGpuModel() = default;

std::uint64_t LingGpuModel::PrefetchedBytes() const noexcept {
  return impl_->prefetch_bytes.load(std::memory_order_relaxed);
}

std::uint32_t LingGpuModel::SessionCount() const noexcept {
  return static_cast<std::uint32_t>(impl_->sessions.size());
}

std::size_t LingGpuModel::KdaStateBytes() const noexcept {
  return impl_->ConvBytes() + impl_->SsmBytes();
}

std::size_t LingGpuModel::KvRowBytes() const noexcept {
  return sizeof(float) * impl_->kv_dim;
}

std::size_t LingGpuModel::KvDim() const noexcept {
  return impl_->kv_dim;
}

std::uint32_t LingGpuModel::KvSlotCount() const noexcept {
  return impl_->mla_slots;
}

std::int32_t LingGpuModel::KvSlotForLayer(std::uint32_t il) const noexcept {
  if (il >= impl_->kv_slot.size()) {
    return -1;
  }
  return impl_->kv_slot[il];
}

void LingGpuModel::CopyKdaStateOut(std::uint32_t session, void* host) {
  CopyKdaStateOut(session, 0, {static_cast<std::byte*>(host), KdaStateBytes()});
}

void LingGpuModel::CopyKdaStateIn(std::uint32_t session, const void* host) {
  CopyKdaStateIn(session, 0,
                 {static_cast<const std::byte*>(host), KdaStateBytes()});
}

void LingGpuModel::CopyKdaStateOut(std::uint32_t session, std::size_t offset,
                                   std::span<std::byte> host) {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->CopyKdaPiece(session, offset, host, [](const void* device, auto dst) {
    CheckHip(hipMemcpy(dst.data(), device, dst.size(), hipMemcpyDeviceToHost),
             "kda out");
  });
}

void LingGpuModel::CopyKdaStateIn(std::uint32_t session, std::size_t offset,
                                  std::span<const std::byte> host) {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->CopyKdaPiece(session, offset, host, [](void* device, auto src) {
    CheckHip(hipMemcpy(device, src.data(), src.size(), hipMemcpyHostToDevice),
             "kda in");
  });
  CheckHip(hipDeviceSynchronize(), "kda in sync");
}

void LingGpuModel::CopyKvRowsOut(std::uint32_t session, std::uint32_t slot,
                                 std::uint32_t pos, std::span<std::byte> host) {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->SelectSession(session);
  const float* src = impl_->KvRows(slot, pos, host.size());
  CheckHip(hipMemcpy(host.data(), src, host.size(), hipMemcpyDeviceToHost),
           "kv rows out");
}

void LingGpuModel::CopyKvRowsIn(std::uint32_t session, std::uint32_t slot,
                                std::uint32_t pos,
                                std::span<const std::byte> host) {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->SelectSession(session);
  float* dst = impl_->KvRows(slot, pos, host.size());
  CheckHip(hipMemcpy(dst, host.data(), host.size(), hipMemcpyHostToDevice),
           "kv rows in");
  CheckHip(hipDeviceSynchronize(), "kv rows in sync");
}

void LingGpuModel::DrainPrefetch() {
  impl_->DrainPrefetch();
}

void LingGpuModel::Reset(std::uint32_t session, bool synchronize) {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->SelectSession(session);
  impl_->sessions[session].verification_valid = false;
  auto& state = impl_->sessions[session];
  state.recorded.clear();
  state.replay_ready = false;
  state.draft_axis = {};
  if (impl_->phase_owner == session)
    impl_->phase_owner = std::numeric_limits<std::uint32_t>::max();
  CheckHip(hipMemsetAsync(impl_->conv_state, 0, impl_->ConvBytes()),
           "reset conv");
  CheckHip(hipMemsetAsync(impl_->ssm_state, 0, impl_->SsmBytes()), "reset ssm");
  CheckHip(hipMemsetAsync(impl_->kv_state, 0,
                          sizeof(float) *
                              static_cast<std::size_t>(impl_->mla_slots) *
                              impl_->max_context * impl_->kv_dim),
           "reset kv");
  if (synchronize) {
    CheckHip(hipStreamSynchronize(nullptr), "reset session sync");
  }
}

void LingGpuModel::SaveState(std::uint32_t position, std::uint32_t session) {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->SelectSession(session);
  const auto& c = impl_->config;
  const std::size_t conv_bytes = sizeof(float) *
                                 static_cast<std::size_t>(c.block_count) *
                                 impl_->conv_range;
  const std::size_t ssm_bytes = sizeof(float) *
                                static_cast<std::size_t>(c.block_count) *
                                c.n_head * impl_->ssm_head_elems;
  CheckHip(hipMemcpyAsync(impl_->conv_state_backup, impl_->conv_state,
                          conv_bytes, hipMemcpyDeviceToDevice),
           "save conv state");
  CheckHip(hipMemcpyAsync(impl_->ssm_state_backup, impl_->ssm_state, ssm_bytes,
                          hipMemcpyDeviceToDevice),
           "save ssm state");
  impl_->sessions[session].recorded.clear();
  impl_->sessions[session].replay_ready = false;
  impl_->saved_kv_pos = position;
  impl_->CommitSession();
  CheckHip(hipDeviceSynchronize(), "save state sync");
}

void LingGpuModel::RestoreState(std::uint32_t session,
                                bool retain_tentative_kv) {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->SelectSession(session);
  const auto& c = impl_->config;
  const std::size_t conv_bytes = sizeof(float) *
                                 static_cast<std::size_t>(c.block_count) *
                                 impl_->conv_range;
  const std::size_t ssm_bytes = sizeof(float) *
                                static_cast<std::size_t>(c.block_count) *
                                c.n_head * impl_->ssm_head_elems;
  CheckHip(hipMemcpyAsync(impl_->conv_state, impl_->conv_state_backup,
                          conv_bytes, hipMemcpyDeviceToDevice),
           "restore conv state");
  CheckHip(hipMemcpyAsync(impl_->ssm_state, impl_->ssm_state_backup, ssm_bytes,
                          hipMemcpyDeviceToDevice),
           "restore ssm state");
  // Recorded verification never publishes the rejected suffix. Future queries
  // overwrite their own KV row before reading only through that position.
  if (retain_tentative_kv && !impl_->sessions[session].recorded.empty()) {
    impl_->sessions[session].replay_ready = true;
    return;
  }
  impl_->sessions[session].recorded.clear();
  // Truncate the target MLA KV cache to the saved frontier: positions at and
  // after `saved_kv_pos` were written by the tentative verification pass and
  // must not leak into the committed prefix. The MTP slot (kv_slot[n_layer])
  // is owned by the draft backend and is left untouched.
  const std::uint32_t frontier = impl_->saved_kv_pos;
  for (std::uint32_t il = 0; il < c.n_layer; ++il) {
    if (!c.IsMla(il)) {
      continue;
    }
    const std::int32_t slot = impl_->kv_slot[il];
    const std::size_t offset =
        static_cast<std::size_t>(slot) * impl_->max_context * impl_->kv_dim +
        static_cast<std::size_t>(frontier) * impl_->kv_dim;
    const std::size_t count =
        static_cast<std::size_t>(impl_->max_context - frontier) * impl_->kv_dim;
    CheckHip(hipMemsetAsync(impl_->kv_state + offset, 0, count * sizeof(float)),
             "truncate kv cache");
  }
  CheckHip(hipDeviceSynchronize(), "restore state sync");
}

bool LingGpuModel::CommitRecordedPrefix(std::span<const std::uint32_t> tokens,
                                        std::uint32_t start_pos,
                                        std::uint32_t session) {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->SelectSession(session);
  auto& s = impl_->sessions[session];
  if (!std::exchange(s.replay_ready, false) || tokens.empty() ||
      start_pos != s.saved_kv_pos || tokens.size() > s.recorded.size() ||
      !std::equal(tokens.begin(), tokens.end(), s.recorded.begin()))
    return false;
  const auto rejected = s.recorded.size() - tokens.size();
  s.recorded.clear();
  for (unsigned il = 0; il < impl_->config.n_layer; ++il) {
    if (impl_->Layer(il).is_kda) {
      impl_->RunKda(il, nullptr, nullptr, tokens.size(), s.operands,
                    s.operand_rows);
    } else if (rejected) {
      // Discard only the written suffix, not the unused context capacity.
      const auto bytes = rejected * KvRowBytes();
      auto* suffix =
          impl_->KvRows(impl_->kv_slot[il], start_pos + tokens.size(), bytes);
      CheckHip(hipMemsetAsync(suffix, 0, bytes), "discard rejected KV rows");
    }
  }
  const auto pos = start_pos + static_cast<std::uint32_t>(tokens.size()) - 1;
  std::uint32_t t = pos, h = pos, w = pos;
  impl_->ResolvePromptInput(pos, &t, &h, &w);
  impl_->UploadRope(t, h, w);
  return true;
}

void LingGpuModel::ForwardToken(std::uint32_t token, std::uint32_t pos,
                                std::vector<float>* logits,
                                std::uint32_t session) {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->SelectSession(session);
  impl_->sessions[session].verification_valid = false;
  std::uint32_t pos_t = pos, pos_h = pos, pos_w = pos;
  const float* embedding =
      impl_->ResolvePromptInput(pos, &pos_t, &pos_h, &pos_w);
  impl_->RunToken(token, pos_t, pos_h, pos_w, pos, embedding);
  if (logits != nullptr) {
    logits->resize(impl_->config.vocab_size);
    CheckHip(hipMemcpy(logits->data(), impl_->logits,
                       logits->size() * sizeof(float), hipMemcpyDeviceToHost),
             "logits download");
  } else {
    CheckHip(hipDeviceSynchronize(), "sync");
  }
}

void LingGpuModel::ForwardTokenWithHidden(std::uint32_t token,
                                          std::uint32_t pos,
                                          std::vector<float>* logits,
                                          std::vector<float>* hidden,
                                          std::uint32_t session) {
  const std::lock_guard lock(impl_->exec_mu);
  struct PhaseGuard {
    Impl* impl;
    LingForwardPhase previous;
    ~PhaseGuard() { impl->quant_phase = previous; }
  } phase_guard{impl_.get(), impl_->quant_phase};
  impl_->quant_phase = impl_->trials.mla_decode_splits
                           ? LingForwardPhase::kTrialDecode
                           : LingForwardPhase::kExact;
  impl_->SelectSession(session);
  impl_->sessions[session].verification_valid = false;
  std::uint32_t pos_t = pos, pos_h = pos, pos_w = pos;
  const float* embedding =
      impl_->ResolvePromptInput(pos, &pos_t, &pos_h, &pos_w);
  impl_->RunToken(token, pos_t, pos_h, pos_w, pos, embedding);
  if (logits != nullptr) {
    logits->resize(impl_->config.vocab_size);
    CheckHip(hipMemcpy(logits->data(), impl_->logits,
                       logits->size() * sizeof(float), hipMemcpyDeviceToHost),
             "logits download");
  }
  if (hidden != nullptr) {
    hidden->resize(impl_->config.hidden_size);
    CheckHip(hipMemcpy(hidden->data(), impl_->target_hidden,
                       hidden->size() * sizeof(float), hipMemcpyDeviceToHost),
             "target hidden download");
  } else {
    CheckHip(hipDeviceSynchronize(), "sync");
  }
}

void LingGpuModel::ForwardTokenMrope(std::uint32_t token, std::uint32_t pos_t,
                                     std::uint32_t pos_h, std::uint32_t pos_w,
                                     std::uint32_t pos,
                                     std::vector<float>* logits,
                                     std::vector<float>* hidden,
                                     std::uint32_t session) {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->SelectSession(session);
  impl_->sessions[session].verification_valid = false;
  impl_->RunToken(token, pos_t, pos_h, pos_w, pos,
                  impl_->FindImageEmbedding(pos));
  if (logits != nullptr) {
    logits->resize(impl_->config.vocab_size);
    CheckHip(hipMemcpy(logits->data(), impl_->logits,
                       logits->size() * sizeof(float), hipMemcpyDeviceToHost),
             "logits download");
  }
  if (hidden != nullptr) {
    hidden->resize(impl_->config.hidden_size);
    CheckHip(hipMemcpy(hidden->data(), impl_->target_hidden,
                       hidden->size() * sizeof(float), hipMemcpyDeviceToHost),
             "target hidden download");
  } else if (logits == nullptr) {
    CheckHip(hipDeviceSynchronize(), "sync");
  }
}

void LingGpuModel::MtpForward(std::uint32_t token,
                              std::span<const float> target_hidden,
                              std::uint32_t pos, std::vector<float>* logits,
                              std::vector<float>* hidden_nextn,
                              std::uint32_t session) {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->SelectSession(session);
  impl_->sessions[session].verification_valid = false;
  CheckHip(
      hipMemcpy(impl_->mtp_input_hidden, target_hidden.data(),
                target_hidden.size() * sizeof(float), hipMemcpyHostToDevice),
      "mtp hidden upload");
  impl_->RunMtp(token, pos, impl_->mtp_input_hidden,
                logits == nullptr && hidden_nextn == nullptr);
  if (logits != nullptr) {
    logits->resize(impl_->config.vocab_size);
    CheckHip(hipMemcpy(logits->data(), impl_->logits,
                       logits->size() * sizeof(float), hipMemcpyDeviceToHost),
             "mtp logits download");
  }
  if (hidden_nextn != nullptr) {
    hidden_nextn->resize(impl_->config.hidden_size);
    CheckHip(
        hipMemcpy(hidden_nextn->data(), impl_->mtp_next_hidden,
                  hidden_nextn->size() * sizeof(float), hipMemcpyDeviceToHost),
        "mtp hidden download");
  } else {
    CheckHip(hipDeviceSynchronize(), "sync");
  }
}

void LingGpuModel::MtpGreedy(std::uint32_t token, std::span<const float> hidden,
                             std::uint32_t pos, std::span<std::uint32_t> drafts,
                             std::uint32_t session) {
  if (drafts.empty())
    return;
  const std::lock_guard lock(impl_->exec_mu);
  impl_->SelectSession(session);
  if (!impl_->gpu_weights.mtp || token >= impl_->config.vocab_size ||
      hidden.size() != impl_->config.hidden_size || pos >= impl_->max_context ||
      drafts.size() > impl_->max_context - pos)
    throw std::invalid_argument("invalid Ling MTP draft span");
  impl_->sessions[session].verification_valid = false;
  CheckHip(hipMemcpy(impl_->mtp_input_hidden, hidden.data(),
                     hidden.size_bytes(), hipMemcpyHostToDevice),
           "draft hidden upload");
  // The next row consumes the preceding normalized hidden before overwriting
  // it on the same stream. Only the next embedding index is needed on host.
  const float* input = impl_->mtp_input_hidden;
  for (auto& next : drafts) {
    impl_->RunMtp(token, pos++, input, false);
    hip::LaunchLingArgmax(impl_->logits, 1, impl_->config.vocab_size,
                          impl_->argmax_buf);
    CheckHip(hipMemcpy(&next, impl_->argmax_buf, sizeof(next),
                       hipMemcpyDeviceToHost),
             "draft argmax download");
    token = next;
    input = impl_->mtp_next_hidden;
  }
}

void LingGpuModel::MtpForwardRowsKv(std::span<const std::uint32_t> tokens,
                                    std::span<const float> target_hidden_rows,
                                    std::uint32_t start_pos,
                                    std::uint32_t session) {
  const std::lock_guard lock(impl_->exec_mu);
  struct PhaseGuard {
    Impl* impl;
    LingForwardPhase previous;
    ~PhaseGuard() { impl->quant_phase = previous; }
  } phase_guard{impl_.get(), impl_->quant_phase};
  impl_->quant_phase = LingForwardPhase::kExact;
  impl_->SelectSession(session);
  impl_->sessions[session].verification_valid = false;
  const auto& c = impl_->config;
  if (tokens.empty()) {
    return;
  }
  if (target_hidden_rows.size() !=
          tokens.size() * static_cast<std::size_t>(c.hidden_size) ||
      start_pos > impl_->max_context ||
      tokens.size() > impl_->max_context - start_pos ||
      std::ranges::any_of(tokens, [&](auto t) { return t >= c.vocab_size; })) {
    throw std::out_of_range(
        "ling32_air: MTP row catch-up outside context or vocabulary");
  }
  if (tokens.size() > impl_->chunk_capacity) {
    // Bounded fallback for streaming/one-row scratch modes.
    const std::size_t width = c.hidden_size;
    for (std::size_t row = 0; row < tokens.size(); ++row) {
      CheckHip(hipMemcpy(impl_->mtp_input_hidden,
                         target_hidden_rows.data() + row * width,
                         width * sizeof(float), hipMemcpyHostToDevice),
               "mtp fallback hidden upload");
      const std::uint32_t pos = start_pos + static_cast<std::uint32_t>(row);
      impl_->RunMtp(tokens[row], pos, impl_->mtp_input_hidden,
                    /*kv_only=*/true);
    }
    return;
  }
  impl_->RunMtpRowsKv(tokens, target_hidden_rows, start_pos);
}

LingPromptAxis LingGpuModel::DraftAxis(std::uint32_t session) {
  const std::lock_guard lock(impl_->exec_mu);
  return impl_->sessions.at(session).draft_axis;
}

void LingGpuModel::RestoreDraftAxis(std::uint32_t session,
                                    LingPromptAxis axis) {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->SelectSession(session);
  impl_->UploadRope(axis.temporal, axis.height, axis.width);
  CheckHip(hipStreamSynchronize(nullptr), "restore draft axis sync");
}

void LingGpuModel::ResetMtp(std::uint32_t session) {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->SelectSession(session);
  const std::int32_t slot = impl_->kv_slot[impl_->config.n_layer];
  const std::size_t offset =
      static_cast<std::size_t>(slot) * impl_->max_context * impl_->kv_dim;
  CheckHip(hipMemsetAsync(impl_->kv_state + offset, 0,
                          impl_->max_context * impl_->kv_dim * sizeof(float)),
           "reset mtp kv");
}

void LingGpuModel::ForwardPrompt(std::span<const std::uint32_t> tokens,
                                 std::uint32_t start_pos,
                                 std::vector<float>* all_logits,
                                 std::uint32_t session) {
  ForwardRows(tokens, start_pos, all_logits, nullptr, all_logits != nullptr,
              session, /*record=*/false, /*argmax=*/nullptr,
              LingForwardPhase::kPrefill);
}

void LingGpuModel::ForwardRows(std::span<const std::uint32_t> tokens,
                               std::uint32_t start_pos,
                               std::vector<float>* logits,
                               std::vector<float>* hidden, bool all_logits,
                               std::uint32_t session, bool record,
                               std::vector<std::uint32_t>* argmax,
                               LingForwardPhase phase) {
  if (argmax != nullptr && !tokens.empty() &&
      tokens.size() > impl_->chunk_capacity) {
    // Multi-chunk verification fallback: host argmax over the full logits.
    std::vector<float> all;
    ForwardRows(tokens, start_pos, &all, hidden, /*all_logits=*/true, session,
                record, nullptr, phase);
    const std::size_t vocab = impl_->config.vocab_size;
    argmax->resize(tokens.size());
    for (std::size_t row = 0; row < tokens.size(); ++row) {
      const float* values = all.data() + row * vocab;
      std::uint32_t best = 0;
      for (std::uint32_t i = 1; i < vocab; ++i) {
        if (values[i] > values[best]) {
          best = i;
        }
      }
      (*argmax)[row] = best;
    }
    if (logits != nullptr) {
      if (all_logits) {
        *logits = std::move(all);
      } else {
        logits->assign(all.end() - static_cast<std::ptrdiff_t>(vocab),
                       all.end());
      }
    }
    return;
  }
  const std::lock_guard lock(impl_->exec_mu);
  struct PhaseGuard {
    Impl* impl;
    LingForwardPhase previous;
    ~PhaseGuard() { impl->quant_phase = previous; }
  } phase_guard{impl_.get(), impl_->quant_phase};
  // The verifier uses kAuto for batched candidates and committed-prefix
  // replay. Prompt and draft calls supply their own explicit phases.
  impl_->quant_phase =
      phase == LingForwardPhase::kAuto && impl_->trials.mla_decode_splits
          ? LingForwardPhase::kTrialDecode
          : phase;
  impl_->SelectSession(session);
  impl_->sessions[session].verification_valid = false;
  const auto& c = impl_->config;
  if (start_pos > impl_->max_context ||
      tokens.size() > impl_->max_context - start_pos ||
      std::ranges::any_of(tokens, [&](auto t) { return t >= c.vocab_size; })) {
    throw std::out_of_range("Ling prompt rows outside context or vocabulary");
  }
  auto& state = impl_->sessions[session];
  state.recorded.clear();
  state.replay_ready = false;
  const bool single_chunk = argmax != nullptr && !tokens.empty() &&
                            tokens.size() <= impl_->chunk_capacity;
  record = record && !tokens.empty() && tokens.size() <= Impl::kMaxRecordRows &&
           tokens.size() <= impl_->chunk_capacity &&
           start_pos == state.saved_kv_pos;
  if (record && state.operand_rows < tokens.size()) {
    const std::uint32_t capacity =
        tokens.size() <= 5 ? 5 : Impl::kMaxRecordRows;
    if (state.operand_rows < capacity) {
      impl_->Alloc(&state.operands, c.n_layer * impl_->OperandStride(capacity));
      state.operand_rows = capacity;
    }
  }
  const std::size_t vocab = c.vocab_size, width = c.hidden_size;
  const bool compute_all_logits = all_logits || argmax != nullptr;
  if (logits)
    logits->resize((all_logits ? tokens.size() : !tokens.empty()) * vocab);
  if (hidden)
    hidden->resize(tokens.size() * width);
  if (argmax) {
    argmax->clear();
    argmax->reserve(tokens.size());
  }
  for (std::size_t offset = 0; offset < tokens.size();) {
    const auto rows = static_cast<std::uint32_t>(
        std::min<std::size_t>(impl_->chunk_capacity, tokens.size() - offset));
    const auto start = start_pos + static_cast<std::uint32_t>(offset);
    const bool last = offset + rows == tokens.size();
    for (std::uint32_t i = 0; i < rows; ++i) {
      const auto pos = start + i;
      std::uint32_t t = pos, h = pos, w = pos;
      const auto* embedding = impl_->ResolvePromptInput(pos, &t, &h, &w);
      if (rows == 1 && !record && argmax == nullptr) {
        impl_->RunToken(tokens[offset], t, h, w, pos, embedding);
      } else {
        impl_->UploadRope(t, h, w, i);
        impl_->Embed(tokens[offset + i], embedding, impl_->hidden + i * width);
      }
    }
    if (rows > 1 || record || argmax != nullptr)
      impl_->RunLayers(start, rows, compute_all_logits, last,
                       record ? state.operands : nullptr,
                       record ? state.operand_rows : 0);
    if (argmax != nullptr) {
      if (single_chunk) {
        // Preserve the verification rows in this session's own device buffer:
        // the shared layer scratch is reused by other sessions between the
        // verification call and a later commit.
        if (state.verification_capacity < rows) {
          impl_->Alloc(&state.verification_logits,
                       static_cast<std::size_t>(rows) * c.vocab_size);
          state.verification_capacity = rows;
        }
        CheckHip(hipMemcpyAsync(state.verification_logits, impl_->logits,
                                static_cast<std::size_t>(rows) * c.vocab_size *
                                    sizeof(float),
                                hipMemcpyDeviceToDevice),
                 "retain verification logits");
      }
      hip::LaunchLingArgmax(
          single_chunk ? state.verification_logits : impl_->logits, rows,
          c.vocab_size, impl_->argmax_buf);
      const std::size_t base = argmax->size();
      argmax->resize(base + rows);
      CheckHip(hipMemcpy(argmax->data() + base, impl_->argmax_buf,
                         rows * sizeof(std::uint32_t), hipMemcpyDeviceToHost),
               "argmax download");
    }
    if (logits && (all_logits || last)) {
      const std::size_t source_row =
          all_logits ? 0 : (compute_all_logits && rows > 1 ? rows - 1 : 0);
      CheckHip(hipMemcpy(logits->data() + (all_logits ? offset * vocab : 0),
                         impl_->logits + source_row * vocab,
                         (all_logits ? rows : 1) * vocab * sizeof(float),
                         hipMemcpyDeviceToHost),
               "logits download");
    }
    if (hidden) {
      CheckHip(hipMemcpy(hidden->data() + offset * width, impl_->target_hidden,
                         rows * width * sizeof(float), hipMemcpyDeviceToHost),
               "hidden download");
    }
    if (last && rows > 1) {
      // Preserve scalar frontier scratch used by CopyLast* and the draft.
      const auto retain = [&](float* data, std::size_t stride) {
        CheckHip(
            hipMemcpyAsync(data, data + (rows - 1) * stride,
                           stride * sizeof(float), hipMemcpyDeviceToDevice),
            "retain frontier");
      };
      retain(impl_->target_hidden, width);
      if (all_logits && argmax == nullptr)
        retain(impl_->logits, vocab);
      retain(impl_->rope_cos, c.rope_dim / 2);
      retain(impl_->rope_sin, c.rope_dim / 2);
    }
    offset += rows;
  }
  if (record)
    state.recorded.assign(tokens.begin(), tokens.end());
  if (single_chunk) {
    state.verification_rows = static_cast<std::uint32_t>(tokens.size());
    state.verification_valid = true;
  }
}

void LingGpuModel::SetSessionPromptInputs(
    std::uint32_t session, std::span<const LingPromptAxis> axes,
    std::int32_t tail_delta, std::span<const LingImageEmbeddingInput> images) {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->SelectSession(session);
  auto& state = impl_->sessions[session];
  const auto hidden = impl_->config.hidden_size;
  if (axes.size() > impl_->max_context) {
    throw std::out_of_range("ling32_air: prompt axes exceed context");
  }
  for (const auto& image : images) {
    if (image.embedding.size() != hidden) {
      throw std::invalid_argument("ling32_air: image embedding width mismatch");
    }
    if (image.position >= impl_->max_context) {
      throw std::out_of_range("ling32_air: image position out of range");
    }
  }
  state.prompt_axes.assign(axes.begin(), axes.end());
  state.tail_delta = tail_delta;
  state.image_embeddings.clear();
  for (const auto& image : images) {
    state.image_embeddings.emplace(
        image.position,
        std::vector<float>(image.embedding.begin(), image.embedding.end()));
  }
}

void LingGpuModel::CopyLastLogits(std::uint32_t session,
                                  std::vector<float>* logits) {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->SelectSession(session);
  const auto& state = impl_->sessions[session];
  logits->resize(impl_->config.vocab_size);
  if (state.verification_valid && state.verification_rows > 0) {
    const std::size_t row = state.verification_rows - 1;
    CheckHip(hipMemcpy(logits->data(),
                       state.verification_logits + row * logits->size(),
                       logits->size() * sizeof(float), hipMemcpyDeviceToHost),
             "last verification logits download");
    return;
  }
  CheckHip(hipMemcpy(logits->data(), impl_->logits,
                     logits->size() * sizeof(float), hipMemcpyDeviceToHost),
           "last logits download");
}

std::uint32_t LingGpuModel::MaxChunkRows() const noexcept {
  return impl_->chunk_capacity;
}

void LingGpuModel::CopyVerificationLogitsRow(std::uint32_t row,
                                             std::vector<float>* logits,
                                             std::uint32_t session) {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->SelectSession(session);
  const auto& state = impl_->sessions[session];
  if (!state.verification_valid || row >= state.verification_rows) {
    throw std::out_of_range("ling32_air: verification logits row out of range");
  }
  logits->resize(impl_->config.vocab_size);
  CheckHip(hipMemcpy(logits->data(),
                     state.verification_logits + row * logits->size(),
                     logits->size() * sizeof(float), hipMemcpyDeviceToHost),
           "verification logits download");
}

void LingGpuModel::CopyLastHidden(std::uint32_t session,
                                  std::vector<float>* hidden) {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->SelectSession(session);
  hidden->resize(impl_->config.hidden_size);
  CheckHip(hipMemcpy(hidden->data(), impl_->target_hidden,
                     hidden->size() * sizeof(float), hipMemcpyDeviceToHost),
           "last hidden download");
}

void LingGpuModel::SetRouteCapture(bool enabled) {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->capture_routes = enabled;
  impl_->route_samples.clear();
}

std::vector<LingRouteSample> LingGpuModel::TakeRouteSamples() {
  const std::lock_guard lock(impl_->exec_mu);
  return std::move(impl_->route_samples);
}

void LingGpuModel::SetLayerCapture(std::span<const std::uint32_t> layers) {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->capture_layers.assign(layers.begin(), layers.end());
  impl_->layer_captures.clear();
}

std::vector<LingLayerActivation> LingGpuModel::TakeLayerCaptures() {
  const std::lock_guard lock(impl_->exec_mu);
  return std::move(impl_->layer_captures);
}

void LingGpuModel::SetProjectionCapture(std::span<const std::uint32_t> layers,
                                        std::uint32_t max_rows) {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->projection_capture_layers.assign(layers.begin(), layers.end());
  impl_->projection_capture_max_rows = max_rows;
  impl_->projection_captures.clear();
  impl_->projection_capture_counts.clear();
}

std::vector<LingProjectionCapture> LingGpuModel::TakeProjectionCaptures() {
  const std::lock_guard lock(impl_->exec_mu);
  return std::move(impl_->projection_captures);
}

void LingGpuModel::SetForcedRoutes(std::span<const LingForcedRoute> routes,
                                   bool recompute_weights) {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->forced_routes.assign(impl_->config.n_layer, {});
  impl_->forced_recompute_weights = recompute_weights;
  impl_->forced_routes_enabled = !routes.empty();
  for (const auto& route : routes) {
    if (route.layer >= impl_->config.n_layer) {
      continue;
    }
    impl_->forced_routes[route.layer][route.row].push_back(route);
  }
  for (auto& layer : impl_->forced_routes) {
    for (auto& [row, entries] : layer) {
      std::sort(entries.begin(), entries.end(),
                [](const LingForcedRoute& a, const LingForcedRoute& b) {
                  return a.slot < b.slot;
                });
    }
  }
}

void LingGpuModel::ClearForcedRoutes() {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->forced_routes_enabled = false;
  impl_->forced_routes.clear();
}

LingPrecisionPolicy LingGpuModel::PrecisionPolicy() const noexcept {
  return impl_->policy;
}

LingDispatchStats LingGpuModel::GetDispatchStats() const {
  auto* impl = const_cast<Impl*>(impl_.get());
  const std::lock_guard lock(impl->exec_mu);
  return impl->stats;
}

void LingGpuModel::ResetDispatchStats() {
  const std::lock_guard lock(impl_->exec_mu);
  impl_->stats = {};
}

void LingGpuModel::DebugAttentionLayer(std::uint32_t layer,
                                       std::span<const float> x,
                                       std::vector<float>* out) {
  const auto& c = impl_->config;
  const std::size_t hidden = c.hidden_size;
  const auto& l = impl_->gpu_weights.layers[layer];
  CheckHip(hipMemcpy(impl_->hidden, x.data(), hidden * sizeof(float),
                     hipMemcpyHostToDevice),
           "debug x");
  // Reset this layer's attention state only.
  if (l.is_kda) {
    const std::size_t range = impl_->conv_range;
    CheckHip(hipMemsetAsync(
                 impl_->conv_state + static_cast<std::size_t>(layer) * range, 0,
                 range * sizeof(float)),
             "reset conv layer");
    CheckHip(
        hipMemsetAsync(impl_->ssm_state + static_cast<std::size_t>(layer) *
                                              c.n_head * impl_->ssm_head_elems,
                       0,
                       static_cast<std::size_t>(c.n_head) *
                           impl_->ssm_head_elems * sizeof(float)),
        "reset ssm layer");
  } else {
    const std::int32_t slot = impl_->kv_slot[layer];
    CheckHip(
        hipMemsetAsync(impl_->kv_state + static_cast<std::size_t>(slot) *
                                             impl_->max_context * impl_->kv_dim,
                       0, impl_->kv_dim * sizeof(float)),
        "reset kv layer");
  }
  ::gufo::hip::LaunchRMSNorm(impl_->hidden,
                             static_cast<const float*>(l.attn_norm.data),
                             impl_->normed, c.hidden_size, c.rms_eps);
  if (l.is_kda) {
    impl_->RunKda(layer, impl_->normed, impl_->attn_out_buf);
  } else {
    impl_->RunMla(layer, impl_->normed, impl_->attn_out_buf, 0);
  }
  out->resize(hidden);
  CheckHip(hipMemcpy(out->data(), impl_->attn_out_buf, hidden * sizeof(float),
                     hipMemcpyDeviceToHost),
           "debug attn out");
}

void LingGpuModel::DebugFfnLayer(std::uint32_t layer, std::span<const float> x,
                                 std::vector<float>* out) {
  const auto& c = impl_->config;
  const std::size_t hidden = c.hidden_size;
  const auto& l = impl_->gpu_weights.layers[layer];
  CheckHip(hipMemcpy(impl_->hidden, x.data(), hidden * sizeof(float),
                     hipMemcpyHostToDevice),
           "debug x");
  ::gufo::hip::LaunchRMSNorm(impl_->hidden,
                             static_cast<const float*>(l.ffn_norm.data),
                             impl_->normed, c.hidden_size, c.rms_eps);
  impl_->RunFfn(layer, impl_->normed, impl_->ffn_out_buf);
  out->resize(hidden);
  CheckHip(hipMemcpy(out->data(), impl_->ffn_out_buf, hidden * sizeof(float),
                     hipMemcpyDeviceToHost),
           "debug ffn out");
}

}  // namespace gufo::models::ling32_air
#endif
