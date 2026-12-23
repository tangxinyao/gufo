#pragma once

#include <cstdint>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/models/ling32_air/ling_tensor.hpp"

namespace gufo::models::ling32_air::hip {

/// Conv kernel-4 + SiLU for the three KDA projections, updating the shared
/// F32 history [3][d_conv-1][inner]. Weight layout is [channel][k].
/// Token-major: raw_* and *_out are [batch][inner]; history is shared. For
/// batch > 1 the tokens replay sequentially inside one kernel so the shared
/// history stays bit-exact with per-token launches.
void LaunchLingConvSiLU(const float* raw_q, const float* raw_k,
                        const float* raw_v, const float* conv_q,
                        const float* conv_k, const float* conv_v,
                        float* history, float* q_out, float* k_out,
                        float* v_out, std::uint32_t inner, std::uint32_t d_conv,
                        hipStream_t stream = nullptr, std::uint32_t batch = 1);

/// KDA recurrence with a per-channel decay gate: L2-normalizes q/k, computes
/// gate/beta, updates the transposed F32 state and writes the scaled readout.
/// Token-major: q/k/v/f_raw/out are [batch][n_head][head_dim], beta_logits
/// [batch][n_head]. State, dt [n_head][head_dim] and ssm_a are shared.
/// batch > 1 runs the tokens as a sequential time loop over the shared state.
void LaunchLingKdaRecurrence(const float* q, const float* k, const float* v,
                             const float* f_raw, const float* dt,
                             const float* ssm_a, const float* beta_logits,
                             float* state, float* out, std::uint32_t n_head,
                             std::uint32_t head_dim, float gate_lower_bound,
                             float eps, hipStream_t stream = nullptr,
                             std::uint32_t batch = 1);

/// out = o * sigmoid(g_proj), elementwise.
void LaunchLingGateMul(const float* o, const float* gate, float* out,
                       std::uint32_t n, hipStream_t stream = nullptr);

/// Per-head RMSNorm followed by head-wise sigmoid gate (out =
/// (x*inv_rms*w)*sigmoid(gate)). Matches LaunchPerHeadRMSNorm +
/// LaunchLingGateMul arithmetic.
void LaunchLingNormGateMul(const float* x, const float* weight,
                           const float* gate, float* out, std::uint32_t heads,
                           std::uint32_t head_dim, float eps,
                           hipStream_t stream = nullptr);

/// Applies M-RoPE/YaRN (or plain RoPE when mrope=false) in place to the q_pe
/// slice of every head of q_all and to k_pe, from a host-built cos/sin table.
void LaunchLingRope(const float* cos, const float* sin, float* q_all,
                    float* k_pe, std::uint32_t n_head,
                    std::uint32_t qk_head_dim, std::uint32_t qk_nope_dim,
                    std::uint32_t rope_dim, bool mrope, std::uint32_t kv_dim,
                    std::uint32_t rows, hipStream_t stream = nullptr);

/// Rotates only the k_pe slice of each KV row (no query tensors consumed).
void LaunchLingRopeKv(const float* cos, const float* sin, float* k_pe,
                      std::uint32_t qk_nope_dim, std::uint32_t rope_dim,
                      bool mrope, std::uint32_t kv_dim, std::uint32_t rows,
                      hipStream_t stream = nullptr);

/// Writes [kv_norm | k_pe] into consecutive rows of the F32 MLA KV cache.
void LaunchLingKvWrite(float* cache_row, const float* kv_norm,
                       const float* k_pe, std::uint32_t kv_rank,
                       std::uint32_t rope_dim, std::uint32_t rows,
                       hipStream_t stream = nullptr);

/// Causal attention over the latent KV cache for consecutive queries.
/// q_latent is [n_head][kv_rank]; q_pe_all holds the 64-wide rotated q rope
/// slice at head*head_stride + rope_offset. Writes ctx_out [n_head][kv_rank].
void LaunchLingMlaAttention(const float* q_latent, const float* q_pe_all,
                            std::uint32_t qk_head_dim,
                            std::uint32_t qk_nope_dim, std::uint32_t rope_dim,
                            const float* kv_cache, std::uint32_t pos,
                            std::uint32_t kv_rank, std::uint32_t n_head,
                            float* ctx_out, std::uint32_t rows,
                            hipStream_t stream = nullptr);

/// Kernel selection probe for the MLA microbenchmark. `variant` 0 is the
/// phase-2 dispatch; 1..8 select head-grouped configurations.
void LaunchLingMlaAttentionVariant(const float* q_latent, const float* q_pe_all,
                                   std::uint32_t qk_head_dim,
                                   std::uint32_t qk_nope_dim,
                                   std::uint32_t rope_dim,
                                   const float* kv_cache, std::uint32_t pos,
                                   std::uint32_t kv_rank, std::uint32_t n_head,
                                   float* ctx_out, std::uint32_t rows,
                                   int variant, hipStream_t stream = nullptr);

/// Single-row exact MLA attention split into three deterministic kernels:
/// parallel exact scores, sequential factor/softmax pass (bit-identical to
/// the scalar online-softmax factors), and dimension-parallel value
/// accumulation. `scores` is [n_head][score_stride] float scratch (scores are
/// overwritten in place by the encoded per-key factor); `inv_sum` is
/// [n_head]. `value_heads` selects 32 or 16 heads per value block.
void LaunchLingMlaTwoPhase(const float* q_latent, const float* q_pe_all,
                           const float* cache, std::uint32_t pos,
                           std::uint32_t n_head, float* out, float* scores,
                           float* inv_sum, std::uint32_t score_stride,
                           std::uint32_t value_heads = 32,
                           hipStream_t stream = nullptr);

/// Isolated deterministic split-KV experiment (not the production exact path).
/// The key range is partitioned into `split_count` contiguous fixed slices,
/// each split keeps an independent online-softmax state, and the reduce pass
/// visits splits in ascending order. `scratch` must hold
/// `n_head * split_count * 514` floats. Floating reduction order differs from
/// the exact path and is quality-validated separately.
void LaunchLingMlaTwoPhaseSplitKv(const float* q_latent, const float* q_pe_all,
                                  const float* cache, std::uint32_t pos,
                                  std::uint32_t n_head, float* out,
                                  float* scores, float* inv_sum,
                                  std::uint32_t score_stride, float* scratch,
                                  std::uint32_t split_count,
                                  hipStream_t stream = nullptr);

/// Benchmark only: single-row, 32-head FP32 MLA. Read each KV row once,
/// producing [32][split_count][512 accumulators, sum, max] in scratch.
/// The ordered merge is deterministic but not bit-exact to unsplit decode.
void LaunchLingMlaFusedSplitKv(const float* q_latent, const float* q_pe_all,
                               const float* cache, std::uint32_t pos,
                               float* out, float* scratch,
                               std::uint32_t split_count,
                               hipStream_t stream = nullptr);

/// FP32 verification for 1..64 consecutive queries. Row r matches single-row
/// fused split-KV at pos + r over the shared cache. q_latent and ctx are
/// [rows][32][512], q_all [rows][32][192], scratch [rows][32][splits][514].
void LaunchLingMlaFusedSplitKvRows(const float* q_latent, const float* q_all,
                                   const float* cache, unsigned pos, float* ctx,
                                   float* scratch, unsigned splits,
                                   unsigned rows);

/// Benchmark only. Contiguous rows of 512 latent and 64 RoPE elements,
/// with no padding. Only storage changes; LDS and arithmetic remain FP32.
enum class LingMlaKvFormat { Fp32, Fp16Latent, Fp16, Bf16 };
void LaunchLingMlaFusedSplitKvBench(const float* q_latent,
                                    const float* q_pe_all, const void* cache,
                                    LingMlaKvFormat format, std::uint32_t pos,
                                    float* out, float* scratch,
                                    std::uint32_t split_count,
                                    hipStream_t stream = nullptr);

/// out[i] = v_out[i] * sigmoid(gate_logits[i / v_head]).
void LaunchLingMlaGateScale(const float* v_out, const float* gate_logits,
                            float* out, std::uint32_t n_head,
                            std::uint32_t v_head, hipStream_t stream = nullptr);

/// SwiGLU with llama.cpp's swiglu_limit clamp: silu(gate) clamped to
/// (-inf, limit], up clamped to [-limit, limit]. limit <= 1e-6 disables.
void LaunchLingSwiGluClamp(const float* gate, const float* up, float* out,
                           std::uint32_t n, float limit,
                           hipStream_t stream = nullptr);

/// y += scale * x (elementwise).
void LaunchLingVaxpy(float* y, const float* x, float scale, std::uint32_t n,
                     hipStream_t stream = nullptr);

/// Packed resident experts, one output vector per route. Input is shared
/// for gate/up and route-major for down. The caller binds Q4_K/Q6_K only.
/// Token-major: input [batch][cols] (shared) or [batch][routes][cols],
/// indices [batch][routes], output [batch][routes][rows]. blockIdx.y groups
/// token*routes in token-major order.
void LaunchLingExpertGemv(const LingTensor& matrix, const float* input,
                          const std::uint32_t* indices, std::uint32_t routes,
                          bool shared_input, float* output,
                          hipStream_t stream = nullptr,
                          std::uint32_t batch = 1);
/// Fused expert gate/up GEMV + SwiGLU clamp writing the activation buffer
/// `[batch][routes][n_ff]` directly. Returns false for unsupported formats.
bool LaunchLingExpertGateUpSwiGlu(const LingTensor& gate, const LingTensor& up,
                                  const float* input,
                                  const std::uint32_t* indices,
                                  std::uint32_t routes, std::uint32_t n_ff,
                                  std::uint32_t hidden, float* output,
                                  float limit, std::uint32_t batch = 1,
                                  hipStream_t stream = nullptr);
/// Token-major: rows [batch][routes][hidden], weights [batch][routes],
/// out [batch][hidden]. Each token's routes sum in the original VAXPY order.
void LaunchLingExpertSum(const float* rows, const float* weights,
                         std::uint32_t routes, std::uint32_t hidden, float* out,
                         hipStream_t stream = nullptr, std::uint32_t batch = 1);

/// Grouped top-k routing (sigmoid probs + bias on selection, 2 per group
/// summed, top groups, top-k experts, normalized unbiased probs * scale).
/// Token-major: logits [batch][n_expert], out_indices/out_weights
/// [batch][n_expert_used]; bias is shared. One block per token
/// (grid.x = batch).
void LaunchLingMoeRoute(const float* logits, const float* bias,
                        std::uint32_t n_expert, std::uint32_t n_group,
                        std::uint32_t n_group_used, std::uint32_t n_expert_used,
                        float scale, std::uint32_t* out_indices,
                        float* out_weights, hipStream_t stream = nullptr,
                        std::uint32_t batch = 1);

/// Diagnostic M2 router intervention: keep the supplied forced expert
/// indices and recompute only their normalized routing weights from the
/// current router logits (sigmoid probabilities, matching the exact kernel's
/// sum order). Tooling only.
void LaunchLingMoeRouteForcedWeights(
    const float* logits, const std::uint32_t* forced_indices,
    std::uint32_t n_expert, std::uint32_t n_expert_used, float scale,
    float* out_weights, hipStream_t stream = nullptr, std::uint32_t batch = 1);

}  // namespace gufo::models::ling32_air::hip
#endif
