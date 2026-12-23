#include "src/models/ling32_air/ling_cpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <gufo/ext/experimental/ggml_gemm.hpp>
#include <limits>
#include <numbers>
#include <vector>

namespace gufo::models::ling32_air {
namespace {

inline float Sigmoid(float x) noexcept {
  return 1.0F / (1.0F + std::exp(-x));
}

inline float SiLU(float x) noexcept {
  return x * Sigmoid(x);
}

template<class F>
void ParallelFor(std::size_t n, F&& fn) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
    fn(static_cast<std::size_t>(i));
  }
}

/// y = A(slice) * x, where A is stored in ggml order: ne[0] = input width,
/// ne[1] = output rows, ne[2] = slices.
void Gemv(const LingTensor& A, std::uint32_t slice, const float* x,
          std::size_t in_dim, std::size_t out_dim, float* y) {
  const std::span<const float> vec(x, in_dim);
  ParallelFor(out_dim, [&](std::size_t row) {
    y[row] = quant::Dot(A.type, A.Row(slice, row), vec, in_dim);
  });
}

void EmbedRow(const LingTensor& table, std::uint32_t token, std::size_t width,
              float* out) {
  const auto* row =
      static_cast<const std::uint8_t*>(table.data) +
      static_cast<std::size_t>(token) * RowBytes(table.type, width);
  quant::Dequantize(table.type, row, out, width);
}

void RmsNorm(const float* x, const float* weight, std::size_t n, float eps,
             float* out) {
  double sum_sq = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sum_sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  }
  const double inv = 1.0 / std::sqrt(sum_sq / static_cast<double>(n) +
                                     static_cast<double>(eps));
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = static_cast<float>(static_cast<double>(x[i]) * inv) *
             (weight != nullptr ? weight[i] : 1.0F);
  }
}

void L2Norm(float* x, std::size_t n, float eps) {
  double sum_sq = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sum_sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  }
  const float scale =
      static_cast<float>(1.0 / std::sqrt(sum_sq + static_cast<double>(eps)));
  for (std::size_t i = 0; i < n; ++i) {
    x[i] *= scale;
  }
}

void LoadFloatVector(const LingTensor& t, std::size_t n, float* out) {
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = t.Get(i);
  }
}

/// Causal depthwise conv (kernel d_conv) followed by SiLU, with the F32
/// history kept in the state. Matches llama.cpp `build_causal_conv1d` +
/// `ggml_ssm_conv` for a single token.
void ConvStep(const LingTensor& proj, const LingTensor& conv, const float* x,
              std::size_t hidden, std::size_t inner, std::uint32_t d_conv,
              float* history, float* out) {
  std::vector<float> raw(inner);
  Gemv(proj, 0, x, hidden, inner, raw.data());
  std::vector<float> w(static_cast<std::size_t>(d_conv) * inner);
  LoadFloatVector(conv, w.size(), w.data());
  for (std::size_t c = 0; c < inner; ++c) {
    float acc = 0.0F;
    for (std::uint32_t k = 0; k + 1 < d_conv; ++k) {
      acc +=
          history[static_cast<std::size_t>(k) * inner + c] * w[c * d_conv + k];
    }
    acc += raw[c] * w[c * d_conv + (d_conv - 1)];
    for (std::uint32_t k = 0; k + 2 < d_conv; ++k) {
      history[static_cast<std::size_t>(k) * inner + c] =
          history[static_cast<std::size_t>(k + 1) * inner + c];
    }
    history[static_cast<std::size_t>(d_conv - 2) * inner + c] = raw[c];
    out[c] = SiLU(acc);
  }
}

void ExpertSwiGlu(const LingTensor& gate, const LingTensor& up,
                  const LingTensor& down, std::uint32_t slice, const float* x,
                  std::size_t hidden, std::size_t width, float limit,
                  std::vector<float>& gate_buf, std::vector<float>& up_buf,
                  std::vector<float>& act, float* out) {
  gate_buf.resize(width);
  up_buf.resize(width);
  act.resize(width);
  Gemv(gate, slice, x, hidden, width, gate_buf.data());
  Gemv(up, slice, x, hidden, width, up_buf.data());
  const bool clamp = limit > 1e-6F;
  for (std::size_t i = 0; i < width; ++i) {
    float g = SiLU(gate_buf[i]);
    float u = up_buf[i];
    if (clamp) {
      g = std::min(g, limit);
      u = std::clamp(u, -limit, limit);
    }
    act[i] = g * u;
  }
  Gemv(down, slice, act.data(), width, hidden, out);
}

}  // namespace

LingCpuState::LingCpuState(const LingConfig& config, std::uint32_t max_context)
    : config_(config), max_context_(max_context) {
  conv_range_ =
      3 * (config_.ssm_conv_kernel > 0 ? config_.ssm_conv_kernel - 1 : 0) *
      config_.KdaInnerSize();
  ssm_head_elems_ = config_.kda_head_dim * config_.kda_head_dim;
  kv_dim_ = config_.kv_lora_rank + config_.rope_dim;
  std::uint32_t kda_layers = 0;
  std::uint32_t mla_layers = 0;
  kv_slot_.assign(config_.block_count, -1);
  for (std::uint32_t il = 0; il < config_.block_count; ++il) {
    if (config_.IsKda(il)) {
      ++kda_layers;
    } else if (config_.IsMla(il)) {
      kv_slot_[il] = static_cast<std::int32_t>(mla_layers++);
    }
  }
  conv_.assign(static_cast<std::size_t>(config_.block_count) * conv_range_,
               0.0F);
  ssm_.assign(static_cast<std::size_t>(config_.block_count) * config_.n_head *
                  ssm_head_elems_,
              0.0F);
  kv_.assign(static_cast<std::size_t>(mla_layers) * max_context_ * kv_dim_,
             0.0F);
}

void LingCpuState::Reset() noexcept {
  std::ranges::fill(conv_, 0.0F);
  std::ranges::fill(ssm_, 0.0F);
  std::ranges::fill(kv_, 0.0F);
}

float* LingCpuState::Conv(std::uint32_t layer, std::uint32_t qkv) noexcept {
  const std::size_t range = static_cast<std::size_t>(conv_range_) / 3;
  const std::size_t offset =
      static_cast<std::size_t>(layer) * conv_range_ + qkv * range;
  return conv_.data() + offset;
}

float* LingCpuState::Ssm(std::uint32_t layer, std::uint32_t head) noexcept {
  const std::size_t offset =
      (static_cast<std::size_t>(layer) * config_.n_head + head) *
      ssm_head_elems_;
  return ssm_.data() + offset;
}

float* LingCpuState::Kv(std::uint32_t layer, std::uint32_t pos) noexcept {
  const std::int32_t slot = kv_slot_[layer];
  if (slot < 0) {
    return nullptr;
  }
  const std::size_t offset =
      (static_cast<std::size_t>(slot) * max_context_ + pos) * kv_dim_;
  return kv_.data() + offset;
}

LingRopeTable BuildLingRopeTable(const LingConfig& config, std::uint32_t pos_t,
                                 std::uint32_t pos_h, std::uint32_t pos_w) {
  const std::uint32_t rope_dim = config.rope_dim;
  const std::size_t pairs = rope_dim / 2;
  LingRopeTable table;
  table.cos.assign(pairs, 1.0F);
  table.sin.assign(pairs, 0.0F);
  if (pairs == 0) {
    return table;
  }
  const float theta_scale =
      std::pow(config.rope_freq_base, -2.0F / static_cast<float>(rope_dim));
  float corr_low = 0.0F;
  float corr_high = 0.0F;
  if (config.yarn) {
    const auto corr_dim = [&](float beta) {
      return static_cast<float>(rope_dim) *
             std::log(static_cast<float>(config.rope_orig_ctx) /
                      (beta * 2.0F * std::numbers::pi_v<float>)) /
             (2.0F * std::log(config.rope_freq_base));
    };
    corr_low = std::max(0.0F, corr_dim(config.yarn_beta_fast));
    corr_high = std::min(static_cast<float>(rope_dim - 1),
                         corr_dim(config.yarn_beta_slow));
  }
  std::array<float, 4> theta_base = {static_cast<float>(pos_t),
                                     static_cast<float>(pos_h),
                                     static_cast<float>(pos_w), 0.0F};
  std::array<float, 4> theta = theta_base;
  const std::uint32_t sect0 = config.rope_sections[0];
  const std::uint32_t sect1 = sect0 + config.rope_sections[1];
  const std::uint32_t sect2 = sect1 + config.rope_sections[2];
  const std::uint32_t sect_dims = sect2 + config.rope_sections[3];
  const std::uint32_t total_sections =
      sect_dims > 0 ? sect_dims : static_cast<std::uint32_t>(pairs);
  for (std::size_t i = 0; i < pairs; ++i) {
    float theta_extrap = 0.0F;
    if (config.mrope) {
      const std::uint32_t sector =
          static_cast<std::uint32_t>(i) % total_sections;
      if (sector < sect0) {
        theta_extrap = theta[0];
      } else if (sector < sect1) {
        theta_extrap = theta[1];
      } else if (sector < sect2) {
        theta_extrap = theta[2];
      } else {
        theta_extrap = theta[3];
      }
    } else {
      theta_extrap = theta[0];
    }
    float cos_val = 1.0F;
    float sin_val = 0.0F;
    if (config.yarn && config.yarn_ext_factor != 0.0F) {
      const float i0 = static_cast<float>(2 * i);
      const float y =
          (i0 / 2.0F - corr_low) / std::max(0.001F, corr_high - corr_low);
      const float ramp = 1.0F - std::min(1.0F, std::max(0.0F, y));
      const float ramp_mix = ramp * config.yarn_ext_factor;
      const float theta_interp = config.rope_freq_scale * theta_extrap;
      const float mixed =
          theta_interp * (1.0F - ramp_mix) + theta_extrap * ramp_mix;
      float mscale = config.yarn_attn_factor;
      mscale *= 1.0F + 0.1F * std::log(1.0F / config.rope_freq_scale);
      cos_val = std::cos(mixed) * mscale;
      sin_val = std::sin(mixed) * mscale;
    } else {
      cos_val = std::cos(theta_extrap);
      sin_val = std::sin(theta_extrap);
    }
    table.cos[i] = cos_val;
    table.sin[i] = sin_val;
    for (auto& value : theta) {
      value *= theta_scale;
    }
  }
  return table;
}

LingRopeTable BuildLingRopeTable(const LingConfig& config, std::uint32_t pos) {
  return BuildLingRopeTable(config, pos, pos, pos);
}

void ApplyLingRope(const LingConfig& config, std::span<float> vec,
                   const LingRopeTable& table) {
  const std::size_t rope_dim = config.rope_dim;
  if (vec.size() < rope_dim || rope_dim == 0) {
    return;
  }
  const std::size_t half = rope_dim / 2;
  if (!config.mrope) {
    // GGML_ROPE_TYPE_NORM rotates consecutive pairs.
    for (std::size_t i = 0; i < half; ++i) {
      const float x0 = vec[2 * i];
      const float x1 = vec[2 * i + 1];
      const float c = table.cos[i];
      const float s = table.sin[i];
      vec[2 * i] = x0 * c - x1 * s;
      vec[2 * i + 1] = x0 * s + x1 * c;
    }
    return;
  }
  for (std::size_t i = 0; i < half; ++i) {
    const float x0 = vec[i];
    const float x1 = vec[i + half];
    const float c = table.cos[i];
    const float s = table.sin[i];
    vec[i] = x0 * c - x1 * s;
    vec[i + half] = x0 * s + x1 * c;
  }
}

void LingKdaForward(const LingConfig& config, const LingKdaWeights& w,
                    LingCpuState& state, std::uint32_t layer,
                    std::span<const float> x, std::span<float> out,
                    std::uint32_t /*pos*/) {
  const std::size_t hidden = config.hidden_size;
  const std::size_t inner = config.KdaInnerSize();
  const std::size_t hd = config.kda_head_dim;
  const std::size_t n_head = config.n_head;
  std::vector<float> q(inner);
  std::vector<float> k(inner);
  std::vector<float> v(inner);
  ConvStep(w.attn_q, w.conv_q, x.data(), hidden, inner, config.ssm_conv_kernel,
           state.Conv(layer, 0), q.data());
  ConvStep(w.attn_k, w.conv_k, x.data(), hidden, inner, config.ssm_conv_kernel,
           state.Conv(layer, 1), k.data());
  ConvStep(w.attn_v, w.conv_v, x.data(), hidden, inner, config.ssm_conv_kernel,
           state.Conv(layer, 2), v.data());
  for (std::size_t h = 0; h < n_head; ++h) {
    L2Norm(q.data() + h * hd, hd, config.rms_eps);
    L2Norm(k.data() + h * hd, hd, config.rms_eps);
  }

  std::vector<float> f(inner);
  Gemv(w.f_a, 0, x.data(), hidden, inner, f.data());
  std::vector<float> dt(inner);
  LoadFloatVector(w.ssm_dt, inner, dt.data());
  std::vector<float> a(n_head);
  for (std::size_t h = 0; h < n_head; ++h) {
    a[h] = w.ssm_a.Get(h);
  }
  std::vector<float> gate(inner);
  for (std::size_t c = 0; c < inner; ++c) {
    const float pre = (f[c] + dt[c]) * a[c / hd];
    gate[c] = config.kda_gate_lower_bound * Sigmoid(pre);
  }
  std::vector<float> beta_raw(n_head);
  Gemv(w.beta, 0, x.data(), hidden, n_head, beta_raw.data());
  for (std::size_t h = 0; h < n_head; ++h) {
    beta_raw[h] = Sigmoid(beta_raw[h]);
  }

  std::vector<float> head_out(inner, 0.0F);
  std::vector<float> decay(hd);
  std::vector<float> delta(hd);
  const float scale = 1.0F / std::sqrt(static_cast<float>(hd));
  for (std::size_t h = 0; h < n_head; ++h) {
    float* m = state.Ssm(layer, static_cast<std::uint32_t>(h));
    const float* qh = q.data() + h * hd;
    const float* kh = k.data() + h * hd;
    const float* vh = v.data() + h * hd;
    for (std::size_t i = 0; i < hd; ++i) {
      decay[i] = std::exp(gate[h * hd + i]);
    }
    for (std::size_t j = 0; j < hd; ++j) {
      float* row = m + j * hd;
      for (std::size_t i = 0; i < hd; ++i) {
        row[i] *= decay[i];
      }
      float dot = 0.0F;
      for (std::size_t i = 0; i < hd; ++i) {
        dot += row[i] * kh[i];
      }
      delta[j] = (vh[j] - dot) * beta_raw[h];
      for (std::size_t i = 0; i < hd; ++i) {
        row[i] += kh[i] * delta[j];
      }
      float out_j = 0.0F;
      for (std::size_t i = 0; i < hd; ++i) {
        out_j += row[i] * qh[i];
      }
      head_out[h * hd + j] = out_j * scale;
    }
  }

  std::vector<float> g(inner);
  Gemv(w.g_a, 0, x.data(), hidden, inner, g.data());
  std::vector<float> o_norm(hd);
  LoadFloatVector(w.o_norm, hd, o_norm.data());
  for (std::size_t h = 0; h < n_head; ++h) {
    std::vector<float> normed(hd);
    RmsNorm(head_out.data() + h * hd, o_norm.data(), hd, config.rms_eps,
            normed.data());
    for (std::size_t i = 0; i < hd; ++i) {
      head_out[h * hd + i] = normed[i] * Sigmoid(g[h * hd + i]);
    }
  }
  Gemv(w.attn_output, 0, head_out.data(), inner, hidden, out.data());
}

void LingMlaForward(const LingConfig& config, const LingMlaWeights& w,
                    LingCpuState& state, std::uint32_t layer,
                    std::span<const float> x, std::span<float> out,
                    std::uint32_t pos_t, std::uint32_t pos_h,
                    std::uint32_t pos_w, std::uint32_t pos) {
  const std::size_t hidden = config.hidden_size;
  const std::size_t n_head = config.n_head;
  const std::size_t qk_head_dim = config.qk_nope_dim + config.qk_rope_dim;
  const std::size_t q_dim = n_head * qk_head_dim;
  const std::size_t kv_rank = config.kv_lora_rank;
  const std::size_t rope_dim = config.rope_dim;
  const std::size_t kv_dim = kv_rank + rope_dim;
  const std::size_t v_head = config.v_head_dim;
  const std::size_t out_dim = n_head * v_head;

  std::vector<float> q_all(q_dim);
  if (config.q_lora_rank == 0) {
    Gemv(w.attn_q, 0, x.data(), hidden, q_dim, q_all.data());
  } else {
    std::vector<float> q_a(config.q_lora_rank);
    Gemv(w.q_a, 0, x.data(), hidden, config.q_lora_rank, q_a.data());
    std::vector<float> q_a_norm_w(config.q_lora_rank);
    LoadFloatVector(w.q_a_norm, config.q_lora_rank, q_a_norm_w.data());
    std::vector<float> q_a_normed(config.q_lora_rank);
    RmsNorm(q_a.data(), q_a_norm_w.data(), config.q_lora_rank, config.rms_eps,
            q_a_normed.data());
    Gemv(w.q_b, 0, q_a_normed.data(), config.q_lora_rank, q_dim, q_all.data());
  }

  std::vector<float> kv_all(kv_dim);
  Gemv(w.kv_a_mqa, 0, x.data(), hidden, kv_dim, kv_all.data());
  std::vector<float> k_pe(kv_all.end() - static_cast<std::ptrdiff_t>(rope_dim),
                          kv_all.end());
  const auto rope = BuildLingRopeTable(config, pos_t, pos_h, pos_w);
  for (std::size_t h = 0; h < n_head; ++h) {
    const std::size_t off = h * qk_head_dim + config.qk_nope_dim;
    ApplyLingRope(config, std::span<float>(q_all.data() + off, rope_dim), rope);
  }
  ApplyLingRope(config, k_pe, rope);

  std::vector<float> kv_norm_w(kv_rank);
  LoadFloatVector(w.kv_a_norm, kv_rank, kv_norm_w.data());
  std::vector<float> kv_norm(kv_rank);
  RmsNorm(kv_all.data(), kv_norm_w.data(), kv_rank, config.rms_eps,
          kv_norm.data());

  float* cache = state.Kv(layer, pos);
  std::memcpy(cache, kv_norm.data(), kv_rank * sizeof(float));
  std::memcpy(cache + kv_rank, k_pe.data(), rope_dim * sizeof(float));

  std::vector<float> attn_gate(n_head);
  Gemv(w.gate, 0, x.data(), hidden, n_head, attn_gate.data());
  for (auto& g : attn_gate) {
    g = Sigmoid(g);
  }

  std::vector<float> attn_out(out_dim, 0.0F);
  std::vector<float> q_latent(kv_rank);
  std::vector<float> q_full(kv_dim);
  std::vector<float> scores(pos + 1);
  std::vector<float> probs(pos + 1);
  std::vector<float> ctx(kv_rank);
  std::vector<float> v_out(v_head);
  const float scale = 1.0F / std::sqrt(static_cast<float>(qk_head_dim));
  for (std::size_t h = 0; h < n_head; ++h) {
    const float* q_nope = q_all.data() + h * qk_head_dim;
    Gemv(w.k_b, static_cast<std::uint32_t>(h), q_nope, config.qk_nope_dim,
         kv_rank, q_latent.data());
    std::memcpy(q_full.data(), q_latent.data(), kv_rank * sizeof(float));
    std::memcpy(q_full.data() + kv_rank,
                q_all.data() + h * qk_head_dim + config.qk_nope_dim,
                rope_dim * sizeof(float));
    float max_score = -std::numeric_limits<float>::infinity();
    for (std::uint32_t p = 0; p <= pos; ++p) {
      const float* row = state.Kv(layer, p);
      double dot = 0.0;
      for (std::size_t d = 0; d < kv_dim; ++d) {
        dot += static_cast<double>(q_full[d]) * static_cast<double>(row[d]);
      }
      const float score = static_cast<float>(dot) * scale;
      scores[p] = score;
      max_score = std::max(max_score, score);
    }
    double sum = 0.0;
    for (std::uint32_t p = 0; p <= pos; ++p) {
      probs[p] = std::exp(scores[p] - max_score);
      sum += probs[p];
    }
    std::ranges::fill(ctx, 0.0F);
    for (std::uint32_t p = 0; p <= pos; ++p) {
      const float prob = static_cast<float>(probs[p] / sum);
      const float* row = state.Kv(layer, p);
      for (std::size_t d = 0; d < kv_rank; ++d) {
        ctx[d] += prob * row[d];
      }
    }
    Gemv(w.v_b, static_cast<std::uint32_t>(h), ctx.data(), kv_rank, v_head,
         v_out.data());
    for (std::size_t d = 0; d < v_head; ++d) {
      attn_out[h * v_head + d] = v_out[d] * attn_gate[h];
    }
  }
  Gemv(w.attn_output, 0, attn_out.data(), out_dim, hidden, out.data());
}

void LingFfnForward(const LingConfig& config, const LingLayerWeights& layer,
                    std::uint32_t layer_index, std::span<const float> x,
                    std::span<float> out) {
  const std::size_t hidden = config.hidden_size;
  std::vector<float> gate_buf;
  std::vector<float> up_buf;
  std::vector<float> act;
  if (layer.is_dense) {
    ExpertSwiGlu(layer.dense.gate, layer.dense.up, layer.dense.down, 0,
                 x.data(), hidden, config.n_ff, config.ClampShexp(layer_index),
                 gate_buf, up_buf, act, out.data());
    return;
  }
  const auto& moe = layer.moe;
  std::vector<float> router_logits(config.n_expert);
  Gemv(moe.gate_inp, 0, x.data(), hidden, config.n_expert,
       router_logits.data());
  std::vector<float> probs(config.n_expert);
  std::vector<float> selection(config.n_expert);
  for (std::uint32_t e = 0; e < config.n_expert; ++e) {
    probs[e] = Sigmoid(router_logits[e]);
    selection[e] = probs[e] + moe.exp_probs_b.Get(e);
  }
  // Grouped top-k: 2 highest per group summed, top-4 groups kept.
  const std::uint32_t per_group = config.n_expert / config.n_group;
  std::vector<float> group_scores(config.n_group, 0.0F);
  for (std::uint32_t g = 0; g < config.n_group; ++g) {
    float first = -std::numeric_limits<float>::infinity();
    float second = -std::numeric_limits<float>::infinity();
    for (std::uint32_t i = 0; i < per_group; ++i) {
      const float val = selection[g * per_group + i];
      if (val > first) {
        second = first;
        first = val;
      } else if (val > second) {
        second = val;
      }
    }
    group_scores[g] = first + second;
  }
  std::vector<std::uint32_t> group_order(config.n_group);
  for (std::uint32_t g = 0; g < config.n_group; ++g) {
    group_order[g] = g;
  }
  std::stable_sort(group_order.begin(), group_order.end(),
                   [&](std::uint32_t a, std::uint32_t b) {
                     if (group_scores[a] != group_scores[b]) {
                       return group_scores[a] > group_scores[b];
                     }
                     return a < b;
                   });
  std::vector<bool> group_kept(config.n_group, false);
  for (std::uint32_t i = 0; i < config.n_group_used; ++i) {
    group_kept[group_order[i]] = true;
  }
  std::vector<std::uint32_t> candidates;
  candidates.reserve(config.n_expert);
  for (std::uint32_t e = 0; e < config.n_expert; ++e) {
    if (group_kept[e / per_group]) {
      candidates.push_back(e);
    }
  }
  std::stable_sort(candidates.begin(), candidates.end(),
                   [&](std::uint32_t a, std::uint32_t b) {
                     if (selection[a] != selection[b]) {
                       return selection[a] > selection[b];
                     }
                     return a < b;
                   });
  const std::uint32_t used = std::min<std::uint32_t>(
      config.n_expert_used, static_cast<std::uint32_t>(candidates.size()));
  float weight_sum = 0.0F;
  for (std::uint32_t i = 0; i < used; ++i) {
    weight_sum += probs[candidates[i]];
  }
  weight_sum = std::max(weight_sum, 6.103515625e-5F);
  std::ranges::fill(out, 0.0F);
  std::vector<float> expert_out(hidden);
  const float exp_limit = config.ClampExp(layer_index);
  for (std::uint32_t i = 0; i < used; ++i) {
    const std::uint32_t expert = candidates[i];
    const float weight =
        probs[expert] / weight_sum * config.expert_weights_scale;
    ExpertSwiGlu(moe.gate_exps, moe.up_exps, moe.down_exps, expert, x.data(),
                 hidden, config.n_ff_exp, exp_limit, gate_buf, up_buf, act,
                 expert_out.data());
    for (std::size_t d = 0; d < hidden; ++d) {
      out[d] += weight * expert_out[d];
    }
  }
  std::vector<float> shared_out(hidden);
  ExpertSwiGlu(moe.gate_shexp, moe.up_shexp, moe.down_shexp, 0, x.data(),
               hidden, config.n_ff_shexp, config.ClampShexp(layer_index),
               gate_buf, up_buf, act, shared_out.data());
  for (std::size_t d = 0; d < hidden; ++d) {
    out[d] += shared_out[d];
  }
}

void LingCpuForwardTokenMrope(const LingWeights& weights, LingCpuState& state,
                              std::uint32_t token, std::uint32_t pos_t,
                              std::uint32_t pos_h, std::uint32_t pos_w,
                              std::uint32_t pos, std::span<float> logits,
                              std::span<float> hidden_out) {
  const auto& config = weights.config;
  const std::size_t hidden = config.hidden_size;
  std::vector<float> cur(hidden);
  EmbedRow(weights.token_embd, token, hidden, cur.data());
  std::vector<float> normed(hidden);
  std::vector<float> attn_out(hidden);
  std::vector<float> ffn_out(hidden);
  std::vector<float> norm_w(hidden);
  for (std::uint32_t il = 0; il < config.n_layer; ++il) {
    const auto& layer = weights.layers[il];
    LoadFloatVector(layer.attn_norm, hidden, norm_w.data());
    RmsNorm(cur.data(), norm_w.data(), hidden, config.rms_eps, normed.data());
    if (layer.is_kda) {
      LingKdaForward(config, layer.kda, state, il, normed, attn_out, pos);
    } else {
      LingMlaForward(config, layer.mla, state, il, normed, attn_out, pos_t,
                     pos_h, pos_w, pos);
    }
    for (std::size_t d = 0; d < hidden; ++d) {
      cur[d] += attn_out[d];
    }
    LoadFloatVector(layer.ffn_norm, hidden, norm_w.data());
    RmsNorm(cur.data(), norm_w.data(), hidden, config.rms_eps, normed.data());
    LingFfnForward(config, layer, il, normed, ffn_out);
    for (std::size_t d = 0; d < hidden; ++d) {
      cur[d] += ffn_out[d];
    }
  }
  LoadFloatVector(weights.output_norm, hidden, norm_w.data());
  RmsNorm(cur.data(), norm_w.data(), hidden, config.rms_eps, cur.data());
  if (!hidden_out.empty()) {
    std::copy_n(cur.begin(), std::min(hidden_out.size(), hidden),
                hidden_out.begin());
  }
  Gemv(weights.output, 0, cur.data(), hidden, config.vocab_size, logits.data());
}

void LingCpuForwardToken(const LingWeights& weights, LingCpuState& state,
                         std::uint32_t token, std::uint32_t pos,
                         std::span<float> logits, std::span<float> hidden_out) {
  LingCpuForwardTokenMrope(weights, state, token, pos, pos, pos, pos, logits,
                           hidden_out);
}

void LingCpuMtpForward(const LingWeights& weights, LingCpuState& state,
                       std::uint32_t token,
                       std::span<const float> target_hidden, std::uint32_t pos,
                       std::span<float> logits, std::span<float> hidden_nextn) {
  const auto& config = weights.config;
  if (!weights.mtp.has_value()) {
    return;
  }
  const auto& mtp = *weights.mtp;
  const std::size_t hidden = config.hidden_size;
  std::vector<float> embed(hidden);
  EmbedRow(weights.token_embd, token, hidden, embed.data());
  std::vector<float> enorm_w(hidden);
  std::vector<float> hnorm_w(hidden);
  LoadFloatVector(mtp.enorm, hidden, enorm_w.data());
  LoadFloatVector(mtp.hnorm, hidden, hnorm_w.data());
  std::vector<float> e_norm(hidden);
  std::vector<float> h_norm(hidden);
  RmsNorm(embed.data(), enorm_w.data(), hidden, config.rms_eps, e_norm.data());
  RmsNorm(target_hidden.data(), hnorm_w.data(), hidden, config.rms_eps,
          h_norm.data());
  std::vector<float> concat(2 * hidden);
  std::memcpy(concat.data(), e_norm.data(), hidden * sizeof(float));
  std::memcpy(concat.data() + hidden, h_norm.data(), hidden * sizeof(float));
  std::vector<float> cur(hidden);
  Gemv(mtp.eh_proj, 0, concat.data(), 2 * hidden, hidden, cur.data());
  std::vector<float> norm_w(hidden);
  std::vector<float> normed(hidden);
  std::vector<float> attn_out(hidden);
  LoadFloatVector(mtp.layer.attn_norm, hidden, norm_w.data());
  RmsNorm(cur.data(), norm_w.data(), hidden, config.rms_eps, normed.data());
  LingMlaForward(config, mtp.layer.mla, state, config.n_layer, normed, attn_out,
                 pos, pos, pos, pos);
  for (std::size_t d = 0; d < hidden; ++d) {
    cur[d] += attn_out[d];
  }
  std::vector<float> ffn_out(hidden);
  LoadFloatVector(mtp.layer.ffn_norm, hidden, norm_w.data());
  RmsNorm(cur.data(), norm_w.data(), hidden, config.rms_eps, normed.data());
  LingFfnForward(config, mtp.layer, config.n_layer, normed, ffn_out);
  for (std::size_t d = 0; d < hidden; ++d) {
    cur[d] += ffn_out[d];
  }
  LoadFloatVector(mtp.layer_out_norm, hidden, norm_w.data());
  RmsNorm(cur.data(), norm_w.data(), hidden, config.rms_eps, cur.data());
  std::copy_n(cur.begin(), std::min(hidden_nextn.size(), hidden),
              hidden_nextn.begin());
  Gemv(weights.output, 0, cur.data(), hidden, config.vocab_size, logits.data());
}

}  // namespace gufo::models::ling32_air
