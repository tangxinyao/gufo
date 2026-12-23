#include "src/models/ling32_air/ling_weights.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace gufo::models::ling32_air {
namespace {

using Dims = std::vector<std::uint64_t>;

enum class Kind { kFloat, kMatrix, kExpert };

std::string ShapeText(const Dims& ne) {
  std::string text = "[";
  for (std::size_t i = 0; i < ne.size(); ++i) {
    text += (i == 0 ? "" : ", ") + std::to_string(ne[i]);
  }
  return text + "]";
}

Dims Canonical(Dims dims) {
  while (dims.size() > 1 && dims.back() == 1) {
    dims.pop_back();
  }
  return dims;
}

class Binder {
public:
  explicit Binder(const core::GgufReader& reader) : reader_(reader) {}

  [[nodiscard]] const std::string& why() const noexcept { return why_; }

  bool Take(LingTensor& out, const std::string& name, Kind kind,
            const Dims& expected, bool optional = false) {
    const auto* info = reader_.FindTensor(name);
    if (info == nullptr) {
      return optional || Fail("missing tensor " + name);
    }
    const auto type = info->type;
    if (kind == Kind::kFloat) {
      if (type != GgmlType::kF32 && type != GgmlType::kBF16 &&
          type != GgmlType::kF16) {
        return Fail(name + " is " + std::string(TypeName(type)) +
                    ", expected a dense float parameter");
      }
    } else if (!IsSupportedStorageType(type)) {
      return Fail(name + " is " + std::string(TypeName(type)) +
                  ", which the engine cannot read");
    }
    if (!info->sized) {
      return Fail(name + " is unsized");
    }
    const Dims want = Canonical(expected);
    const Dims got = Canonical(info->dimensions);
    if (got != want) {
      return Fail(name + " has shape " + ShapeText(got) + ", expected " +
                  ShapeText(want));
    }
    const std::uint64_t elements = info->ElementCount();
    const std::uint64_t ne0 = got.empty() ? 1 : got[0];
    const std::uint64_t ne1 = got.size() > 1 ? got[1] : 1;
    const std::uint64_t ne2 = got.size() > 2 ? got[2] : 1;
    if (ne0 > 0 && kind != Kind::kFloat) {
      const std::size_t row_bytes =
          RowBytes(type, static_cast<std::size_t>(ne0));
      if (row_bytes == 0) {
        return Fail(name + " row of " + std::to_string(ne0) +
                    " elements is not block aligned for " +
                    std::string(TypeName(type)));
      }
      if (static_cast<std::uint64_t>(row_bytes) * ne1 * ne2 >
              info->size_bytes ||
          static_cast<std::uint64_t>(row_bytes) * ne1 * ne2 <
              info->size_bytes) {
        return Fail(
            name + " payload size " + std::to_string(info->size_bytes) +
            " does not match shape/type bytes " +
            std::to_string(static_cast<std::uint64_t>(row_bytes) * ne1 * ne2));
      }
    }
    out = {};
    out.ne = {ne0, ne1, ne2};
    out.n_dims = static_cast<std::uint32_t>(got.size());
    if (kind == Kind::kFloat && type != GgmlType::kF32) {
      const auto count = static_cast<std::size_t>(elements);
      if (info->size_bytes <
          count * (type == GgmlType::kF16 || type == GgmlType::kBF16 ? 2 : 0)) {
        return Fail(name + " is smaller than its shape");
      }
      auto widened = std::make_shared<std::vector<float>>(count);
      const auto* raw = static_cast<const std::uint8_t*>(info->data);
      if (type == GgmlType::kBF16) {
        for (std::size_t i = 0; i < count; ++i) {
          const std::uint32_t bits =
              static_cast<std::uint32_t>(raw[2 * i]) << 16 |
              static_cast<std::uint32_t>(raw[2 * i + 1]) << 24;
          std::memcpy(&(*widened)[i], &bits, 4);
        }
      } else {
        for (std::size_t i = 0; i < count; ++i) {
          const std::uint16_t half = static_cast<std::uint16_t>(raw[2 * i]) |
                                     static_cast<std::uint16_t>(raw[2 * i + 1])
                                         << 8;
          (*widened)[i] = quant::Fp16ToFloat(half);
        }
      }
      out.type = GgmlType::kF32;
      out.data = widened->data();
      out.size_bytes = count * sizeof(float);
      widened_.push_back(std::move(widened));
    } else {
      out.type = type;
      out.data = info->data;
      out.size_bytes = info->size_bytes;
    }
    claimed_.insert(info->name);
    return true;
  }

  [[nodiscard]] std::vector<std::shared_ptr<const std::vector<float>>>
  TakeWidened() {
    return std::move(widened_);
  }

  bool CheckAllClaimed() {
    for (const auto& tensor : reader_.GetTensors()) {
      if (!claimed_.contains(tensor.name)) {
        return Fail("unexpected tensor " + std::string(tensor.name));
      }
    }
    return true;
  }

  bool Fail(std::string message) {
    if (why_.empty()) {
      why_ = std::move(message);
    }
    return false;
  }

private:
  const core::GgufReader& reader_;
  std::string why_;
  std::set<std::string_view> claimed_;
  std::vector<std::shared_ptr<const std::vector<float>>> widened_;
};

bool BindKda(LingConfig const& c, Binder& b, const std::string& p,
             LingKdaWeights& k) {
  const std::uint32_t hidden = c.hidden_size;
  const std::uint32_t inner = c.KdaInnerSize();
  const std::uint32_t d_conv = c.ssm_conv_kernel;
  return b.Take(k.attn_q, p + "attn_q.weight", Kind::kMatrix,
                {hidden, inner}) &&
         b.Take(k.attn_k, p + "attn_k.weight", Kind::kMatrix,
                {hidden, inner}) &&
         b.Take(k.attn_v, p + "attn_v.weight", Kind::kMatrix,
                {hidden, inner}) &&
         b.Take(k.conv_q, p + "ssm_conv1d_q.weight", Kind::kFloat,
                {d_conv, 1, inner}) &&
         b.Take(k.conv_k, p + "ssm_conv1d_k.weight", Kind::kFloat,
                {d_conv, 1, inner}) &&
         b.Take(k.conv_v, p + "ssm_conv1d_v.weight", Kind::kFloat,
                {d_conv, 1, inner}) &&
         b.Take(k.f_a, p + "ssm_f_a.weight", Kind::kMatrix, {hidden, inner}) &&
         b.Take(k.beta, p + "ssm_beta.weight", Kind::kMatrix,
                {hidden, c.n_head}) &&
         b.Take(k.ssm_a, p + "ssm_a", Kind::kFloat, {1, c.n_head}) &&
         b.Take(k.ssm_dt, p + "ssm_dt.bias", Kind::kFloat, {inner}) &&
         b.Take(k.g_a, p + "ssm_g_a.weight", Kind::kMatrix, {hidden, inner}) &&
         b.Take(k.o_norm, p + "ssm_norm.weight", Kind::kFloat,
                {c.kda_head_dim}) &&
         b.Take(k.attn_output, p + "attn_output.weight", Kind::kMatrix,
                {inner, hidden});
}

bool BindMla(const LingConfig& c, Binder& b, const std::string& p,
             LingMlaWeights& m) {
  const std::uint32_t hidden = c.hidden_size;
  const std::uint32_t q_dim = c.MlaQSize();
  const std::uint32_t out_dim = c.MlaOutputSize();
  if (c.q_lora_rank == 0) {
    if (!b.Take(m.attn_q, p + "attn_q.weight", Kind::kMatrix,
                {hidden, q_dim})) {
      return false;
    }
  } else {
    if (!b.Take(m.q_a, p + "attn_q_a.weight", Kind::kMatrix,
                {hidden, c.q_lora_rank}) ||
        !b.Take(m.q_a_norm, p + "attn_q_a_norm.weight", Kind::kFloat,
                {c.q_lora_rank}) ||
        !b.Take(m.q_b, p + "attn_q_b.weight", Kind::kMatrix,
                {c.q_lora_rank, q_dim})) {
      return false;
    }
  }
  return b.Take(m.kv_a_mqa, p + "attn_kv_a_mqa.weight", Kind::kMatrix,
                {hidden, c.kv_lora_rank + c.rope_dim}) &&
         b.Take(m.kv_a_norm, p + "attn_kv_a_norm.weight", Kind::kFloat,
                {c.kv_lora_rank}) &&
         b.Take(m.k_b, p + "attn_k_b.weight", Kind::kMatrix,
                {c.qk_nope_dim, c.kv_lora_rank, c.n_head}) &&
         b.Take(m.v_b, p + "attn_v_b.weight", Kind::kMatrix,
                {c.kv_lora_rank, c.v_head_dim, c.n_head}) &&
         b.Take(m.gate, p + "attn_gate.weight", Kind::kMatrix,
                {hidden, c.n_head}) &&
         b.Take(m.attn_output, p + "attn_output.weight", Kind::kMatrix,
                {out_dim, hidden});
}

bool BindMoe(const LingConfig& c, Binder& b, const std::string& p,
             LingMoeWeights& m) {
  const std::uint32_t hidden = c.hidden_size;
  return b.Take(m.gate_inp, p + "ffn_gate_inp.weight", Kind::kFloat,
                {hidden, c.n_expert}) &&
         b.Take(m.exp_probs_b, p + "exp_probs_b.bias", Kind::kFloat,
                {c.n_expert}) &&
         b.Take(m.gate_exps, p + "ffn_gate_exps.weight", Kind::kExpert,
                {hidden, c.n_ff_exp, c.n_expert}) &&
         b.Take(m.up_exps, p + "ffn_up_exps.weight", Kind::kExpert,
                {hidden, c.n_ff_exp, c.n_expert}) &&
         b.Take(m.down_exps, p + "ffn_down_exps.weight", Kind::kExpert,
                {c.n_ff_exp, hidden, c.n_expert}) &&
         b.Take(m.gate_shexp, p + "ffn_gate_shexp.weight", Kind::kMatrix,
                {hidden, c.n_ff_shexp}) &&
         b.Take(m.up_shexp, p + "ffn_up_shexp.weight", Kind::kMatrix,
                {hidden, c.n_ff_shexp}) &&
         b.Take(m.down_shexp, p + "ffn_down_shexp.weight", Kind::kMatrix,
                {c.n_ff_shexp, hidden});
}

bool BindDense(const LingConfig& c, Binder& b, const std::string& p,
               LingDenseFfnWeights& d) {
  const std::uint32_t hidden = c.hidden_size;
  return b.Take(d.gate, p + "ffn_gate.weight", Kind::kMatrix,
                {hidden, c.n_ff}) &&
         b.Take(d.up, p + "ffn_up.weight", Kind::kMatrix, {hidden, c.n_ff}) &&
         b.Take(d.down, p + "ffn_down.weight", Kind::kMatrix, {c.n_ff, hidden});
}

bool BindLayer(const LingConfig& c, Binder& b,
               core::GgufReader const* /*reader*/, std::uint32_t il,
               LingLayerWeights& l) {
  const std::string p = "blk." + std::to_string(il) + ".";
  l.is_kda = c.IsKda(il);
  l.is_dense = il < c.n_dense_lead && il < c.n_layer;
  if (!b.Take(l.attn_norm, p + "attn_norm.weight", Kind::kFloat,
              {c.hidden_size}) ||
      !b.Take(l.ffn_norm, p + "ffn_norm.weight", Kind::kFloat,
              {c.hidden_size})) {
    return false;
  }
  if (l.is_kda) {
    if (!BindKda(c, b, p, l.kda)) {
      return false;
    }
  } else {
    if (!BindMla(c, b, p, l.mla)) {
      return false;
    }
  }
  if (l.is_dense) {
    return BindDense(c, b, p, l.dense);
  }
  return BindMoe(c, b, p, l.moe);
}

}  // namespace

std::optional<LingWeights> LingWeights::Bind(const core::GgufReader& reader,
                                             std::string* why) {
  LingWeights w;
  if (!ParseLingConfig(reader, &w.config, why)) {
    return std::nullopt;
  }
  Binder b(reader);
  const auto& c = w.config;
  if (!b.Take(w.token_embd, "token_embd.weight", Kind::kMatrix,
              {c.hidden_size, c.vocab_size}) ||
      !b.Take(w.output_norm, "output_norm.weight", Kind::kFloat,
              {c.hidden_size})) {
    if (why != nullptr) {
      *why = b.why();
    }
    return std::nullopt;
  }
  if (!b.Take(w.output, "output.weight", Kind::kMatrix,
              {c.hidden_size, c.vocab_size}, true)) {
    if (why != nullptr) {
      *why = b.why();
    }
    return std::nullopt;
  }
  if (!w.output) {
    w.output = w.token_embd;
  }

  w.layers.resize(c.n_layer);
  for (std::uint32_t il = 0; il < c.n_layer; ++il) {
    if (!BindLayer(c, b, &reader, il, w.layers[il])) {
      if (why != nullptr) {
        *why = b.why();
      }
      return std::nullopt;
    }
  }
  if (c.n_nextn == 1) {
    LingMtpWeights mtp;
    const std::uint32_t il = c.n_layer;
    const std::string p = "blk." + std::to_string(il) + ".";
    if (!BindLayer(c, b, &reader, il, mtp.layer) ||
        !b.Take(mtp.eh_proj, p + "nextn.eh_proj.weight", Kind::kMatrix,
                {2 * c.hidden_size, c.hidden_size}) ||
        !b.Take(mtp.enorm, p + "nextn.enorm.weight", Kind::kFloat,
                {c.hidden_size}) ||
        !b.Take(mtp.hnorm, p + "nextn.hnorm.weight", Kind::kFloat,
                {c.hidden_size}) ||
        !b.Take(mtp.layer_out_norm, p + "layer_output_norm.weight",
                Kind::kFloat, {c.hidden_size})) {
      if (why != nullptr) {
        *why = b.why();
      }
      return std::nullopt;
    }
    w.mtp = std::move(mtp);
  }
  if (!b.CheckAllClaimed()) {
    if (why != nullptr) {
      *why = b.why();
    }
    return std::nullopt;
  }
  w.widened = b.TakeWidened();
  return w;
}

void ForEachTensor(
    const LingWeights& w,
    const std::function<void(const std::string&, const LingTensor&)>& fn) {
  fn("token_embd.weight", w.token_embd);
  fn("output_norm.weight", w.output_norm);
  if (w.output.data != w.token_embd.data) {
    fn("output.weight", w.output);
  }
  for (std::uint32_t il = 0; il < w.layers.size(); ++il) {
    const auto& l = w.layers[il];
    const std::string p = "blk." + std::to_string(il) + ".";
    fn(p + "attn_norm.weight", l.attn_norm);
    fn(p + "ffn_norm.weight", l.ffn_norm);
    if (l.is_kda) {
      const auto& k = l.kda;
      fn(p + "attn_q.weight", k.attn_q);
      fn(p + "attn_k.weight", k.attn_k);
      fn(p + "attn_v.weight", k.attn_v);
      fn(p + "ssm_conv1d_q.weight", k.conv_q);
      fn(p + "ssm_conv1d_k.weight", k.conv_k);
      fn(p + "ssm_conv1d_v.weight", k.conv_v);
      fn(p + "ssm_f_a.weight", k.f_a);
      fn(p + "ssm_beta.weight", k.beta);
      fn(p + "ssm_a", k.ssm_a);
      fn(p + "ssm_dt.bias", k.ssm_dt);
      fn(p + "ssm_g_a.weight", k.g_a);
      fn(p + "ssm_norm.weight", k.o_norm);
      fn(p + "attn_output.weight", k.attn_output);
    } else {
      const auto& m = l.mla;
      if (m.attn_q) {
        fn(p + "attn_q.weight", m.attn_q);
      } else {
        fn(p + "attn_q_a.weight", m.q_a);
        fn(p + "attn_q_a_norm.weight", m.q_a_norm);
        fn(p + "attn_q_b.weight", m.q_b);
      }
      fn(p + "attn_kv_a_mqa.weight", m.kv_a_mqa);
      fn(p + "attn_kv_a_norm.weight", m.kv_a_norm);
      fn(p + "attn_k_b.weight", m.k_b);
      fn(p + "attn_v_b.weight", m.v_b);
      fn(p + "attn_gate.weight", m.gate);
      fn(p + "attn_output.weight", m.attn_output);
    }
    if (l.is_dense) {
      fn(p + "ffn_gate.weight", l.dense.gate);
      fn(p + "ffn_up.weight", l.dense.up);
      fn(p + "ffn_down.weight", l.dense.down);
    } else {
      const auto& m = l.moe;
      fn(p + "ffn_gate_inp.weight", m.gate_inp);
      fn(p + "exp_probs_b.bias", m.exp_probs_b);
      fn(p + "ffn_gate_exps.weight", m.gate_exps);
      fn(p + "ffn_up_exps.weight", m.up_exps);
      fn(p + "ffn_down_exps.weight", m.down_exps);
      fn(p + "ffn_gate_shexp.weight", m.gate_shexp);
      fn(p + "ffn_up_shexp.weight", m.up_shexp);
      fn(p + "ffn_down_shexp.weight", m.down_shexp);
    }
  }
  if (w.mtp.has_value()) {
    const auto& m = *w.mtp;
    const std::uint32_t il = static_cast<std::uint32_t>(w.layers.size());
    const std::string p = "blk." + std::to_string(il) + ".";
    fn(p + "attn_norm.weight", m.layer.attn_norm);
    fn(p + "ffn_norm.weight", m.layer.ffn_norm);
    const auto& a = m.layer.mla;
    if (a.attn_q) {
      fn(p + "attn_q.weight", a.attn_q);
    } else {
      fn(p + "attn_q_a.weight", a.q_a);
      fn(p + "attn_q_a_norm.weight", a.q_a_norm);
      fn(p + "attn_q_b.weight", a.q_b);
    }
    fn(p + "attn_kv_a_mqa.weight", a.kv_a_mqa);
    fn(p + "attn_kv_a_norm.weight", a.kv_a_norm);
    fn(p + "attn_k_b.weight", a.k_b);
    fn(p + "attn_v_b.weight", a.v_b);
    fn(p + "attn_gate.weight", a.gate);
    fn(p + "attn_output.weight", a.attn_output);
    const auto& o = m.layer.moe;
    fn(p + "ffn_gate_inp.weight", o.gate_inp);
    fn(p + "exp_probs_b.bias", o.exp_probs_b);
    fn(p + "ffn_gate_exps.weight", o.gate_exps);
    fn(p + "ffn_up_exps.weight", o.up_exps);
    fn(p + "ffn_down_exps.weight", o.down_exps);
    fn(p + "ffn_gate_shexp.weight", o.gate_shexp);
    fn(p + "ffn_up_shexp.weight", o.up_shexp);
    fn(p + "ffn_down_shexp.weight", o.down_shexp);
    fn(p + "nextn.eh_proj.weight", m.eh_proj);
    fn(p + "nextn.enorm.weight", m.enorm);
    fn(p + "nextn.hnorm.weight", m.hnorm);
    fn(p + "layer_output_norm.weight", m.layer_out_norm);
  }
}

void ForEachTensorMutable(
    LingWeights& w,
    const std::function<void(const std::string&, LingTensor&)>& fn) {
  fn("token_embd.weight", w.token_embd);
  fn("output_norm.weight", w.output_norm);
  fn("output.weight", w.output);
  for (std::uint32_t il = 0; il < w.layers.size(); ++il) {
    auto& l = w.layers[il];
    const std::string p = "blk." + std::to_string(il) + ".";
    fn(p + "attn_norm.weight", l.attn_norm);
    fn(p + "ffn_norm.weight", l.ffn_norm);
    if (l.is_kda) {
      auto& k = l.kda;
      fn(p + "attn_q.weight", k.attn_q);
      fn(p + "attn_k.weight", k.attn_k);
      fn(p + "attn_v.weight", k.attn_v);
      fn(p + "ssm_conv1d_q.weight", k.conv_q);
      fn(p + "ssm_conv1d_k.weight", k.conv_k);
      fn(p + "ssm_conv1d_v.weight", k.conv_v);
      fn(p + "ssm_f_a.weight", k.f_a);
      fn(p + "ssm_beta.weight", k.beta);
      fn(p + "ssm_a", k.ssm_a);
      fn(p + "ssm_dt.bias", k.ssm_dt);
      fn(p + "ssm_g_a.weight", k.g_a);
      fn(p + "ssm_norm.weight", k.o_norm);
      fn(p + "attn_output.weight", k.attn_output);
    } else {
      auto& m = l.mla;
      if (m.attn_q) {
        fn(p + "attn_q.weight", m.attn_q);
      } else {
        fn(p + "attn_q_a.weight", m.q_a);
        fn(p + "attn_q_a_norm.weight", m.q_a_norm);
        fn(p + "attn_q_b.weight", m.q_b);
      }
      fn(p + "attn_kv_a_mqa.weight", m.kv_a_mqa);
      fn(p + "attn_kv_a_norm.weight", m.kv_a_norm);
      fn(p + "attn_k_b.weight", m.k_b);
      fn(p + "attn_v_b.weight", m.v_b);
      fn(p + "attn_gate.weight", m.gate);
      fn(p + "attn_output.weight", m.attn_output);
    }
    if (l.is_dense) {
      fn(p + "ffn_gate.weight", l.dense.gate);
      fn(p + "ffn_up.weight", l.dense.up);
      fn(p + "ffn_down.weight", l.dense.down);
    } else {
      auto& m = l.moe;
      fn(p + "ffn_gate_inp.weight", m.gate_inp);
      fn(p + "exp_probs_b.bias", m.exp_probs_b);
      fn(p + "ffn_gate_exps.weight", m.gate_exps);
      fn(p + "ffn_up_exps.weight", m.up_exps);
      fn(p + "ffn_down_exps.weight", m.down_exps);
      fn(p + "ffn_gate_shexp.weight", m.gate_shexp);
      fn(p + "ffn_up_shexp.weight", m.up_shexp);
      fn(p + "ffn_down_shexp.weight", m.down_shexp);
    }
  }
  if (w.mtp.has_value()) {
    auto& m = *w.mtp;
    const std::uint32_t il = static_cast<std::uint32_t>(w.layers.size());
    const std::string p = "blk." + std::to_string(il) + ".";
    fn(p + "attn_norm.weight", m.layer.attn_norm);
    fn(p + "ffn_norm.weight", m.layer.ffn_norm);
    auto& a = m.layer.mla;
    if (a.attn_q) {
      fn(p + "attn_q.weight", a.attn_q);
    } else {
      fn(p + "attn_q_a.weight", a.q_a);
      fn(p + "attn_q_a_norm.weight", a.q_a_norm);
      fn(p + "attn_q_b.weight", a.q_b);
    }
    fn(p + "attn_kv_a_mqa.weight", a.kv_a_mqa);
    fn(p + "attn_kv_a_norm.weight", a.kv_a_norm);
    fn(p + "attn_k_b.weight", a.k_b);
    fn(p + "attn_v_b.weight", a.v_b);
    fn(p + "attn_gate.weight", a.gate);
    fn(p + "attn_output.weight", a.attn_output);
    auto& o = m.layer.moe;
    fn(p + "ffn_gate_inp.weight", o.gate_inp);
    fn(p + "exp_probs_b.bias", o.exp_probs_b);
    fn(p + "ffn_gate_exps.weight", o.gate_exps);
    fn(p + "ffn_up_exps.weight", o.up_exps);
    fn(p + "ffn_down_exps.weight", o.down_exps);
    fn(p + "ffn_gate_shexp.weight", o.gate_shexp);
    fn(p + "ffn_up_shexp.weight", o.up_shexp);
    fn(p + "ffn_down_shexp.weight", o.down_shexp);
    fn(p + "nextn.eh_proj.weight", m.eh_proj);
    fn(p + "nextn.enorm.weight", m.enorm);
    fn(p + "nextn.hnorm.weight", m.hnorm);
    fn(p + "layer_output_norm.weight", m.layer_out_norm);
  }
}

std::string Summarize(const LingWeights& w) {
  std::map<GgmlType, std::uint64_t> count_by_type;
  std::map<GgmlType, std::uint64_t> bytes_by_type;
  std::size_t tensor_count = 0;
  std::uint64_t total_bytes = 0;
  ForEachTensor(w, [&](const std::string&, const LingTensor& t) {
    ++tensor_count;
    ++count_by_type[t.type];
    bytes_by_type[t.type] += t.size_bytes;
    total_bytes += t.size_bytes;
  });
  const auto& c = w.config;
  std::ostringstream out;
  out << "Ling-3.2-air weights: " << tensor_count << " tensors, "
      << (static_cast<double>(total_bytes) / (1ULL << 30)) << " GiB\n";
  for (const auto& [type, count] : count_by_type) {
    out << "  " << TypeName(type) << ": " << count << " tensors, "
        << (static_cast<double>(bytes_by_type[type]) / (1ULL << 30))
        << " GiB\n";
  }
  std::uint32_t kda_layers = 0;
  std::uint32_t mla_layers = 0;
  for (std::uint32_t il = 0; il < c.n_layer; ++il) {
    if (c.IsKda(il)) {
      ++kda_layers;
    } else {
      ++mla_layers;
    }
  }
  out << "  trunk: " << c.n_layer << " layers (" << kda_layers << " KDA + "
      << mla_layers << " MLA), " << c.n_dense_lead << " dense lead layers, "
      << c.n_expert << " experts top-" << c.n_expert_used << " + 1 shared\n";
  out << "  hidden " << c.hidden_size << ", heads " << c.n_head << ", vocab "
      << c.vocab_size << ", q_lora_rank " << c.q_lora_rank << ", kv_lora_rank "
      << c.kv_lora_rank << "\n";
  out << "  rope: dim " << c.rope_dim << ", theta " << c.rope_freq_base << ", "
      << (c.mrope ? "M-RoPE" : "RoPE");
  if (c.mrope) {
    out << " sections [" << c.rope_sections[0] << ", " << c.rope_sections[1]
        << ", " << c.rope_sections[2] << ", " << c.rope_sections[3] << "]";
  }
  if (c.yarn) {
    out << ", YaRN scale " << (1.0F / c.rope_freq_scale) << " orig "
        << c.rope_orig_ctx;
  }
  out << "\n";
  out << "  MTP: "
      << (w.mtp.has_value() ? "bound (1 MLA+MoE layer, shared "
                              "output head)"
                            : "none")
      << "\n";
  out << "  KDA state F32: " << kda_layers << " layers x " << c.n_head
      << " heads x " << c.kda_head_dim << "x" << c.kda_head_dim << " = "
      << (static_cast<double>(kda_layers) * c.n_head * c.kda_head_dim *
          c.kda_head_dim * sizeof(float) / (1024.0 * 1024.0))
      << " MiB\n";
  return out.str();
}

}  // namespace gufo::models::ling32_air
