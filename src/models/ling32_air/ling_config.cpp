#include "src/models/ling32_air/ling_config.hpp"

#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace gufo::models::ling32_air {
namespace {

class Checker {
public:
  explicit Checker(const core::GgufReader& reader) : reader_(reader) {}

  [[nodiscard]] bool ok() const noexcept { return why_.empty(); }
  [[nodiscard]] const std::string& why() const noexcept { return why_; }

  void Fail(std::string message) {
    if (why_.empty()) {
      why_ = std::move(message);
    }
  }

  [[nodiscard]] bool Have(std::string_view key) const {
    return reader_.FindMetadata(key) != nullptr;
  }

  bool Uint(std::string_view key, std::uint32_t* out, bool required = true) {
    const auto value = reader_.GetMetadataUint32(key);
    if (!value) {
      if (required) {
        Fail(std::string(key) + " is missing or not a uint32");
      }
      return false;
    }
    *out = *value;
    return true;
  }

  bool Uint64(std::string_view key, std::uint64_t* out) {
    const auto value = reader_.GetMetadataUint64(key);
    if (!value) {
      Fail(std::string(key) + " is missing or not an integer");
      return false;
    }
    *out = *value;
    return true;
  }

  bool Float(std::string_view key, float* out, bool required = true) {
    const auto value = reader_.GetMetadataFloat32(key);
    if (!value) {
      if (required) {
        Fail(std::string(key) + " is missing or not a float");
      }
      return false;
    }
    *out = *value;
    return true;
  }

  bool Bool(std::string_view key, bool* out) {
    const auto value = reader_.GetMetadataBool(key);
    if (!value) {
      Fail(std::string(key) + " is missing or not a bool");
      return false;
    }
    *out = *value;
    return true;
  }

  bool String(std::string_view key, std::string* out, bool required = true) {
    const auto value = reader_.GetMetadataString(key);
    if (!value) {
      if (required) {
        Fail(std::string(key) + " is missing or not a string");
      }
      return false;
    }
    *out = std::string(*value);
    return true;
  }

  /// An integer array, accepting either storage width.
  bool UintArray(std::string_view key, std::vector<std::uint64_t>* out,
                 bool required = true) {
    const auto* meta = reader_.FindMetadata(key);
    if (meta == nullptr) {
      if (required) {
        Fail(std::string(key) + " is missing");
      }
      return false;
    }
    if (const auto* values =
            std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
      *out = *values;
      return true;
    }
    if (const auto* values =
            std::get_if<std::vector<std::int64_t>>(&meta->value)) {
      out->clear();
      for (const auto value : *values) {
        if (value < 0) {
          Fail(std::string(key) + " has a negative entry");
          return false;
        }
        out->push_back(static_cast<std::uint64_t>(value));
      }
      return true;
    }
    Fail(std::string(key) + " is not an integer array");
    return false;
  }

  /// A float array (GGUF float arrays widen to double in the reader).
  bool FloatArray(std::string_view key, std::vector<float>* out,
                  bool required = true) {
    const auto* meta = reader_.FindMetadata(key);
    if (meta == nullptr) {
      if (required) {
        Fail(std::string(key) + " is missing");
      }
      return false;
    }
    out->clear();
    if (const auto* values = std::get_if<std::vector<double>>(&meta->value)) {
      out->reserve(values->size());
      for (const auto value : *values) {
        out->push_back(static_cast<float>(value));
      }
      return true;
    }
    if (const auto* values =
            std::get_if<std::vector<std::int64_t>>(&meta->value)) {
      out->reserve(values->size());
      for (const auto value : *values) {
        out->push_back(static_cast<float>(value));
      }
      return true;
    }
    if (const auto* values =
            std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
      out->reserve(values->size());
      for (const auto value : *values) {
        out->push_back(static_cast<float>(value));
      }
      return true;
    }
    Fail(std::string(key) + " is not a numeric array");
    return false;
  }

private:
  const core::GgufReader& reader_;
  std::string why_;
};

}  // namespace

bool ParseLingConfig(const core::GgufReader& reader, LingConfig* out,
                     std::string* why) {
  LingConfig c;
  Checker check(reader);
  const auto arch = reader.GetMetadataString("general.architecture");
  if (!arch || *arch != "bailingmoe3") {
    check.Fail("general.architecture is not bailingmoe3");
  }
  const std::string p = "bailingmoe3.";

  check.Uint(p + "block_count", &c.block_count);
  check.Uint(p + "embedding_length", &c.hidden_size);
  check.Uint(p + "vocab_size", &c.vocab_size);
  check.Uint(p + "attention.head_count", &c.n_head);
  check.Float(p + "attention.layer_norm_rms_epsilon", &c.rms_eps);

  check.Uint(p + "kda.head_dim", &c.kda_head_dim);
  check.Uint(p + "ssm.conv_kernel", &c.ssm_conv_kernel);
  check.Float(p + "kda.gate_lower_bound", &c.kda_gate_lower_bound);
  check.Bool(p + "kda.safe_gate", &c.kda_safe_gate);

  check.Uint(p + "attention.kv_lora_rank", &c.kv_lora_rank);
  std::uint32_t q_lora = 0;
  check.Uint(p + "attention.q_lora_rank", &q_lora, false);
  c.q_lora_rank = q_lora;
  std::uint32_t key_length = 0;
  std::uint32_t key_length_mla = 0;
  std::uint32_t value_length = 0;
  std::uint32_t value_length_mla = 0;
  check.Uint(p + "attention.key_length", &key_length);
  check.Uint(p + "attention.key_length_mla", &key_length_mla);
  check.Uint(p + "attention.value_length", &value_length);
  check.Uint(p + "attention.value_length_mla", &value_length_mla);
  c.v_head_dim = value_length_mla;

  check.Uint(p + "feed_forward_length", &c.n_ff);
  check.Uint(p + "expert_count", &c.n_expert);
  check.Uint(p + "expert_used_count", &c.n_expert_used);
  check.Uint(p + "expert_feed_forward_length", &c.n_ff_exp);
  check.Uint(p + "expert_shared_feed_forward_length", &c.n_ff_shexp);
  std::uint32_t shared_count = 0;
  check.Uint(p + "expert_shared_count", &shared_count);
  if (shared_count != 1) {
    check.Fail("expert_shared_count must be 1, found " +
               std::to_string(shared_count));
  }
  check.Uint(p + "expert_group_count", &c.n_group);
  check.Uint(p + "expert_group_used_count", &c.n_group_used);
  check.Uint(p + "expert_gating_func", &c.expert_gating_func);
  check.Float(p + "expert_weights_scale", &c.expert_weights_scale);
  check.Bool(p + "expert_weights_norm", &c.expert_weights_norm);
  check.Uint(p + "leading_dense_block_count", &c.n_dense_lead);

  std::uint32_t nextn = 0;
  check.Uint(p + "nextn_predict_layers", &nextn, false);
  if (nextn > 1) {
    check.Fail("nextn_predict_layers " + std::to_string(nextn) +
               " is not supported (only 0 or 1)");
  }
  c.n_nextn = nextn;
  if (c.block_count <= c.n_nextn) {
    check.Fail("block_count " + std::to_string(c.block_count) +
               " does not exceed nextn_predict_layers");
  } else {
    c.n_layer = c.block_count - c.n_nextn;
  }

  // RoPE / M-RoPE / YaRN.
  check.Uint(p + "rope.dimension_count", &c.rope_dim);
  check.Float(p + "rope.freq_base", &c.rope_freq_base);
  std::vector<std::uint64_t> section_values;
  if (check.UintArray(p + "rope.dimension_sections", &section_values, false)) {
    if (section_values.size() != 4) {
      check.Fail("rope.dimension_sections has " +
                 std::to_string(section_values.size()) + " entries");
    } else {
      for (std::size_t i = 0; i < 4; ++i) {
        c.rope_sections[i] = static_cast<std::uint32_t>(section_values[i]);
      }
      c.mrope = c.rope_sections[0] > 0 && c.rope_sections[1] > 0;
    }
  }
  std::string scaling_type;
  if (check.String(p + "rope.scaling.type", &scaling_type, false)) {
    if (scaling_type == "yarn") {
      c.yarn = true;
      std::uint32_t orig = 0;
      check.Uint(p + "rope.scaling.original_context_length", &orig);
      c.rope_orig_ctx = orig;
      if (check.Have(p + "rope.scaling.factor")) {
        float factor = 1.0F;
        check.Float(p + "rope.scaling.factor", &factor);
        if (!(factor > 0.0F)) {
          check.Fail("rope.scaling.factor must be positive");
        } else {
          c.rope_freq_scale = 1.0F / factor;
        }
      }
      if (!check.Have(p + "rope.scaling.factor")) {
        check.Fail("yarn scaling requires rope.scaling.factor");
      }
      // llama.cpp derives the remaining YaRN defaults from the factor and
      // the original context; the metadata carries only factor/orig/type.
      c.yarn_ext_factor = 1.0F;
      c.yarn_attn_factor = 1.0F;
      c.yarn_beta_fast = 32.0F;
      c.yarn_beta_slow = 1.0F;
    } else if (scaling_type != "none" && scaling_type != "linear") {
      check.Fail("unsupported rope scaling type " + scaling_type);
    }
  } else {
    c.rope_freq_scale = 1.0F;
  }

  // Per-layer routing kinds.
  std::vector<std::uint64_t> head_kv;
  if (check.UintArray(p + "attention.head_count_kv", &head_kv)) {
    if (head_kv.size() != c.block_count) {
      check.Fail("attention.head_count_kv has " +
                 std::to_string(head_kv.size()) + " entries, expected " +
                 std::to_string(c.block_count));
    } else {
      c.head_count_kv.reserve(head_kv.size());
      for (const auto value : head_kv) {
        if (value != 0 && value != 1) {
          check.Fail("attention.head_count_kv entry " + std::to_string(value) +
                     " is neither KDA (0) nor MLA (1)");
          break;
        }
        c.head_count_kv.push_back(static_cast<std::uint32_t>(value));
      }
    }
  }

  // Geometric consistency against the MLA/KDA equations.
  if (c.rope_dim == 0 || c.rope_dim >= key_length_mla) {
    check.Fail("rope.dimension_count " + std::to_string(c.rope_dim) +
               " does not fit key_length_mla " +
               std::to_string(key_length_mla));
  } else {
    c.qk_rope_dim = c.rope_dim;
    c.qk_nope_dim = key_length_mla - c.rope_dim;
  }
  if (key_length != c.kv_lora_rank + c.rope_dim) {
    check.Fail("attention.key_length " + std::to_string(key_length) +
               " != kv_lora_rank + rope_dim (" +
               std::to_string(c.kv_lora_rank + c.rope_dim) + ")");
  }
  if (value_length != c.v_head_dim) {
    check.Fail("attention.value_length differs from value_length_mla");
  }
  if (c.head_count_kv.size() == c.block_count) {
    for (std::uint32_t il = 0; il < c.block_count; ++il) {
      const bool kda = c.head_count_kv[il] == 0;
      if (kda && (c.kda_head_dim == 0 || c.ssm_conv_kernel == 0)) {
        check.Fail("KDA layer " + std::to_string(il) +
                   " requires kda.head_dim and ssm.conv_kernel");
        break;
      }
      if (!kda && c.kv_lora_rank == 0) {
        check.Fail("MLA layer " + std::to_string(il) +
                   " requires attention.kv_lora_rank");
        break;
      }
    }
  }
  if (c.n_group == 0 || c.n_expert % c.n_group != 0) {
    check.Fail("expert_count " + std::to_string(c.n_expert) +
               " is not divisible by expert_group_count " +
               std::to_string(c.n_group));
  }
  if (c.n_group_used == 0 || c.n_group_used > c.n_group) {
    check.Fail("expert_group_used_count out of range");
  }
  if (c.n_expert_used == 0 || c.n_expert_used > c.n_expert) {
    check.Fail("expert_used_count out of range");
  }
  if (c.expert_gating_func != 2) {
    check.Fail("expert_gating_func " + std::to_string(c.expert_gating_func) +
               " is not sigmoid (2)");
  }
  if (!c.expert_weights_norm) {
    check.Fail("expert_weights_norm must be true");
  }
  if (c.kda_safe_gate != true || c.kda_gate_lower_bound >= 0.0F) {
    check.Fail("KDA safe gate with a negative lower bound is required");
  }
  if (c.n_dense_lead > c.n_layer) {
    check.Fail("leading_dense_block_count exceeds the trunk layer count");
  }
  if (!c.head_count_kv.empty() && c.head_count_kv.size() == c.block_count) {
    for (std::uint32_t il = c.n_layer; il < c.block_count; ++il) {
      if (c.head_count_kv[il] == 0) {
        check.Fail("MTP layer " + std::to_string(il) + " must be MLA");
      }
    }
  }
  if (c.rope_dim > 0 && c.mrope) {
    const std::uint32_t sum = c.rope_sections[0] + c.rope_sections[1] +
                              c.rope_sections[2] + c.rope_sections[3];
    if (sum != c.rope_dim / 2) {
      check.Fail("rope.dimension_sections sum " + std::to_string(sum) +
                 " != rope_dim/2 (" + std::to_string(c.rope_dim / 2) + ")");
    }
  }
  if (!check.Have(p + "swiglu_clamp_exp")) {
    c.swiglu_clamp_exp.assign(c.block_count, 0.0F);
  } else if (check.FloatArray(p + "swiglu_clamp_exp", &c.swiglu_clamp_exp) &&
             c.swiglu_clamp_exp.size() != c.block_count) {
    check.Fail("swiglu_clamp_exp has " +
               std::to_string(c.swiglu_clamp_exp.size()) + " entries");
  }
  if (!check.Have(p + "swiglu_clamp_shexp")) {
    c.swiglu_clamp_shexp.assign(c.block_count, 0.0F);
  } else if (check.FloatArray(p + "swiglu_clamp_shexp",
                              &c.swiglu_clamp_shexp) &&
             c.swiglu_clamp_shexp.size() != c.block_count) {
    check.Fail("swiglu_clamp_shexp has " +
               std::to_string(c.swiglu_clamp_shexp.size()) + " entries");
  }

  if (!check.ok()) {
    if (why != nullptr) {
      *why = check.why();
    }
    return false;
  }
  if (out != nullptr) {
    *out = std::move(c);
  }
  return true;
}

}  // namespace gufo::models::ling32_air
