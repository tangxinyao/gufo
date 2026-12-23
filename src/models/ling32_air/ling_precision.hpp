#pragma once

#include <cstdint>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::ling32_air {

/// Precision choice for one group of experimental projections. The production
/// default is always `kExact`; the other values are opt-in only.
enum class LingPrecisionChoice : std::uint32_t {
  kExact = 0,
  kWmmaInt8 = 1,
  kWmmaFp16 = 2,
  kSelective = 3,
};

/// Classification used by the experimental precision policy and dispatch
/// statistics. Router, LM head and MTP stay Exact in the policy.
enum class LingProjectionClass : std::uint32_t {
  kDenseFfn = 0,
  kKdaInput = 1,
  kKdaGate = 2,
  kKdaOutput = 3,
  kMlaQuery = 4,
  kMlaKv = 5,
  kMlaGate = 6,
  kMlaOutput = 7,
  kSharedExpert = 8,
  kRouter = 9,
  kLmHead = 10,
  kMtp = 11,
};

inline constexpr std::uint32_t kLingDenseClassCount = 9;

[[nodiscard]] constexpr bool IsDenseProjectionClass(
    LingProjectionClass cls) noexcept {
  return static_cast<std::uint32_t>(cls) < kLingDenseClassCount;
}

[[nodiscard]] constexpr std::uint32_t DenseClassBit(
    LingProjectionClass cls) noexcept {
  return IsDenseProjectionClass(cls) ? (1U << static_cast<std::uint32_t>(cls))
                                     : 0U;
}

[[nodiscard]] inline std::string_view LingProjectionClassName(
    LingProjectionClass cls) noexcept {
  switch (cls) {
    case LingProjectionClass::kDenseFfn:
      return "dense-ffn";
    case LingProjectionClass::kKdaInput:
      return "kda-input";
    case LingProjectionClass::kKdaGate:
      return "kda-gate";
    case LingProjectionClass::kKdaOutput:
      return "kda-output";
    case LingProjectionClass::kMlaQuery:
      return "mla-query";
    case LingProjectionClass::kMlaKv:
      return "mla-kv";
    case LingProjectionClass::kMlaGate:
      return "mla-gate";
    case LingProjectionClass::kMlaOutput:
      return "mla-output";
    case LingProjectionClass::kSharedExpert:
      return "shared-expert";
    case LingProjectionClass::kRouter:
      return "router";
    case LingProjectionClass::kLmHead:
      return "lm-head";
    case LingProjectionClass::kMtp:
      return "mtp";
  }
  return "unknown";
}

[[nodiscard]] inline std::optional<LingProjectionClass>
ParseLingProjectionClass(std::string_view name) {
  if (name == "dense-ffn")
    return LingProjectionClass::kDenseFfn;
  if (name == "kda-input")
    return LingProjectionClass::kKdaInput;
  if (name == "kda-gate")
    return LingProjectionClass::kKdaGate;
  if (name == "kda-output")
    return LingProjectionClass::kKdaOutput;
  if (name == "mla-query")
    return LingProjectionClass::kMlaQuery;
  if (name == "mla-kv")
    return LingProjectionClass::kMlaKv;
  if (name == "mla-gate")
    return LingProjectionClass::kMlaGate;
  if (name == "mla-output")
    return LingProjectionClass::kMlaOutput;
  if (name == "shared-expert")
    return LingProjectionClass::kSharedExpert;
  return std::nullopt;
}

/// Comma-separated dense projection class names to force Exact while the
/// dense policy is active. `all` selects every dense class.
inline bool ParseLingExactClasses(std::string_view text, std::uint32_t* mask,
                                  std::string* error) {
  std::uint32_t out = 0;
  std::stringstream ss{std::string(text)};
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (item.empty())
      continue;
    if (item == "all") {
      out = (1U << kLingDenseClassCount) - 1U;
      continue;
    }
    auto cls = ParseLingProjectionClass(item);
    if (!cls || !IsDenseProjectionClass(*cls)) {
      if (error != nullptr)
        *error = "unknown dense projection class '" + item + "'";
      return false;
    }
    out |= DenseClassBit(*cls);
  }
  *mask = out;
  return true;
}

/// Comma-separated layer selectors. Each item is `N`, `N-M`, `first:K` or
/// `last:K`. `last:0` is rejected. Results are stored in a 64-bit mask for
/// prefix support; `first`/`last` are expanded with the model layer count by
/// the caller when needed, so they are returned separately.
struct LingLayerSelector {
  std::uint64_t mask = 0;
  std::uint32_t first = 0;
  std::uint32_t last = 0;
};

inline bool ParseLingLayerSelector(std::string_view text,
                                   LingLayerSelector* out, std::string* error) {
  out->mask = 0;
  out->first = 0;
  out->last = 0;
  std::stringstream ss{std::string(text)};
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (item.empty())
      continue;
    if (item == "none")
      continue;
    const auto colon = item.find(':');
    if (colon != std::string::npos) {
      const auto kind = item.substr(0, colon);
      const auto count_text = item.substr(colon + 1);
      unsigned long count = 0;
      try {
        count = std::stoul(count_text);
      } catch (...) {
        if (error != nullptr)
          *error = "invalid layer selector '" + item + "'";
        return false;
      }
      if (kind == "first") {
        out->first = static_cast<std::uint32_t>(count);
        continue;
      }
      if (kind == "last") {
        out->last = static_cast<std::uint32_t>(count);
        continue;
      }
      if (error != nullptr)
        *error = "unknown layer selector '" + item + "'";
      return false;
    }
    const auto dash = item.find('-');
    unsigned long lo = 0, hi = 0;
    try {
      if (dash == std::string::npos) {
        lo = hi = std::stoul(item);
      } else {
        lo = std::stoul(item.substr(0, dash));
        hi = std::stoul(item.substr(dash + 1));
      }
    } catch (...) {
      if (error != nullptr)
        *error = "invalid layer selector '" + item + "'";
      return false;
    }
    if (hi < lo || hi >= 64) {
      if (error != nullptr)
        *error = "layer selector out of range '" + item + "'";
      return false;
    }
    for (unsigned long il = lo; il <= hi; ++il)
      out->mask |= (std::uint64_t{1} << il);
  }
  return true;
}

/// Module-level experimental precision policy for Ling-3.2-air prefill.
/// Router, LM head, MLA attention, KDA recurrence and routed gate/up stay
/// Exact; only the listed projection groups can opt into WMMA.
struct LingPrecisionPolicy {
  LingPrecisionChoice dense_projections = LingPrecisionChoice::kExact;
  LingPrecisionChoice expert_down = LingPrecisionChoice::kExact;
  // Dense projection classes forced to Exact while dense WMMA is active.
  std::uint32_t dense_exact_class_mask = 0;
  // Trunk-layer selectors forced to Exact for dense WMMA and expert down.
  LingLayerSelector dense_exact_layers;
  LingLayerSelector expert_exact_layers;
  std::uint32_t selective_min_rows = 64;
  std::uint32_t expert_selective_min_rows = 64;
  // With `expert_down == kSelective`, choose FP16 WMMA instead of the
  // Phase 5A INT8 WMMA default.
  bool expert_down_selective_fp16 = false;

  [[nodiscard]] bool IsExact() const noexcept {
    return dense_projections == LingPrecisionChoice::kExact &&
           expert_down == LingPrecisionChoice::kExact;
  }

  /// True when a dense projection in `cls` at trunk layer `layer` should use
  /// the dense WMMA policy (before type/shape checks).
  [[nodiscard]] bool DenseClassEnabled(
      LingProjectionClass cls, std::uint32_t layer,
      std::uint32_t trunk_layers) const noexcept {
    if (dense_projections == LingPrecisionChoice::kExact)
      return false;
    if (!IsDenseProjectionClass(cls))
      return false;
    if ((dense_exact_class_mask & DenseClassBit(cls)) != 0)
      return false;
    if (layer < dense_exact_layers.first)
      return false;
    if (dense_exact_layers.last != 0 &&
        layer + dense_exact_layers.last >= trunk_layers)
      return false;
    if (layer < 64 &&
        (dense_exact_layers.mask & (std::uint64_t{1} << layer)) != 0)
      return false;
    return true;
  }

  [[nodiscard]] bool ExpertDownLayerEnabled(
      std::uint32_t layer, std::uint32_t trunk_layers) const noexcept {
    if (expert_down == LingPrecisionChoice::kExact)
      return false;
    if (layer < expert_exact_layers.first)
      return false;
    if (expert_exact_layers.last != 0 &&
        layer + expert_exact_layers.last >= trunk_layers)
      return false;
    if (layer < 64 &&
        (expert_exact_layers.mask & (std::uint64_t{1} << layer)) != 0)
      return false;
    return true;
  }

  [[nodiscard]] std::string Canonical() const {
    const auto name = [](LingPrecisionChoice c) {
      switch (c) {
        case LingPrecisionChoice::kExact:
          return "exact";
        case LingPrecisionChoice::kWmmaInt8:
          return "wmma-int8";
        case LingPrecisionChoice::kWmmaFp16:
          return "wmma-fp16";
        case LingPrecisionChoice::kSelective:
          return "selective";
      }
      return "unknown";
    };
    std::ostringstream out;
    out << "dense=" << name(dense_projections)
        << ",expert_down=" << name(expert_down);
    const auto append_selector = [&](const char* tag,
                                     const LingLayerSelector& sel) {
      if (sel.mask == 0 && sel.first == 0 && sel.last == 0)
        return;
      out << "," << tag << "=";
      bool need_comma = false;
      if (sel.first != 0) {
        out << "first:" << sel.first;
        need_comma = true;
      }
      if (sel.last != 0) {
        if (need_comma)
          out << ";";
        out << "last:" << sel.last;
        need_comma = true;
      }
      if (sel.mask != 0) {
        if (need_comma)
          out << ";";
        // Compact contiguous ranges keep the identity readable.
        unsigned il = 0;
        bool first_range = true;
        while (il < 64) {
          if ((sel.mask & (std::uint64_t{1} << il)) == 0) {
            ++il;
            continue;
          }
          unsigned end = il;
          while (end + 1 < 64 &&
                 (sel.mask & (std::uint64_t{1} << (end + 1))) != 0)
            ++end;
          if (!first_range)
            out << ";";
          first_range = false;
          if (end == il)
            out << il;
          else
            out << il << "-" << end;
          il = end + 1;
        }
      }
    };
    if (dense_exact_class_mask != 0)
      out << ",dense_exact_classes=0x" << std::hex << dense_exact_class_mask
          << std::dec;
    append_selector("dense_exact_layers", dense_exact_layers);
    append_selector("expert_exact_layers", expert_exact_layers);
    if (selective_min_rows != 64)
      out << ",selective_min_rows=" << selective_min_rows;
    if (expert_selective_min_rows != 64)
      out << ",expert_selective_min_rows=" << expert_selective_min_rows;
    if (expert_down_selective_fp16)
      out << ",expert_down_selective_fp16=true";
    return out.str();
  }

  bool operator==(const LingPrecisionPolicy& other) const noexcept {
    return dense_projections == other.dense_projections &&
           expert_down == other.expert_down &&
           dense_exact_class_mask == other.dense_exact_class_mask &&
           dense_exact_layers.mask == other.dense_exact_layers.mask &&
           dense_exact_layers.first == other.dense_exact_layers.first &&
           dense_exact_layers.last == other.dense_exact_layers.last &&
           expert_exact_layers.mask == other.expert_exact_layers.mask &&
           expert_exact_layers.first == other.expert_exact_layers.first &&
           expert_exact_layers.last == other.expert_exact_layers.last &&
           selective_min_rows == other.selective_min_rows &&
           expert_selective_min_rows == other.expert_selective_min_rows &&
           expert_down_selective_fp16 == other.expert_down_selective_fp16;
  }
};

inline std::optional<LingPrecisionChoice> ParseLingPrecisionChoice(
    std::string_view value) {
  if (value == "exact")
    return LingPrecisionChoice::kExact;
  if (value == "wmma-int8")
    return LingPrecisionChoice::kWmmaInt8;
  if (value == "wmma-fp16")
    return LingPrecisionChoice::kWmmaFp16;
  if (value == "selective")
    return LingPrecisionChoice::kSelective;
  return std::nullopt;
}

/// Parses the named policy presets and returns nullopt with `error` set when
/// the name is unknown or maps to an unsupported module combination.
inline std::optional<LingPrecisionPolicy> ParseLingPrecisionPolicy(
    std::string_view name, std::string* error) {
  LingPrecisionPolicy policy;
  if (name == "exact") {
    return policy;
  }
  const auto fail =
      [&](std::string message) -> std::optional<LingPrecisionPolicy> {
    if (error != nullptr)
      *error = std::move(message);
    return std::nullopt;
  };
  if (name == "dense-wmma-fp16" || name == "dense-fp16") {
    policy.dense_projections = LingPrecisionChoice::kWmmaFp16;
    return policy;
  }
  if (name == "dense-wmma-int8") {
    policy.dense_projections = LingPrecisionChoice::kWmmaInt8;
    return policy;
  }
  if (name == "expert-down-wmma") {
    policy.expert_down = LingPrecisionChoice::kWmmaInt8;
    return policy;
  }
  if (name == "expert-down-fp16") {
    policy.expert_down = LingPrecisionChoice::kWmmaFp16;
    return policy;
  }
  if (name == "combined-wmma-int8") {
    policy.dense_projections = LingPrecisionChoice::kWmmaInt8;
    policy.expert_down = LingPrecisionChoice::kWmmaInt8;
    return policy;
  }
  if (name == "dense-fp16-expert-down-fp16") {
    policy.dense_projections = LingPrecisionChoice::kWmmaFp16;
    policy.expert_down = LingPrecisionChoice::kWmmaFp16;
    return policy;
  }
  if (name == "selective-wmma") {
    // Shape-selective FP16 dense projections; routed expert-down stays Exact
    // because its measured accuracy loss was too large despite the speedup.
    policy.dense_projections = LingPrecisionChoice::kSelective;
    return policy;
  }
  if (name == "sensitive-projection-exact") {
    // Stage 2 ablation: KDA output projection carries almost all dense-FP16
    // output error; keep it Exact and use FP16 WMMA for the rest.
    policy.dense_projections = LingPrecisionChoice::kWmmaFp16;
    policy.dense_exact_class_mask =
        DenseClassBit(LingProjectionClass::kKdaOutput);
    return policy;
  }
  if (name == "selective-fp16-v2") {
    policy.dense_projections = LingPrecisionChoice::kSelective;
    policy.dense_exact_class_mask =
        DenseClassBit(LingProjectionClass::kKdaOutput);
    return policy;
  }
  if (name == "sensitive-layer-exact") {
    // Stage 3 ablation: layers 0-1 carry the dominant early error
    // amplification; keeping them Exact (all dense projection classes)
    // removes almost all router divergence while retaining WMMA deeper.
    policy.dense_projections = LingPrecisionChoice::kWmmaFp16;
    policy.dense_exact_layers.first = 2;
    return policy;
  }
  if (name == "balanced-fp16") {
    // Selective dense FP16 with the sensitive KDA output projection Exact
    // and selective FP16 grouped expert down. The KDA-output recovery is
    // more robust across prompts than early-layer-only recovery when
    // combined with expert-down FP16.
    policy.dense_projections = LingPrecisionChoice::kSelective;
    policy.dense_exact_class_mask =
        DenseClassBit(LingProjectionClass::kKdaOutput);
    policy.expert_down = LingPrecisionChoice::kSelective;
    policy.expert_down_selective_fp16 = true;
    return policy;
  }
  return fail("unknown --ling-precision '" + std::string(name) +
              "' (expected exact, dense-wmma-fp16, dense-fp16, "
              "dense-wmma-int8, expert-down-wmma, expert-down-fp16, "
              "combined-wmma-int8, dense-fp16-expert-down-fp16 or "
              "selective-wmma)");
}

}  // namespace gufo::models::ling32_air
