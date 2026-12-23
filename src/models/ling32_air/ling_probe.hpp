#pragma once

#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/text.hpp>
#include <optional>
#include <string>
#include <string_view>

namespace gufo::models::ling32_air {

/// Strict, GPU-free probe: true only if `reader` is a `bailingmoe3` GGUF whose
/// metadata, tensor set, shapes and types are all the ones this extension
/// loads. On false, `*reason` (when given) says why.
[[nodiscard]] bool ProbeLingGguf(const core::GgufReader& reader,
                                 std::string* reason);
/// The registry's signature.
[[nodiscard]] bool ProbeLingGguf(const core::GgufReader& reader);
/// Opens `model_root` (a GGUF file) and probes it.
[[nodiscard]] bool ProbeLing(std::string_view model_root);

/// Sampling defaults from the GGUF metadata (`general.sampling.*`), falling
/// back to Ling's generation_config (temperature 1.0, top_k 20, top_p 0.95).
[[nodiscard]] std::optional<sampling::TextSamplingDefaults>
LingSamplingDefaults(const core::GgufReader& reader);

}  // namespace gufo::models::ling32_air
