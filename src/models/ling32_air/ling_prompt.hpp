#pragma once

#include <chrono>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/text.hpp>
#include <string>

namespace gufo::models::ling32_air {

/// CPU reference prompt driver used by `gufo prompt` on CPU builds and as the
/// HIP provider's reference path. Resolves tokenizer.json from
/// GUFO_LING32_TOKENIZER or the model's directory.
[[nodiscard]] int RunLingPromptCpu(
    const ext::TextPromptOptions& options, const core::GgufReader& reader,
    std::chrono::steady_clock::time_point model_load_start);

}  // namespace gufo::models::ling32_air
