#pragma once

#include <gufo/ext/text.hpp>
#include <memory>
#include <string>

namespace gufo::models::ling32_air {

#if defined(ENGINE_ENABLE_HIP)
/// Factory for the Ling-3.2-air `TextModelRunner` (`gufo serve` / `prompt` /
/// `chat` / `bench` shared path). Loads the Q4_K_M GGUF, the `tokenizer.json`
/// sidecar and the GPU model with one state slot per serving session.
[[nodiscard]] std::shared_ptr<ext::TextModelRunner> CreateLingTextRunner(
    const ext::TextRunnerOptions& options, std::string* error);
#endif

}  // namespace gufo::models::ling32_air
