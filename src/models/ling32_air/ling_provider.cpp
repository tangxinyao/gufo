#include <gufo/ext/generated/ling32_air_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "src/models/ling32_air/ling_probe.hpp"
#include "src/models/ling32_air/ling_runner.hpp"

void ling32_air_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_ling32_air::kProvider_ling32_air_q4);
  registry.AddTextProvider({
      .id = "ling32-air-q4",
      .probe = &gufo::models::ling32_air::ProbeLing,
      .probe_gguf = &gufo::models::ling32_air::ProbeLingGguf,
      .create = &gufo::models::ling32_air::CreateLingTextRunner,
      .bench_driver = nullptr,
      .prompt_driver = nullptr,
      .chat_driver = nullptr,
      .sampling_defaults = &gufo::models::ling32_air::LingSamplingDefaults,
      .speculative_defaults = {{.backend = "mtp",
                                .max_draft_tokens = 4,
                                .min_draft_tokens = 1}},
  });
}
