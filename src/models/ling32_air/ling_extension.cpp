#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "src/models/ling32_air/ling_chat.hpp"
#include "src/models/ling32_air/ling_probe.hpp"
#include "src/models/ling32_air/ling_prompt.hpp"

void ling32_air_register(gufo::ext::Registry& registry) {
  gufo::ext::RegisterToolDialect(gufo::models::ling32_air::Ling3ToolDialect());
#if !defined(ENGINE_ENABLE_HIP)
  // CPU-only builds expose the probe and the CPU reference prompt driver
  // registered by the extension. HIP builds register the provider through
  // ling32_air_provider_register.
  registry.AddTextProvider({
      .id = "ling32-air-q4",
      .probe = &gufo::models::ling32_air::ProbeLing,
      .probe_gguf = &gufo::models::ling32_air::ProbeLingGguf,
      .create = nullptr,
      .bench_driver = nullptr,
      .prompt_driver = &gufo::models::ling32_air::RunLingPromptCpu,
      .chat_driver = nullptr,
      .sampling_defaults = &gufo::models::ling32_air::LingSamplingDefaults,
  });
#else
  (void)registry;
#endif
}
