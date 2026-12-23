#include "src/models/ling32_air/ling_prompt.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/ling32_air/ling_cpu.hpp"
#include "src/models/ling32_air/ling_tokenizer.hpp"
#include "src/models/ling32_air/ling_weights.hpp"

namespace gufo::models::ling32_air {
namespace {

std::string ResolveTokenizerPath(const std::string& model_path) {
  if (const char* env = std::getenv("GUFO_LING32_TOKENIZER");
      env != nullptr && *env != '\0') {
    return env;
  }
  const std::filesystem::path model(model_path);
  const std::filesystem::path dir = model.parent_path();
  const std::filesystem::path candidates[] = {
      dir / "tokenizer.json",
      dir / "../Ling-3.2-air/tokenizer.json",
  };
  for (const auto& candidate : candidates) {
    if (std::filesystem::is_regular_file(candidate)) {
      return candidate.string();
    }
  }
  return {};
}

}  // namespace

int RunLingPromptCpu(const ext::TextPromptOptions& opt,
                     const core::GgufReader& reader,
                     std::chrono::steady_clock::time_point model_load_start) {
  std::string err;
  const auto weights = LingWeights::Bind(reader, &err);
  if (!weights.has_value()) {
    std::cerr << "Error binding Ling-3.2-air weights: " << err << "\n";
    return 1;
  }
  std::size_t bound = 0;
  ForEachTensor(*weights, [&](const std::string&, const auto&) { ++bound; });
  std::cout << Summarize(*weights);
  std::cout << "Load: bound " << bound
            << " tensors, 0 missing, 0 shape mismatches\n";

  const std::string tokenizer_path = ResolveTokenizerPath(opt.model_path);
  if (tokenizer_path.empty()) {
    std::cerr << "Error: tokenizer.json not found; set GUFO_LING32_TOKENIZER\n";
    return 1;
  }
  auto tokenizer =
      LingTokenizer::CreateFromTokenizerJsonFile(tokenizer_path, &err);
  if (!tokenizer) {
    std::cerr << "Error loading tokenizer " << tokenizer_path << ": " << err
              << "\n";
    return 1;
  }
  const double load_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                    model_load_start)
          .count();
  std::cout << "[Model Load]: " << load_seconds << " s\n";

  const auto prompt_tokens = tokenizer->Encode(opt.prompt_text);
  if (opt.verbose) {
    std::cerr << "Ling prompt tokens (" << prompt_tokens.size() << "):";
    for (const auto id : prompt_tokens)
      std::cerr << " " << id;
    std::cerr << "\n";
  }
  if (prompt_tokens.empty()) {
    std::cerr << "Error: prompt tokenized to zero tokens\n";
    return 1;
  }
  const std::uint32_t context =
      opt.max_context != 0 ? opt.max_context
                           : static_cast<std::uint32_t>(prompt_tokens.size() +
                                                        opt.max_tokens + 8);
  LingCpuState state(weights->config, context);
  std::vector<float> logits(weights->config.vocab_size);
  for (std::size_t i = 0; i < prompt_tokens.size(); ++i) {
    LingCpuForwardToken(*weights, state, prompt_tokens[i],
                        static_cast<std::uint32_t>(i), logits);
  }
  sampling::SamplerState sampler(opt.sampling, prompt_tokens);
  std::uint32_t next = sampler.Sample(logits);
  if (opt.verbose) {
    std::cerr << "Ling first sample: " << next << " (temp "
              << opt.sampling.temperature << ")\n";
  }
  std::size_t pos = prompt_tokens.size();
  std::size_t generated = 0;
  const auto start = std::chrono::steady_clock::now();
  while (generated < opt.max_tokens) {
    if (tokenizer->IsStop(next)) {
      break;
    }
    sampler.Accept(next);
    std::cout << tokenizer->DecodeToken(next) << std::flush;
    ++generated;
    if (generated >= opt.max_tokens) {
      break;
    }
    LingCpuForwardToken(*weights, state, next, static_cast<std::uint32_t>(pos),
                        logits);
    ++pos;
    next = sampler.Sample(logits);
  }
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  std::cout << "\n\nGenerated " << generated << " tokens on CPU in " << seconds
            << "s (" << (seconds > 0 ? generated / seconds : 0) << " tok/s)\n";
  return 0;
}

}  // namespace gufo::models::ling32_air
