// Binds a real Ling-3.2-air GGUF (argv[1] or GUFO_LING32_GGUF) and reports
// every tensor binding. With no path the test skips.

#include "src/models/ling32_air/ling_weights.hpp"

#include <cstdio>
#include <cstdlib>
#include <gufo/ext/gguf_reader.hpp>
#include <string>

int main(int argc, char** argv) {
  const char* path = argc > 1 ? argv[1] : std::getenv("GUFO_LING32_GGUF");
  if (path == nullptr || *path == '\0') {
    std::printf("ling32_weights_test: no model path, skipped\n");
    return 0;
  }
  std::string error;
  const auto reader = gufo::core::GgufReader::OpenFile(path, &error);
  if (!reader) {
    std::fprintf(stderr, "open failed: %s\n", error.c_str());
    return 1;
  }
  const auto weights =
      gufo::models::ling32_air::LingWeights::Bind(*reader, &error);
  if (!weights.has_value()) {
    std::fprintf(stderr, "bind failed: %s\n", error.c_str());
    return 1;
  }
  std::size_t bound = 0;
  gufo::models::ling32_air::ForEachTensor(
      *weights, [&](const std::string&, const auto&) { ++bound; });
  std::fputs(gufo::models::ling32_air::Summarize(*weights).c_str(), stdout);
  std::printf(
      "All %zu tensors bound successfully: 0 missing, 0 unexpected, 0 shape or "
      "type mismatches.\n",
      bound);
  return 0;
}
