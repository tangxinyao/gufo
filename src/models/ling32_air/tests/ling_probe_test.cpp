// Probe tests without a GPU. A synthetic header checks architecture refusal;
// GUFO_LING32_GGUF (when set) binds the real Q4_K_M artifact end to end.

#include "src/models/ling32_air/ling_probe.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      ++g_failures;                                                         \
    }                                                                       \
  } while (false)

std::vector<std::uint8_t> MinimalGguf(const std::string& architecture) {
  std::vector<std::uint8_t> bytes;
  const auto pod = [&]<class T>(T value) {
    const auto offset = bytes.size();
    bytes.resize(offset + sizeof(value));
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
  };
  const auto text = [&](const std::string& value) {
    pod(std::uint64_t{value.size()});
    bytes.insert(bytes.end(), value.begin(), value.end());
  };
  pod(std::uint32_t{0x46554747});
  pod(std::uint32_t{3});
  pod(std::uint64_t{0});
  pod(std::uint64_t{1});
  text("general.architecture");
  pod(std::uint32_t{8});
  text(architecture);
  return bytes;
}

}  // namespace

int main() {
  {
    const auto image = MinimalGguf("qwen4exp");
    std::string error;
    const auto reader =
        gufo::core::GgufReader::OpenMemory(image.data(), image.size(), &error);
    CHECK(reader != nullptr);
    if (reader) {
      std::string reason;
      CHECK(!gufo::models::ling32_air::ProbeLingGguf(*reader, &reason));
      CHECK(!reason.empty());
    }
  }
  {
    const auto image = MinimalGguf("bailingmoe3");
    std::string error;
    const auto reader =
        gufo::core::GgufReader::OpenMemory(image.data(), image.size(), &error);
    CHECK(reader != nullptr);
    if (reader) {
      std::string reason;
      CHECK(!gufo::models::ling32_air::ProbeLingGguf(*reader, &reason));
      CHECK(!reason.empty());
    }
  }
  if (const char* path = std::getenv("GUFO_LING32_GGUF")) {
    std::string error;
    const auto reader = gufo::core::GgufReader::OpenFile(path, &error);
    CHECK(reader != nullptr);
    if (reader) {
      std::string reason;
      CHECK(gufo::models::ling32_air::ProbeLingGguf(*reader, &reason));
      if (!reason.empty()) {
        std::fprintf(stderr, "probe refused %s: %s\n", path, reason.c_str());
      }
      CHECK(gufo::models::ling32_air::ProbeLing(path));
    }
  }
  if (g_failures != 0) {
    return 1;
  }
  std::printf("Ling-3.2-air probe checks passed.\n");
  return 0;
}
