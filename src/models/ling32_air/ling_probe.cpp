#include "src/models/ling32_air/ling_probe.hpp"

#include <filesystem>

#include "src/models/ling32_air/ling_weights.hpp"

namespace gufo::models::ling32_air {

bool ProbeLingGguf(const core::GgufReader& reader, std::string* reason) {
  // Binding is the probe: a file this accepts is a file the loader accepts.
  return LingWeights::Bind(reader, reason).has_value();
}

bool ProbeLingGguf(const core::GgufReader& reader) {
  return ProbeLingGguf(reader, nullptr);
}

bool ProbeLing(std::string_view model_root) {
  try {
    const std::filesystem::path path(model_root);
    if (!std::filesystem::is_regular_file(path)) {
      return false;
    }
    std::string error;
    const auto reader = core::GgufReader::OpenFile(path, &error);
    return reader && ProbeLingGguf(*reader);
  } catch (...) {
    return false;
  }
}

std::optional<sampling::TextSamplingDefaults> LingSamplingDefaults(
    const core::GgufReader& reader) {
  sampling::TextSamplingValues values;
  values.temperature =
      reader.GetMetadataFloat32("general.sampling.temp").value_or(1.0F);
  values.top_k = static_cast<std::int32_t>(
      reader.GetMetadataUint32("general.sampling.top_k").value_or(20U));
  values.top_p =
      reader.GetMetadataFloat32("general.sampling.top_p").value_or(0.95F);
  return sampling::TextSamplingDefaults{values, values, values};
}

}  // namespace gufo::models::ling32_air
