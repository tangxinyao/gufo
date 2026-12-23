#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/families/qwen/text/tokenizer.hpp"

namespace gufo::models::ling32_air {

/// PreTrainedTokenizerFast-compatible Ling-3.2-air tokenizer built from the
/// model's `tokenizer.json` (NFC normalizer, the Bailing/GPT-2 pretokenizer
/// split regex, byte-level BPE and 288 added tokens), not from a plain GPT-2
/// BPE vocab. Matches `tokenizers.Tokenizer.from_file(tokenizer.json)`.
class LingTokenizer {
public:
  [[nodiscard]] static std::unique_ptr<LingTokenizer> CreateFromTokenizerJson(
      std::string_view text, std::string* error = nullptr);
  [[nodiscard]] static std::unique_ptr<LingTokenizer>
  CreateFromTokenizerJsonFile(const std::filesystem::path& path,
                              std::string* error = nullptr);

  /// Encodes text. Added-token spellings are recognised leftmost-longest
  /// (HF AddedVocabulary); `parse_special=false` treats them as text.
  [[nodiscard]] std::vector<std::uint32_t> Encode(
      std::string_view text, bool parse_special = true) const;
  [[nodiscard]] std::string Decode(std::span<const std::uint32_t> tokens) const;
  [[nodiscard]] std::string DecodeToken(std::uint32_t id) const;

  [[nodiscard]] std::size_t VocabSize() const noexcept { return 157184; }
  [[nodiscard]] std::uint32_t BosId() const noexcept { return 156891; }
  [[nodiscard]] std::uint32_t EosId() const noexcept { return 156895; }
  [[nodiscard]] std::uint32_t PadId() const noexcept { return 156892; }
  [[nodiscard]] bool IsStop(std::uint32_t id) const noexcept {
    return id == 156892 || id == 156895;
  }
  [[nodiscard]] const std::unordered_map<std::string, std::uint32_t>&
  AddedTokens() const noexcept {
    return added_;
  }

private:
  std::unique_ptr<tokenization::QwenTokenizer> bpe_;
  std::unordered_map<std::string, std::uint32_t> added_;
  std::string pattern_;
};

}  // namespace gufo::models::ling32_air
