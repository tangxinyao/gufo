#include "src/models/ling32_air/ling_tokenizer.hpp"

#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/unistr.h>

#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/tokenizer_json.h"

namespace gufo::models::ling32_air {
namespace {

constexpr std::uintmax_t kMaximumTokenizerBytes = 512ULL << 20U;

std::string_view View(GufoTokenizerJsonBytes b) noexcept {
  return b.len == 0
             ? std::string_view{}
             : std::string_view(reinterpret_cast<const char*>(b.data), b.len);
}

void CopyError(void* ctx, const std::uint8_t* data, std::size_t len) noexcept {
  auto* out = static_cast<std::string*>(ctx);
  if (out == nullptr) {
    return;
  }
  if (data == nullptr || len == 0) {
    out->clear();
    return;
  }
  try {
    out->assign(reinterpret_cast<const char*>(data), len);
  } catch (...) {
    out->clear();
  }
}

std::string ReadFile(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    throw std::runtime_error("cannot open " + path.string());
  }
  const auto size = in.tellg();
  if (size < 0 || static_cast<std::uintmax_t>(size) > kMaximumTokenizerBytes) {
    throw std::runtime_error("cannot stat " + path.string());
  }
  in.seekg(0);
  std::string contents(static_cast<std::size_t>(size), '\0');
  if (size > 0 && !in.read(contents.data(), size)) {
    throw std::runtime_error("cannot read " + path.string());
  }
  return contents;
}

}  // namespace

std::unique_ptr<LingTokenizer> LingTokenizer::CreateFromTokenizerJson(
    std::string_view text, std::string* error) {
  try {
    GufoTokenizerJson* raw = nullptr;
    std::string parse_error;
    if (gufo_tokenizer_json_parse(
            reinterpret_cast<const std::uint8_t*>(text.data()), text.size(),
            157184, &raw, &CopyError, &parse_error) != GUFO_TOKENIZER_JSON_OK) {
      throw std::runtime_error(parse_error.empty() ? "invalid tokenizer.json"
                                                   : parse_error);
    }
    std::unique_ptr<GufoTokenizerJson, void (*)(GufoTokenizerJson*)> parsed(
        raw, &gufo_tokenizer_json_free);
    GufoTokenizerJsonMeta meta{};
    if (gufo_tokenizer_json_meta(parsed.get(), &meta) !=
            GUFO_TOKENIZER_JSON_OK ||
        !meta.has_vocab || !meta.has_merges || !meta.has_added_tokens ||
        meta.pre_tokenizer_sub_count != 2) {
      throw std::runtime_error("invalid Ling tokenizer structure");
    }
    const auto require_false = [](bool present, bool value, const char* key) {
      if (present && value) {
        throw std::runtime_error(
            std::string("unsupported Ling tokenizer setting: ") + key);
      }
    };
    if (View(meta.model_type) != "BPE" || View(meta.split_type) != "Split" ||
        View(meta.byte_level_type) != "ByteLevel" ||
        View(meta.split_behavior) != "Isolated" ||
        View(meta.normalizer_type) != "NFC") {
      throw std::runtime_error("unsupported Ling tokenizer configuration");
    }
    require_false(meta.has_dropout, !meta.dropout_is_null, "dropout");
    require_false(meta.has_split_invert, meta.split_invert, "split invert");
    require_false(meta.has_pre_tokenizer_invert, meta.pre_tokenizer_invert,
                  "pre_tokenizer invert");
    require_false(meta.has_add_prefix_space, meta.add_prefix_space,
                  "add_prefix_space");
    require_false(meta.has_use_regex, meta.use_regex, "use_regex");
    require_false(meta.has_byte_fallback, meta.byte_fallback, "byte_fallback");
    require_false(meta.has_ignore_merges, meta.ignore_merges, "ignore_merges");
    if (!View(meta.continuing_subword_prefix).empty() ||
        !View(meta.end_of_word_suffix).empty()) {
      throw std::runtime_error("unsupported Ling BPE affixes");
    }
    auto tokenizer = std::unique_ptr<LingTokenizer>(new LingTokenizer());
    tokenizer->pattern_ = std::string(View(meta.split_regex));
    if (tokenizer->pattern_.empty()) {
      throw std::runtime_error("missing Ling pretokenizer regex");
    }

    std::vector<std::string> tokens;
    tokens.reserve(157179);
    const auto install = [&](std::size_t id, const std::string& word) {
      if (id >= 157184 || word.empty()) {
        throw std::runtime_error("invalid Ling tokenizer entry");
      }
      if (id >= tokens.size()) {
        tokens.resize(id + 1);
      }
      if (!tokens[id].empty() && tokens[id] != word) {
        throw std::runtime_error("duplicate Ling tokenizer entry");
      }
      tokens[id] = word;
    };
    const std::size_t vocab_len = gufo_tokenizer_json_vocab_len(parsed.get());
    for (std::size_t i = 0; i < vocab_len; ++i) {
      GufoTokenizerJsonVocabEntry entry{};
      if (gufo_tokenizer_json_vocab_at(parsed.get(), i, &entry) !=
          GUFO_TOKENIZER_JSON_OK) {
        throw std::runtime_error("invalid Ling tokenizer entry");
      }
      install(entry.id, std::string(View(entry.token)));
    }
    const std::size_t added_len = gufo_tokenizer_json_added_len(parsed.get());
    for (std::size_t i = 0; i < added_len; ++i) {
      GufoTokenizerJsonAddedToken entry{};
      if (gufo_tokenizer_json_added_at(parsed.get(), i, &entry) !=
          GUFO_TOKENIZER_JSON_OK) {
        throw std::runtime_error("invalid Ling added token");
      }
      require_false(entry.has_single_word && entry.flags_valid,
                    entry.single_word, "single_word");
      require_false(entry.has_lstrip && entry.flags_valid, entry.lstrip,
                    "lstrip");
      require_false(entry.has_rstrip && entry.flags_valid, entry.rstrip,
                    "rstrip");
      require_false(entry.has_normalized && entry.flags_valid, entry.normalized,
                    "normalized");
      const std::string word(View(entry.content));
      install(static_cast<std::size_t>(entry.id), word);
      tokenizer->added_.emplace(word, entry.id);
    }
    while (!tokens.empty() && tokens.back().empty()) {
      tokens.pop_back();
    }
    const std::size_t merges_len = gufo_tokenizer_json_merges_len(parsed.get());
    std::vector<std::string> merges;
    merges.reserve(merges_len);
    for (std::size_t i = 0; i < merges_len; ++i) {
      GufoTokenizerJsonMergeEntry entry{};
      if (gufo_tokenizer_json_merge_at(parsed.get(), i, &entry) !=
          GUFO_TOKENIZER_JSON_OK) {
        throw std::runtime_error("invalid Ling tokenizer merge");
      }
      merges.push_back(std::string(View(entry.left)) + " " +
                       std::string(View(entry.right)));
    }
    std::string bpe_error;
    tokenizer->bpe_ = tokenization::QwenTokenizer::CreateFromVocabulary(
        tokens, merges, tokenizer->added_, &bpe_error,
        {.eager_decoded_tokens = false});
    if (!tokenizer->bpe_) {
      throw std::runtime_error(bpe_error);
    }
    return tokenizer;
  } catch (const std::exception& ex) {
    if (error != nullptr) {
      *error = ex.what();
    }
    return nullptr;
  }
}

std::unique_ptr<LingTokenizer> LingTokenizer::CreateFromTokenizerJsonFile(
    const std::filesystem::path& path, std::string* error) {
  try {
    return CreateFromTokenizerJson(ReadFile(path), error);
  } catch (const std::exception& ex) {
    if (error != nullptr) {
      *error = ex.what();
    }
    return nullptr;
  }
}

std::vector<std::uint32_t> LingTokenizer::Encode(std::string_view input,
                                                 bool parse_special) const {
  std::vector<std::uint32_t> result;
  UErrorCode status = U_ZERO_ERROR;
  const auto pattern =
      std::unique_ptr<icu::RegexPattern>(icu::RegexPattern::compile(
          icu::UnicodeString::fromUTF8(pattern_), 0, status));
  if (U_FAILURE(status) || !pattern) {
    throw std::runtime_error("invalid Ling tokenizer regex");
  }
  const auto* normalizer = icu::Normalizer2::getNFCInstance(status);
  if (U_FAILURE(status)) {
    throw std::runtime_error("NFC initialization failed");
  }
  while (!input.empty()) {
    std::size_t end = input.size();
    std::size_t length = 0;
    std::uint32_t token = 0;
    if (parse_special) {
      for (const auto& [special, id] : added_) {
        const auto offset = input.find(special);
        if (offset < end || (offset == end && special.size() > length)) {
          end = offset;
          length = special.size();
          token = id;
        }
      }
    }
    const auto original = icu::UnicodeString::fromUTF8(
        icu::StringPiece(input.data(), static_cast<int>(end)));
    icu::UnicodeString normalized;
    normalizer->normalize(original, normalized, status);
    if (U_FAILURE(status)) {
      throw std::runtime_error("Ling NFC normalization failed");
    }
    const auto matcher = std::unique_ptr<icu::RegexMatcher>(
        pattern->matcher(normalized, status));
    if (U_FAILURE(status) || !matcher) {
      throw std::runtime_error("Ling Unicode processing failed");
    }
    int consumed = 0;
    while (matcher->find(status)) {
      if (matcher->start(status) != consumed) {
        throw std::runtime_error("Ling tokenizer left unmatched text");
      }
      std::string piece;
      matcher->group(status).toUTF8String(piece);
      const auto ids = bpe_->Encode(piece, {.parse_special_tokens = false});
      result.insert(result.end(), ids.begin(), ids.end());
      consumed = matcher->end(status);
    }
    if (U_FAILURE(status) || consumed != normalized.length()) {
      throw std::runtime_error("Ling tokenization failed");
    }
    if (length == 0) {
      break;
    }
    result.push_back(token);
    input.remove_prefix(end + length);
  }
  return result;
}

std::string LingTokenizer::Decode(std::span<const std::uint32_t> tokens) const {
  return bpe_->Decode(tokens);
}

std::string LingTokenizer::DecodeToken(std::uint32_t id) const {
  return bpe_->DecodeTokenCopy(id);
}

}  // namespace gufo::models::ling32_air
