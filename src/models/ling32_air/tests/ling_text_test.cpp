// Ling-3.2-air host text tier tests: tokenizer.json goldens (when
// GUFO_LING32_TOKENIZER is set), pinned chat template renders and the ling3
// reasoning/tool-call parser.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "src/formats/image/image.hpp"
#include "src/models/ling32_air/ling_chat.hpp"
#include "src/models/ling32_air/ling_cpu.hpp"
#include "src/models/ling32_air/ling_tokenizer.hpp"
#include "src/models/ling32_air/ling_vision_prompt.hpp"

namespace {

using namespace gufo::models::ling32_air;

int g_failures = 0;

void Check(bool cond, const char* what, int line) {
  if (!cond) {
    std::fprintf(stderr, "ling_text_test:%d: CHECK failed: %s\n", line, what);
    ++g_failures;
  }
}

#define CHECK(cond) Check((cond), #cond, __LINE__)

void CheckTokens(const LingTokenizer& tok, std::string_view text,
                 const std::vector<std::uint32_t>& expected) {
  const auto got = tok.Encode(text);
  if (got == expected) {
    return;
  }
  std::fprintf(stderr, "token mismatch for %.*s\n  got:", (int)text.size(),
               text.data());
  for (auto id : got)
    std::fprintf(stderr, " %u", id);
  std::fprintf(stderr, "\n  exp:");
  for (auto id : expected)
    std::fprintf(stderr, " %u", id);
  std::fprintf(stderr, "\n");
  ++g_failures;
}

std::vector<LingChatMessage> Msgs(std::initializer_list<LingChatMessage> list) {
  return std::vector<LingChatMessage>(list);
}

}  // namespace

int main() {
  if (const char* path = std::getenv("GUFO_LING32_TOKENIZER")) {
    std::string error;
    const auto tok = LingTokenizer::CreateFromTokenizerJsonFile(path, &error);
    if (!tok) {
      std::fprintf(stderr, "tokenizer load failed: %s\n", error.c_str());
      return 1;
    }
    CheckTokens(*tok, "The capital of France is", {678, 7706, 300, 11406, 341});
    CheckTokens(*tok, "Hello, world!", {14455, 11, 1931, 0});
    CheckTokens(*tok, "你好，世界！", {34355, 44291, 859});
    CheckTokens(*tok, "<think>test</think>", {156903, 4353, 156904});
    CheckTokens(*tok,
                "<tool_call>get_weather\n<arg_key>city</arg_key>\n"
                "<arg_value>Paris</arg_value>\n</tool_call>",
                {156896, 749, 62, 45101, 198, 156905, 32630, 156906, 198,
                 156907, 65926, 156908, 198, 156897});
    CheckTokens(*tok, "  multiple   spaces\nnewline",
                {220, 4744, 256, 11435, 198, 105115});
    CheckTokens(*tok, "<|startoftext|>abc<|role_end|>",
                {156891, 22431, 156895});
    CheckTokens(*tok, "A quick brown fox jumps over the lazy dog 1234567890",
                {32, 3901, 13187, 46998, 40977, 997, 268, 27028, 7339, 220,
                 16, 17,   18,    19,    20,    21,  22,  23,    24,   15});
    CheckTokens(*tok, "café naïve 汉字 😀",
                {66, 2610, 2900, 105516, 220, 46603, 65150});
    CheckTokens(
        *tok, "def foo(x):\n    return x + 1\n",
        {1413, 27698, 3698, 3535, 198, 305, 944, 1529, 781, 220, 16, 198});
    // Image rendering offsets, token expansion and layout.
    {
      LingChatMessage message;
      message.role = "user";
      message.parts = {{LingContentPart::Kind::kText, "look "},
                       {LingContentPart::Kind::kImage, {}},
                       {LingContentPart::Kind::kText, " now"}};
      LingChatOptions options;
      options.enable_thinking = false;
      std::vector<std::size_t> offsets;
      const std::string rendered =
          RenderLingChat(std::span(&message, 1), options, &offsets);
      CHECK(offsets.size() == 1 &&
            rendered.compare(offsets[0], 13, "<|image_pad|>") == 0);

      std::vector<std::uint8_t> rgba(64 * 64 * 4, 255);
      for (std::size_t i = 0; i < 64 * 64; ++i) {
        rgba[i * 4 + 0] = static_cast<std::uint8_t>(i % 256);
        rgba[i * 4 + 1] = static_cast<std::uint8_t>((i * 7) % 256);
        rgba[i * 4 + 2] = static_cast<std::uint8_t>((i * 13) % 256);
      }
      auto bytes = std::make_shared<const std::vector<std::uint8_t>>(
          gufo::core::EncodePngRgba(64, 64, rgba));
      std::vector<std::shared_ptr<const std::vector<std::uint8_t>>> images = {
          bytes};
      std::vector<gufo::ext::ChatMessage::ImageDetail> details = {
          gufo::ext::ChatMessage::ImageDetail::kAuto};
      LingVisionConfig config;
      config.image_mean = {0.48145467F, 0.4578275F, 0.40821072F};
      config.image_std = {0.26862955F, 0.2613026F, 0.2757771F};
      const auto prompt =
          PrepareLingVisionPrompt(*tok, rendered, offsets, images, details,
                                  config, "encoder-sha", 1048576);
      CHECK(prompt.images.size() == 1);
      CHECK(prompt.images[0].grid.height == 3 &&
            prompt.images[0].grid.width == 3);
      const auto offset = prompt.images[0].grid.offset;
      CHECK(offset >= 1 && prompt.tokens[offset - 1] == kLingVisionStart);
      CHECK(offset + 9 < prompt.tokens.size() &&
            prompt.tokens[offset + 9] == kLingVisionEnd);
      bool all_pad = true;
      for (std::size_t i = 0; i < 9; ++i) {
        all_pad = all_pad && prompt.tokens[offset + i] == kLingImageToken;
      }
      CHECK(all_pad);
      CHECK(prompt.rope.images.size() == 1 &&
            prompt.rope.Position(static_cast<std::uint32_t>(offset + 1))[1] ==
                static_cast<std::int32_t>(offset));
      CHECK(prompt.cache_identity.size() == 32);
      CHECK(prompt.IdentityForPrefix(offset).empty());
      CHECK(prompt.IdentityForPrefix(offset + 1).size() == 32);
      bool refused = false;
      try {
        (void)PrepareLingVisionPrompt(*tok, rendered, offsets, images, details,
                                      config, {}, 1048576);
      } catch (const std::invalid_argument&) {
        refused = true;
      }
      CHECK(refused);
    }
    const std::vector<std::uint32_t> decode_ids = {678, 7706, 300, 11406, 341};
    CHECK(tok->Decode(decode_ids) == "The capital of France is");
    CHECK(tok->DecodeToken(1640) == " _");
    CHECK(tok->VocabSize() == 157184 && tok->BosId() == 156891 &&
          tok->EosId() == 156895 && tok->IsStop(156892) && tok->IsStop(156895));
  } else {
    std::printf(
        "ling32_text_test: GUFO_LING32_TOKENIZER unset, skipping "
        "tokenizer.json goldens\n");
  }

  // M-RoPE three-axis sectioning and YaRN (1M context headroom).
  {
    LingConfig c;
    c.rope_dim = 64;
    c.rope_freq_base = 6000000.0F;
    c.mrope = true;
    c.rope_sections = {8, 12, 12, 0};
    c.yarn = true;
    c.rope_freq_scale = 0.25F;
    c.rope_orig_ctx = 262144;
    c.yarn_ext_factor = 1.0F;
    c.yarn_attn_factor = 1.0F;
    c.yarn_beta_fast = 32.0F;
    c.yarn_beta_slow = 1.0F;
    const auto table = BuildLingRopeTable(c, 10, 20, 30);
    // Text M-RoPE: all axes equal is the plain NeoX/YaRN table.
    const auto text_a = BuildLingRopeTable(c, 123, 123, 123);
    LingConfig single = c;
    single.mrope = false;
    const auto text_b = BuildLingRopeTable(single, 123);
    bool same = text_a.cos.size() == text_b.cos.size();
    for (std::size_t i = 0; same && i < text_a.cos.size(); ++i) {
      same = text_a.cos[i] == text_b.cos[i] && text_a.sin[i] == text_b.sin[i];
    }
    CHECK(same);
    // Distinct h/w axes change the later section pairs.
    CHECK(table.cos.size() == 32);
    CHECK(table.cos[0] != table.cos[8]);
    CHECK(table.cos[8] != table.cos[20]);
    const auto far = BuildLingRopeTable(c, 1048575, 4000, 4000);
    bool finite = far.cos.size() == 32;
    for (std::size_t i = 0; finite && i < far.cos.size(); ++i) {
      finite = std::isfinite(far.cos[i]) && std::isfinite(far.sin[i]);
    }
    CHECK(finite);
  }

  // Chat template renders.
  {
    const auto messages = Msgs({{.role = "user", .content = "Hi"}});
    const auto rendered = RenderLingChat(messages);
    const std::string expected =
        "<role>SYSTEM</role>detailed thinking on<|role_end|>"
        "<role>HUMAN</role>Hi<|role_end|>"
        "<role>ASSISTANT</role>\n<think>";
    if (rendered != expected) {
      std::fprintf(stderr, "render mismatch:\n got: %s\n exp: %s\n",
                   rendered.c_str(), expected.c_str());
      ++g_failures;
    }
  }
  {
    LingChatOptions options;
    options.enable_thinking = false;
    const auto messages = Msgs({{.role = "system", .content = "sys"},
                                {.role = "user", .content = "Hi"}});
    const auto rendered = RenderLingChat(messages, options);
    const std::string expected =
        "<role>SYSTEM</role>sys\ndetailed thinking off<|role_end|>"
        "<role>HUMAN</role>Hi<|role_end|>"
        "<role>ASSISTANT</role>\n<think></think>";
    if (rendered != expected) {
      std::fprintf(stderr, "render mismatch:\n got: %s\n exp: %s\n",
                   rendered.c_str(), expected.c_str());
      ++g_failures;
    }
  }
  {
    LingChatMessage assistant;
    assistant.role = "assistant";
    assistant.reasoning_content = "plan";
    assistant.content = "answer";
    assistant.tool_calls.push_back(LingChatToolCall{
        .name = "get_weather",
        .arguments = {{.name = "city", .value = "Paris", .is_string = true},
                      {.name = "days", .value = "3", .is_string = false}}});
    const auto messages = Msgs({{.role = "user", .content = "Hi"},
                                assistant,
                                {.role = "tool", .content = "sunny"}});
    const auto rendered = RenderLingChat(messages);
    const std::string expected =
        "<role>SYSTEM</role>detailed thinking on<|role_end|>"
        "<role>HUMAN</role>Hi<|role_end|>"
        "<role>ASSISTANT</role>\n<think>plan</think>answer\n"
        "<tool_call>get_weather\n<arg_key>city</arg_key>\n"
        "<arg_value>Paris</arg_value>\n<arg_key>days</arg_key>\n"
        "<arg_value>3</arg_value>\n</tool_call><|role_end|>"
        "<role>OBSERVATION</role>\n<tool_response>\nsunny\n</tool_response>"
        "<|role_end|>"
        "<role>ASSISTANT</role>\n<think>";
    if (rendered != expected) {
      std::fprintf(stderr, "render mismatch:\n got: %s\n exp: %s\n",
                   rendered.c_str(), expected.c_str());
      ++g_failures;
    }
  }

  // Parser cases.
  {
    const auto parsed = ParseLing3Output(
        "Let me think\n</think>Hello<tool_call>get_weather\n"
        "<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n"
        "</tool_call><|role_end|>");
    CHECK(parsed.reasoning == "Let me think");
    CHECK(parsed.content == "Hello");
    CHECK(parsed.tool_calls.size() == 1);
    CHECK(parsed.tool_calls[0].name == "get_weather");
    CHECK(parsed.tool_calls[0].arguments.size() == 1);
    CHECK(parsed.tool_calls[0].arguments[0].name == "city");
    CHECK(parsed.tool_calls[0].arguments[0].value == "Paris");
  }
  {
    const auto parsed = ParseLing3Output(
        "plan\n<tool_call>f\n<arg_key>a</arg_key>\n<arg_value>1</arg_value>\n"
        "</tool_call>");
    CHECK(parsed.reasoning == "plan");
    CHECK(parsed.content.empty());
    CHECK(parsed.tool_calls.size() == 1);
    CHECK(parsed.tool_calls[0].name == "f");
    CHECK(parsed.tool_calls[0].arguments[0].value == "1");
  }
  {
    const auto dialect = Ling3ToolDialect();
    CHECK(dialect.id == "ling3");
    CHECK(dialect.scan_tool_calls != nullptr);
    CHECK(dialect.syntax.has_value());
  }

  if (g_failures != 0) {
    return 1;
  }
  std::printf("Ling-3.2-air text tier checks passed.\n");
  return 0;
}
