#pragma once

#include <cstdint>
#include <gufo/ext/text.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::ling32_air {

struct LingChatArgument {
  std::string name;
  /// Raw value as the template writes it: raw text for strings, JSON text
  /// (without surrounding quotes) for non-strings.
  std::string value;
  bool is_string{true};
};

struct LingChatToolCall {
  std::string name;
  std::vector<LingChatArgument> arguments;
};

struct LingContentPart {
  enum class Kind : std::uint8_t { kText, kImage, kVideo };
  Kind kind{Kind::kText};
  std::string text;
};

struct LingChatMessage {
  std::string role;
  std::string content;
  std::vector<LingContentPart> parts;
  std::string reasoning_content;
  std::vector<LingChatToolCall> tool_calls;
};

struct LingChatOptions {
  bool enable_thinking{true};
  bool preserve_thinking{true};
  bool add_generation_prompt{true};
  bool add_vision_id{false};
  /// Tool definitions serialized as JSON text (`tool | tojson` in the Jinja
  /// template); rendered one per line inside `<tools>`.
  std::vector<std::string> tools_json;
};

/// Byte offsets of stable prefixes in the rendered chat prompt.
struct LingChatBoundaries {
  /// End of the leading `SYSTEM` turn (including tools and thinking
  /// instruction), before the first conversation message.
  std::size_t shared_prefix_bytes{0};
  /// End of the messages, before the generation prompt.
  std::size_t prompt_bytes{0};
};

/// Renders the pinned `chat_template.jinja` of Ling-3.2-air (Bailing V3).
/// When `image_pad_offsets` is non-null, it receives the byte offset in the
/// returned string of each inserted `<|image_pad|>` marker, in image order.
[[nodiscard]] std::string RenderLingChat(
    std::span<const LingChatMessage> messages,
    const LingChatOptions& options = {},
    std::vector<std::size_t>* image_pad_offsets = nullptr,
    LingChatBoundaries* boundaries = nullptr);

/// The generation prompt appended after the messages.
[[nodiscard]] std::string_view LingGenerationPrompt(bool enable_thinking);

struct LingParsedToolArgument {
  std::string name;
  std::string value;
  bool is_string{true};
};

struct LingParsedToolCall {
  std::string name;
  std::vector<LingParsedToolArgument> arguments;
};

struct LingParsedOutput {
  std::string reasoning;
  std::string content;
  std::vector<LingParsedToolCall> tool_calls;
};

/// Parses one model turn (the tokens generated after the generation prompt):
/// reasoning ends at `</think>` or `<tool_call>`, tool calls use the
/// `<tool_call>name\n<arg_key>k</arg_key>\n<arg_value>v</arg_value>...
/// </tool_call>` dialect, and a trailing `<|role_end|>` is stripped.
[[nodiscard]] LingParsedOutput ParseLing3Output(std::string_view text);

/// The registered `ling3` tool dialect (same scanner and grammar framing).
[[nodiscard]] ext::ToolDialect Ling3ToolDialect();

}  // namespace gufo::models::ling32_air
