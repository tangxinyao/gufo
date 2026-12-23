#include "src/models/ling32_air/ling_chat.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <gufo/ext/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::ling32_air {
namespace {

std::string TrimNewlinesEnds(std::string_view value) {
  while (!value.empty() && value.front() == '\n') {
    value.remove_prefix(1);
  }
  while (!value.empty() && value.back() == '\n') {
    value.remove_suffix(1);
  }
  return std::string(value);
}

std::string LstripNewlines(std::string_view value) {
  while (!value.empty() && value.front() == '\n') {
    value.remove_prefix(1);
  }
  return std::string(value);
}

std::string RenderContent(
    const std::vector<LingContentPart>& parts, const std::string& text,
    bool do_vision_count, bool add_vision_id, std::uint32_t* image_count,
    std::uint32_t* video_count,
    std::vector<std::size_t>* image_pad_offsets = nullptr) {
  if (parts.empty()) {
    return text;
  }
  std::string out;
  for (const auto& part : parts) {
    switch (part.kind) {
      case LingContentPart::Kind::kImage:
        if (do_vision_count) {
          ++*image_count;
        }
        if (add_vision_id) {
          out += "Picture " + std::to_string(*image_count) + ": ";
        }
        out += "<|vision_start|>";
        if (image_pad_offsets != nullptr) {
          image_pad_offsets->push_back(out.size());
        }
        out += "<|image_pad|><|vision_end|>";
        break;
      case LingContentPart::Kind::kVideo:
        if (do_vision_count) {
          ++*video_count;
        }
        if (add_vision_id) {
          out += "Video " + std::to_string(*video_count) + ": ";
        }
        out += "<|video_start|><|video_pad|><|video_end|>";
        break;
      case LingContentPart::Kind::kText:
        out += part.text;
        break;
    }
  }
  return out;
}

std::string ToolValueText(const LingChatArgument& arg) {
  if (arg.is_string) {
    return arg.value;
  }
  return json::parse(arg.value).tojson();
}

}  // namespace

std::string_view LingGenerationPrompt(bool enable_thinking) {
  return enable_thinking ? "<role>ASSISTANT</role>\n<think>"
                         : "<role>ASSISTANT</role>\n<think></think>";
}

std::string RenderLingChat(std::span<const LingChatMessage> messages,
                           const LingChatOptions& options,
                           std::vector<std::size_t>* image_pad_offsets,
                           LingChatBoundaries* boundaries) {
  if (messages.empty()) {
    throw std::invalid_argument("No messages provided.");
  }
  if (image_pad_offsets != nullptr) {
    image_pad_offsets->clear();
  }
  if (boundaries != nullptr) {
    *boundaries = {};
  }
  const auto note_offsets = [&](std::size_t base,
                                const std::vector<std::size_t>& local) {
    if (image_pad_offsets == nullptr) {
      return;
    }
    for (const auto offset : local) {
      image_pad_offsets->push_back(base + offset);
    }
  };
  std::uint32_t image_count = 0;
  std::uint32_t video_count = 0;
  const std::string thinking_instruction = options.enable_thinking
                                               ? "detailed thinking on"
                                               : "detailed thinking off";

  std::string out;
  out += "<role>SYSTEM</role>";
  bool has_thinking_instruction = false;
  if (messages[0].role == "system") {
    std::vector<std::size_t> local_offsets;
    const std::string system_content = RenderContent(
        messages[0].parts, messages[0].content, false, options.add_vision_id,
        &image_count, &video_count, &local_offsets);
    const std::size_t base = out.size();
    note_offsets(base, local_offsets);
    has_thinking_instruction =
        system_content.find("detailed thinking on") != std::string::npos ||
        system_content.find("detailed thinking off") != std::string::npos;
    out += system_content;
    if ((!options.tools_json.empty() || !has_thinking_instruction) &&
        !system_content.empty() && system_content.back() != '\n') {
      out += '\n';
    }
  }
  if (!options.tools_json.empty()) {
    out +=
        "# Tools\n\nYou may call one or more functions to assist with the "
        "user query.\n\nYou are provided with function signatures within "
        "<tools></tools> XML tags:\n<tools>";
    for (const auto& tool : options.tools_json) {
      out += '\n';
      out += json::parse(tool).tojson();
    }
    out +=
        "\n</tools>\n\nIf none of the functions can be used, point it out. If "
        "the given question lacks the parameters required by the function, "
        "also point it out.\nIf you need to use a function, for each function "
        "call, output the function name and arguments within the following XML "
        "format:\n<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n"
        "<arg_value>{arg-value-1}</arg_value>\n<arg_key>{arg-key-2}</arg_key>\n"
        "<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call>\n";
  }
  if (!has_thinking_instruction) {
    out += thinking_instruction;
  }
  out += "<|role_end|>";
  if (boundaries != nullptr) {
    boundaries->shared_prefix_bytes = out.size();
  }

  // Last real user query index (multi-step tool responses are skipped).
  std::size_t last_query_index = messages.size() - 1;
  {
    bool multi_step_tool = true;
    for (std::size_t reverse = 0; reverse < messages.size(); ++reverse) {
      const std::size_t index = messages.size() - 1 - reverse;
      if (!multi_step_tool || messages[index].role != "user") {
        continue;
      }
      const std::string user_content =
          RenderContent(messages[index].parts, messages[index].content, false,
                        options.add_vision_id, &image_count, &video_count);
      if (!(user_content.starts_with("<tool_response>") &&
            user_content.ends_with("</tool_response>"))) {
        multi_step_tool = false;
        last_query_index = index;
      }
    }
  }

  for (std::size_t index = 0; index < messages.size(); ++index) {
    const auto& message = messages[index];
    if (message.role == "user") {
      std::vector<std::size_t> local_offsets;
      const std::string content = RenderContent(
          message.parts, message.content, true, options.add_vision_id,
          &image_count, &video_count, &local_offsets);
      out += "<role>HUMAN</role>";
      const std::size_t base = out.size();
      note_offsets(base, local_offsets);
      out += content;
      out += "<|role_end|>";
    } else if (message.role == "system") {
      if (index != 0) {
        std::vector<std::size_t> local_offsets;
        const std::string content = RenderContent(
            message.parts, message.content, true, options.add_vision_id,
            &image_count, &video_count, &local_offsets);
        out += "<role>SYSTEM</role>";
        const std::size_t base = out.size();
        note_offsets(base, local_offsets);
        out += content;
        out += "<|role_end|>";
      }
    } else if (message.role == "assistant") {
      std::vector<std::size_t> local_offsets;
      std::string content = RenderContent(message.parts, message.content, true,
                                          options.add_vision_id, &image_count,
                                          &video_count, &local_offsets);
      std::string reasoning;
      if (!message.reasoning_content.empty()) {
        reasoning = message.reasoning_content;
      } else if (const auto close = content.find("</think>");
                 close != std::string::npos) {
        std::string before = content.substr(0, close);
        while (!before.empty() && before.back() == '\n') {
          before.pop_back();
        }
        if (const auto open = before.rfind("<think>");
            open != std::string::npos) {
          before = before.substr(open + 7);
        }
        reasoning = LstripNewlines(before);
        content = LstripNewlines(content.substr(close + 8));
      }
      const bool keep_thinking =
          options.preserve_thinking || index > last_query_index;
      const std::size_t assistant_begin = out.size();
      if (keep_thinking && !reasoning.empty()) {
        out += "<role>ASSISTANT</role>\n<think>" + TrimNewlinesEnds(reasoning) +
               "</think>" + LstripNewlines(content);
      } else {
        out += "<role>ASSISTANT</role>\n<think></think>" + content;
      }
      if (!local_offsets.empty() && image_pad_offsets != nullptr) {
        std::size_t from = assistant_begin;
        for (std::size_t n = 0; n < local_offsets.size(); ++n) {
          const auto at = out.find("<|image_pad|>", from);
          if (at == std::string::npos) {
            throw std::logic_error("assistant image marker lost");
          }
          image_pad_offsets->push_back(at);
          from = at + 13;
        }
      }
      for (std::size_t tc = 0; tc < message.tool_calls.size(); ++tc) {
        if ((tc == 0 && !content.empty()) || tc > 0) {
          out += '\n';
        }
        const auto& call = message.tool_calls[tc];
        out += "<tool_call>" + call.name;
        for (const auto& arg : call.arguments) {
          out += "\n<arg_key>" + arg.name + "</arg_key>";
          out += "\n<arg_value>" + ToolValueText(arg) + "</arg_value>";
        }
        out += "\n</tool_call>";
      }
      out += "<|role_end|>";
    } else if (message.role == "tool") {
      std::vector<std::size_t> local_offsets;
      const std::string content = RenderContent(
          message.parts, message.content, true, options.add_vision_id,
          &image_count, &video_count, &local_offsets);
      const bool first_in_group =
          index == 0 || messages[index - 1].role != "tool";
      const bool last_in_group =
          index + 1 == messages.size() || messages[index + 1].role != "tool";
      if (first_in_group) {
        out += "<role>OBSERVATION</role>";
      }
      out += "\n<tool_response>\n";
      const std::size_t base = out.size();
      note_offsets(base, local_offsets);
      out += content;
      out += "\n</tool_response>";
      if (last_in_group) {
        out += "<|role_end|>";
      }
    } else {
      std::vector<std::size_t> local_offsets;
      const std::string content = RenderContent(
          message.parts, message.content, true, options.add_vision_id,
          &image_count, &video_count, &local_offsets);
      out += "<role>" + message.role + "</role>";
      const std::size_t base = out.size();
      note_offsets(base, local_offsets);
      out += content;
      out += "<|role_end|>";
    }
  }
  if (boundaries != nullptr) {
    boundaries->prompt_bytes = out.size();
  }
  if (options.add_generation_prompt) {
    out += LingGenerationPrompt(options.enable_thinking);
  }
  return out;
}

namespace {

using ScannedToolArgument = ext::ScannedToolArgument;
using ScannedToolCall = ext::ScannedToolCall;

void ScanLingToolCallsImpl(
    std::string_view text, std::span<const std::string_view> markers,
    std::vector<ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans, bool partial) {
  std::size_t cursor = 0;
  while (cursor < text.size()) {
    std::size_t begin = std::string_view::npos;
    std::string_view marker;
    for (const auto m : markers) {
      const auto at = text.find(m, cursor);
      if (at < begin) {
        begin = at;
        marker = m;
      }
    }
    if (begin == std::string_view::npos) {
      return;
    }
    const std::size_t open_end = begin + marker.size();
    ScannedToolCall call;
    std::size_t at = open_end;
    const auto name_end = text.find_first_of("< \t\r\n", at);
    if (name_end == std::string_view::npos) {
      if (partial) {
        // The name is still streaming.
        return;
      }
      call.complete = false;
      call.valid = false;
      calls->push_back(std::move(call));
      return;
    }
    call.name = std::string(text.substr(at, name_end - at));
    at = name_end;
    bool valid = !call.name.empty();
    bool complete = false;
    while (at < text.size()) {
      while (at < text.size() &&
             std::isspace(static_cast<unsigned char>(text[at])) != 0) {
        ++at;
      }
      if (text.substr(at).starts_with("</tool_call>")) {
        at += 12;
        complete = true;
        break;
      }
      if (!text.substr(at).starts_with("<arg_key>")) {
        if (partial) {
          // Could still be whitespace or a partial tag.
          const auto rem = text.substr(at);
          bool prefix = std::string_view("<arg_key>").starts_with(rem) ||
                        std::string_view("</tool_call>").starts_with(rem);
          if (prefix) {
            valid = false;
            break;
          }
        }
        valid = false;
        break;
      }
      at += 9;
      const auto key_end = text.find("</arg_key>", at);
      if (key_end == std::string_view::npos) {
        valid = false;
        break;
      }
      const std::string key(text.substr(at, key_end - at));
      at = key_end + 10;
      while (at < text.size() &&
             std::isspace(static_cast<unsigned char>(text[at])) != 0) {
        ++at;
      }
      if (!text.substr(at).starts_with("<arg_value>")) {
        valid = false;
        break;
      }
      at += 11;
      const auto value_end = text.find("</arg_value>", at);
      if (value_end == std::string_view::npos) {
        if (partial && !key.empty()) {
          call.unfinished =
              ScannedToolArgument{.name = key,
                                  .value = std::string(text.substr(at)),
                                  .is_string = true};
        }
        valid = false;
        break;
      }
      call.arguments.push_back(ScannedToolArgument{
          .name = key,
          .value = std::string(text.substr(at, value_end - at)),
          .is_string = true});
      at = value_end + 12;
    }
    call.valid = valid && complete;
    call.complete = complete;
    if (complete) {
      calls->push_back(std::move(call));
      if (spans != nullptr) {
        spans->emplace_back(begin, at);
      }
      cursor = at;
    } else if (partial) {
      if (valid || call.unfinished.has_value()) {
        calls->push_back(std::move(call));
      }
      return;
    } else {
      // Malformed call: report it so the host rejects it as a call and keeps
      // skipping to the next marker.
      calls->push_back(std::move(call));
      cursor = open_end;
    }
  }
}

void ScanLingToolCalls(std::string_view text,
                       std::span<const std::string_view> markers,
                       std::vector<ScannedToolCall>* calls,
                       std::vector<std::pair<std::size_t, std::size_t>>* spans,
                       bool partial) {
  ScanLingToolCallsImpl(text, markers, calls, spans, partial);
}

}  // namespace

LingParsedOutput ParseLing3Output(std::string_view text) {
  LingParsedOutput out;
  if (!text.empty() && text.back() == '\0') {
    text.remove_suffix(1);
  }
  // Drop a leading assistant role tag if the input includes it.
  if (text.starts_with("<role>ASSISTANT</role>")) {
    text.remove_prefix(std::string_view("<role>ASSISTANT</role>").size());
    if (!text.empty() && text.front() == '\n') {
      text.remove_prefix(1);
    }
  }
  constexpr std::string_view kThinkOpen = "<think>";
  constexpr std::string_view kThinkClose = "</think>";
  constexpr std::string_view kCallOpen = "<tool_call>";
  if (text.starts_with(kThinkOpen)) {
    text.remove_prefix(kThinkOpen.size());
  }
  std::size_t reasoning_end = text.size();
  std::size_t cursor = 0;
  {
    const auto close_think = text.find(kThinkClose);
    const auto open_call = text.find(kCallOpen);
    if (close_think != std::string_view::npos && close_think < reasoning_end) {
      reasoning_end = close_think;
    }
    if (open_call != std::string_view::npos && open_call < reasoning_end) {
      reasoning_end = open_call;
    }
    (void)cursor;
  }
  // If a tool call opens before </think>, reasoning ends at the call.
  out.reasoning = LstripNewlines(text.substr(0, reasoning_end));
  while (!out.reasoning.empty() && out.reasoning.back() == '\n') {
    out.reasoning.pop_back();
  }
  if (reasoning_end < text.size() &&
      text.substr(reasoning_end).starts_with(kThinkClose)) {
    cursor = reasoning_end + kThinkClose.size();
  } else {
    cursor = reasoning_end;
  }
  while (cursor < text.size() &&
         std::isspace(static_cast<unsigned char>(text[cursor])) != 0) {
    ++cursor;
  }
  const auto first_call = text.find(kCallOpen, cursor);
  std::size_t content_end =
      first_call == std::string_view::npos ? text.size() : first_call;
  if (const auto role_end = text.find("<|role_end|>", cursor);
      role_end != std::string_view::npos && role_end < content_end) {
    content_end = role_end;
  }
  out.content = std::string(text.substr(cursor, content_end - cursor));
  if (first_call == std::string_view::npos) {
    return out;
  }
  std::string_view rest = text.substr(first_call);
  const std::array<std::string_view, 1> markers = {kCallOpen};
  std::vector<ext::ScannedToolCall> scanned;
  ScanLingToolCallsImpl(rest, markers, &scanned, nullptr, false);
  for (const auto& call : scanned) {
    LingParsedToolCall parsed;
    parsed.name = call.name;
    for (const auto& arg : call.arguments) {
      parsed.arguments.push_back(LingParsedToolArgument{
          .name = arg.name, .value = arg.value, .is_string = arg.is_string});
    }
    out.tool_calls.push_back(std::move(parsed));
  }
  return out;
}

ext::ToolDialect Ling3ToolDialect() {
  return {
      .markers = {"<tool_call>"},
      .reasoning_markers = {"<tool_call>"},
      .closers = {},
      .scan_tool_calls = &ScanLingToolCalls,
      .id = "ling3",
      .syntax =
          sampling::JsonConstraint::ToolSyntax{
              .open = "<tool_call>",
              .name_suffix = "\n",
              .close = "\n</tool_call>",
              .call_separator = "\n",
              .name_delimiters = "\n \t<",
              .tagged =
                  sampling::JsonConstraint::TaggedArguments{
                      .parameter_open = "<arg_key>",
                      .raw_value_open = "</arg_key>\n<arg_value>",
                      .typed_value_open = "</arg_key>\n<arg_value>",
                      .value_close = "</arg_value>",
                      .parameter_separator = "\n",
                  },
          },
  };
}

}  // namespace gufo::models::ling32_air
