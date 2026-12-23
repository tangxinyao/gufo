"""Minimal end-to-end checks for Ling-3.2-air (bailingmoe3).

This is deliberately a small, model-specific gate rather than a full sweep:
one greedy text turn, a short cached replay, a bounded long-context turn, a
reasoning turn, a required ling3 tool call, speculative draft accounting and
(when a projector is loaded) one vision request with cached replay.
"""

import base64
import json
import struct
import sys
import zlib

LONG_CONTEXT_TOKENS = 1024
LONG_CONTEXT_RECORD = (
    "Background record: this ordinary note has no new instructions.\n")


def check_ling32_air(client, model, checks, chat_result, vision=False,
                     speculative="off", context=8192, server_log=None):
    if context < LONG_CONTEXT_TOKENS:
        raise ValueError(
            f"ling32-air needs --context >= {LONG_CONTEXT_TOKENS}")

    def record(name, result):
        checks[name] = result
        print(f"CHECK {name}", file=sys.stderr, flush=True)
        return result

    extra = {"seed": 41, "presence_penalty": 0, "frequency_penalty": 0}
    no_thinking = {"chat_template_kwargs": {"enable_thinking": False}}

    # 1. Plain greedy text generation.
    text_request = {
        "model": model,
        "messages": [{"role": "user", "content": "The capital of France is"}],
        "temperature": 0,
        "max_completion_tokens": 8,
        "extra_body": {**extra, **no_thinking, "cache_prompt": False},
    }
    text = record("ling32_text", chat_result(client, text_request))
    assert text["finish"] in ("stop", "length"), text
    assert text["text"].strip() or text["reasoning"].strip(), text
    assert text["usage"]["prompt_tokens"] > 0, text

    # 2. Cache capture and exact replay of the same prompt.
    cache_request = {
        "model": model,
        "messages": [{"role": "user", "content": "Name the capital of France."}],
        "temperature": 0,
        "max_completion_tokens": 8,
        "extra_body": {**extra, **no_thinking, "cache_prompt": True},
    }
    cold = record("ling32_cache_cold", chat_result(client, cache_request))
    warm = record("ling32_cache_warm", chat_result(client, cache_request, True))
    assert warm["text"] == cold["text"], (cold, warm)
    assert warm["reasoning"] == cold["reasoning"], (cold, warm)
    assert warm["finish"] == cold["finish"], (cold, warm)
    usage = warm["usage"]
    total = usage["prompt_tokens"]
    cached = usage["cached_tokens"]
    prefill = usage["gufo"]["prefill_tokens"]
    assert cached > 0 and prefill < total, warm
    assert cached + prefill == total, warm

    # 3. Bounded long-context history with a cached replay. Size it from the
    # server's own tokenizer so the smallest history crosses the floor.
    def count_tokens(system):
        response = client.post(
            "/chat/completions/input_tokens", cast_to=object,
            body={
                "model": model,
                "reasoning_effort": "none",
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": "Reply with only LANTERN."},
                ],
            })
        return response["input_tokens"]

    def system_text(records):
        return ("Remember the secret keyword LANTERN.\n" +
                LONG_CONTEXT_RECORD * records)

    records = 80
    tokens = count_tokens(system_text(records))
    if tokens < LONG_CONTEXT_TOKENS:
        step = 50
        added = count_tokens(system_text(records + step)) - tokens
        assert added > 0, (tokens, records)
        records += max(1, -(-(LONG_CONTEXT_TOKENS - tokens) * step // added))
    long_request = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_text(records)},
            {"role": "user", "content": "Reply with only LANTERN."},
        ],
        "temperature": 0,
        "max_completion_tokens": 8,
        "extra_body": {**extra, **no_thinking, "cache_prompt": True},
    }
    long_cold = record("ling32_long_context",
                       chat_result(client, long_request))
    long_usage = long_cold["usage"]
    assert long_usage["prompt_tokens"] >= LONG_CONTEXT_TOKENS, long_usage
    assert "LANTERN" in long_cold["text"], long_cold
    long_warm = record("ling32_long_context_replay",
                       chat_result(client, long_request, True))
    assert long_warm["text"] == long_cold["text"], (long_cold, long_warm)
    replay = long_warm["usage"]
    # A partial KV range restore can produce the same text by replaying the
    # missing tail. Require the entire identical prompt, not just a cache hit.
    assert replay["cached_tokens"] == replay["prompt_tokens"] == long_usage["prompt_tokens"], long_warm
    assert replay["gufo"]["prefill_tokens"] == 0, long_warm
    assert replay["gufo"]["cache_restore_bytes"] > 0, long_warm
    # Ling MTP frontier restore must resume the same proposal sequence,
    # not silently fall back to target-only generation on a complete hit.
    if speculative != "off":
        assert replay["gufo"]["draft_rounds"] == long_usage["gufo"]["draft_rounds"] > 0, long_warm
        assert replay["draft_tokens"] == long_usage["draft_tokens"] > 0, long_warm
        assert (0 <= replay["draft_tokens_accepted"] == long_usage["draft_tokens_accepted"]
                <= replay["draft_tokens"]), long_warm

    # 4. Thinking enabled: the reasoning is separated from visible content.
    think_request = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": "What is 4 + 5? Think briefly, then answer with only 9.",
        }],
        "reasoning_effort": "high",
        "temperature": 0,
        "max_completion_tokens": 64,
        "extra_body": {**extra, "cache_prompt": False},
    }
    thought = record("ling32_thinking",
                     chat_result(client, think_request))
    assert thought["reasoning"].strip(), thought
    assert thought["finish"] in ("stop", "length"), thought
    assert "<think>" not in thought["text"] and \
        "</think>" not in thought["text"], thought

    # 5. A required ling3 tool call.
    function = {
        "name": "get_weather",
        "description": "Get the weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    }
    tool_request = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": "What is the weather in Paris? Use the get_weather tool.",
        }],
        "tools": [{"type": "function", "function": function}],
        "tool_choice": "required",
        "parallel_tool_calls": False,
        "reasoning_effort": "none",
        "temperature": 0,
        "max_completion_tokens": 64,
        "extra_body": {**extra, "cache_prompt": False},
    }
    tool_result = record("ling32_tools", chat_result(client, tool_request))
    assert tool_result["finish"] == "tool_calls" and \
        len(tool_result["tools"]) == 1, tool_result
    call = tool_result["tools"][0]["function"]
    assert call["name"] == "get_weather", tool_result
    arguments = json.loads(call["arguments"])
    assert isinstance(arguments.get("city"), str) and \
        arguments["city"].strip(), tool_result

    # 6. Speculation accounting (drafts must actually execute when enabled).
    speculative_request = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": "Count from 1 to 10, separated by commas.",
        }],
        "temperature": 0,
        "max_completion_tokens": 16,
        "extra_body": {**extra, **no_thinking, "cache_prompt": False},
    }
    spec = record("ling32_speculative",
                  chat_result(client, speculative_request))
    usage = spec["usage"]
    draft_rounds = usage["gufo"]["draft_rounds"]
    draft_tokens = usage["draft_tokens"]
    draft_accepted = usage["draft_tokens_accepted"]
    if speculative != "off":
        assert draft_rounds > 0 and draft_tokens > 0, spec
        assert 0 <= draft_accepted <= draft_tokens, spec
    else:
        assert draft_rounds == 0 and draft_tokens == 0, spec

    # 7. Prompt lookup copy, cache replay and non-greedy fallback.
    copy_code = (
        "def rolling_average(values, window):\n"
        "    if window <= 0:\n"
        "        raise ValueError('window must be positive')\n"
        "    if len(values) < window:\n"
        "        return []\n"
        "    totals = [sum(values[:window])]\n"
        "    for i in range(window, len(values)):\n"
        "        totals.append(totals[-1] - values[i - window] + values[i])\n"
        "    return [total / window for total in totals]\n")
    copy_prompt = (
        "Copy the following Python function back to me exactly, character for "
        "character, without adding explanations:\n\n```python\n" +
        copy_code + "```\n")
    copy_request = {
        "model": model,
        "messages": [{"role": "user", "content": copy_prompt}],
        "temperature": 0,
        "max_completion_tokens": 64,
        "extra_body": {**extra, **no_thinking, "cache_prompt": True},
    }
    log_offset = server_log.stat().st_size if server_log else 0
    copy_cold = record("ling32_lookup_copy", chat_result(client, copy_request))
    assert "def rolling_average(values, window):" in copy_cold["text"], copy_cold
    copy_usage = copy_cold["usage"]
    if speculative != "off":
        proposed = copy_usage["draft_tokens"]
        accepted = copy_usage["draft_tokens_accepted"]
        assert proposed > 0 and accepted > proposed / 2, copy_cold
        if server_log is not None:
            appended = server_log.read_text()[log_offset:]
            assert "lookup_proposed=" in appended and "lookup_accepted=" in appended, appended
    else:
        assert copy_usage["draft_tokens"] == 0, copy_cold
    copy_warm = record("ling32_lookup_replay",
                       chat_result(client, copy_request, True))
    assert copy_warm["text"] == copy_cold["text"], (copy_cold, copy_warm)
    assert copy_warm["usage"]["cached_tokens"] == copy_warm["usage"]["prompt_tokens"], copy_warm
    assert copy_warm["usage"]["gufo"]["prefill_tokens"] == 0, copy_warm
    sampled_request = {
        "model": model,
        "messages": [{"role": "user", "content": copy_prompt}],
        "temperature": 0.7,
        "seed": 7,
        "max_completion_tokens": 8,
        "extra_body": {**extra, **no_thinking, "cache_prompt": False},
    }
    sampled = record("ling32_sampling_fallback",
                     chat_result(client, sampled_request))
    assert (sampled["text"].strip() or sampled["reasoning"].strip()), sampled
    sampled_usage = sampled["usage"]
    assert sampled_usage["gufo"]["draft_rounds"] == 0 and sampled_usage["draft_tokens"] == 0, sampled

    # 8. Vision input and its continuation-cache identity.
    if vision:
        def chunk(kind, payload):
            return (struct.pack(">I", len(payload)) + kind + payload
                    + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF))
        rgb = bytes((255, 0, 0))
        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", 128, 128, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress((b"\0" + rgb * 128) * 128))
               + chunk(b"IEND", b""))
        image_url = "data:image/png;base64," + base64.b64encode(png).decode()
        vision_request = {
            "model": model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text":
                     "Name the dominant color in this image. "
                     "Reply with one lowercase English color name only."},
                ],
            }],
            "reasoning_effort": "none",
            "temperature": 0,
            "max_completion_tokens": 8,
            "extra_body": {**extra, "cache_prompt": True},
        }
        image_result = record("ling32_vision",
                              chat_result(client, vision_request))
        assert "red" in image_result["text"].strip().lower(), image_result
        assert image_result["usage"]["prompt_tokens"] > 20, image_result
        replay_result = record("ling32_vision_replay",
                               chat_result(client, vision_request, True))
        assert replay_result["text"] == image_result["text"], \
            (image_result, replay_result)
        image_hit = replay_result["usage"]
        assert (image_hit["cached_tokens"] == image_hit["prompt_tokens"]
                == image_result["usage"]["prompt_tokens"]), replay_result
        assert image_hit["gufo"]["prefill_tokens"] == 0, replay_result
        assert image_hit["gufo"]["cache_restore_bytes"] > 0, replay_result
