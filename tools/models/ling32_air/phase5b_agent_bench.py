#!/usr/bin/env python3
"""Deterministic synthetic Coding-Agent HTTP workloads W0-W7 for Ling-3.2-air.

Measures cold short chat, Pi-like long system prompt, live continuation,
tool-result injection, long-context tool turns, reopened sessions with a
shared system prefix, and different projects sharing only a global prompt.
All prompts are generated synthetically; no private session content is used.

Usage:
  phase5b_agent_bench.py --url http://127.0.0.1:18093 --model ling-3.2-air \
      --out raw/agent_workloads.json [--scenarios w0,w1,w2,w3,w4,w6,w7]
"""
import argparse
import http.client
import json
import os
import time
import urllib.parse

WORDS = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo "
    "lima mike november oscar papa quebec romeo sierra tango uniform victor "
    "whiskey xray yankee zulu river valley bridge timber stone lantern "
    "harvest market cloud field grain copper silver cedar orchard compass "
    "harbor meadow lantern quarry summit terrace window quiet garden paper "
    "engine memory kernel buffer context prompt cache token model layer"
).split()


def synth(seed, nwords):
    start = (seed * 17) % len(WORDS)
    return " ".join(WORDS[(start + i) % len(WORDS)] for i in range(nwords))


def post(url, path, body, timeout=1800):
    target = urllib.parse.urlsplit(url)
    conn = http.client.HTTPConnection(target.hostname, target.port, timeout=timeout)
    started = time.perf_counter()
    conn.request(
        "POST", path, json.dumps(body),
        {"Content-Type": "application/json"},
    )
    response = conn.getresponse()
    raw = response.read()
    wall = time.perf_counter() - started
    conn.close()
    if response.status != 200:
        raise RuntimeError(f"HTTP {response.status}: {raw.decode()}")
    return json.loads(raw), wall


def count_tokens(url, model, messages):
    body = {
        "model": model,
        "messages": messages,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    reply, _ = post(url, "/v1/chat/completions/input_tokens", body)
    return reply["input_tokens"]


def fit_content(url, model, target_tokens, seed, role="user"):
    words = max(1, int(target_tokens / 1.05))
    text = synth(seed, words)
    for _ in range(6):
        n = count_tokens(url, model, [{"role": role, "content": text}])
        if abs(n - target_tokens) <= max(8, target_tokens // 200):
            break
        words = max(1, round(words * target_tokens / max(1, n)))
        text = synth(seed, words)
    return text, count_tokens(url, model, [{"role": role, "content": text}])


def chat(url, model, messages, max_tokens=8, cache_prompt=True):
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
        "cache_prompt": cache_prompt,
        "stream": False,
    }
    reply, wall = post(url, "/v1/chat/completions", body)
    usage = reply.get("usage", {})
    gufo = usage.get("gufo", {})
    cache = gufo.get("component_cache", {})
    return reply, {
        "wall_s": wall,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "cached_tokens": usage.get("cached_tokens", 0),
        "prefill_tokens": gufo.get("prefill_tokens", 0),
        "generated_tokens": usage.get("completion_tokens", 0),
        "queue_ms": gufo.get("queue_ms", 0.0),
        "ttft_ms": gufo.get("ttft_ms", 0.0),
        "prefill_ms": gufo.get("prefill_ms", 0.0),
        "decode_ms": gufo.get("decode_ms", 0.0),
        "cache_restore_ms": gufo.get("cache_restore_ms", 0.0),
        "cache_snapshot_ms": gufo.get("cache_snapshot_ms", 0.0),
        "cache_reuse": cache.get("reuse", "none"),
        "cache_miss_reason": gufo.get("cache_miss_reason", ""),
        "cache_common_prefix_tokens": gufo.get("cache_common_prefix_tokens", 0),
        "cache_checkpoint_tokens": gufo.get("cache_checkpoint_tokens", 0),
        "cache_restore_bytes": gufo.get("cache_restore_bytes", 0),
        "cache_snapshot_bytes": gufo.get("cache_snapshot_bytes", 0),
        "finish": reply["choices"][0].get("finish_reason"),
        "text": reply["choices"][0]["message"].get("content", "")[:64],
    }


def check_w5(rows):
    """Every sibling tool turn must reuse at least the original prompt."""
    base = branches = 0
    for row in rows:
        if row["scenario"] == "w5_build_prefix":
            if base and branches != 3:
                raise ValueError("incomplete W5 branch sequence")
            base, branches = row["prompt_tokens"], 0
        elif row["scenario"] == "w5_long_context_tool":
            branches += 1
            cached = row["cached_tokens"]
            if not (0 < base <= cached < row["prompt_tokens"] and
                    row["prefill_tokens"] == row["prompt_tokens"] - cached and
                    row["cache_reuse"] in ("live", "ram")):
                raise ValueError(f"{row['detail']}: expected prefix >= {base}, "
                                 f"got {cached} cached, {row['prefill_tokens']} prefilled")
    if not base or branches != 3:
        raise ValueError("missing or incomplete W5 workload")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18093")
    ap.add_argument("--model", default="ling-3.2-air")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenarios", default="w0,w1,w2,w3,w4,w5,w6,w7")
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--global-words", type=int, default=1200)
    ap.add_argument("--w5-depth", type=int, action="append", choices=(8192, 16384, 32768),
                    help="repeat to select W5 depths (default: 16384, 32768)")
    ap.add_argument("--check-w5", action="store_true",
                    help="require full live/RAM branch reuse and compare the +2048 reply to uncached greedy")
    args = ap.parse_args()
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy",
                "https_proxy", "all_proxy"):
        os.environ.pop(key, None)
    selected = set(args.scenarios.split(","))
    if (args.check_w5 or args.w5_depth) and "w5" not in selected:
        ap.error("W5 options require w5 in --scenarios")
    rows = []
    controls = []

    def record(name, detail, metrics):
        row = {"scenario": name, "detail": detail, **metrics}
        rows.append(row)
        print(f"{name} {detail}: prompt={row['prompt_tokens']} "
              f"cached={row['cached_tokens']} prefill={row['prefill_tokens']} "
              f"ttft={row['ttft_ms']:.1f}ms wall={row['wall_s']:.2f}s "
              f"reuse={row['cache_reuse']}", flush=True)
        return row

    # Synthetic stable global prefix shared by project A and B.
    global_prefix = ("Global coding agent instructions [phase5b-{tag}].\n"
                     + synth(7, args.global_words) + "\n")
    system_a, n_sys_a = fit_content(args.url, args.model, 5200, 11)
    system_a = global_prefix + system_a
    system_b, _ = fit_content(args.url, args.model, 1200, 13)
    system_b = global_prefix + "Project B instructions:\n" + system_b

    # W0: short cold chat, cache bypassed.
    if "w0" in selected:
        msg, n = fit_content(args.url, args.model, 256, 21)
        _, m = chat(args.url, args.model,
                    [{"role": "user", "content": "phase5b-w0 " + msg}],
                    args.max_tokens, cache_prompt=False)
        record("w0_short_cold", f"~{n}tok", m)

    reply_a = "你好！有什么我可以帮你的吗？"
    conv_a = []
    if "w1" in selected or "w2" in selected or "w3" in selected or "w4" in selected or "w6" in selected:
        # W1: first Pi-like turn with full system prompt.
        conv_a = [
            {"role": "system", "content": system_a},
            {"role": "user", "content": "你好"},
        ]
        r, m = chat(args.url, args.model, conv_a, args.max_tokens)
        record("w1_cold_full_system", "5841-like system prompt", m)
        reply_a = r["choices"][0]["message"].get("content", "") or reply_a

    if "w6" in selected:
        # Reopen an equivalent new client conversation with same system, new user.
        _, m = chat(args.url, args.model, [
            {"role": "system", "content": system_a},
            {"role": "user", "content": "请用一句话说明法国的首都是哪里。"},
        ], args.max_tokens)
        record("w6_reopen_same_system", "same system, new user", m)
        # Exact same prompt retry.
        _, m = chat(args.url, args.model, [
            {"role": "system", "content": system_a},
            {"role": "user", "content": "请用一句话说明法国的首都是哪里。"},
        ], args.max_tokens)
        record("w6_exact_retry", "same prompt retry", m)

    if "w2" in selected:
        conv_a = conv_a + [
            {"role": "assistant", "content": reply_a},
        ]
        for inc in (16, 32, 64):
            text, n = fit_content(args.url, args.model, inc, 30 + inc)
            msgs = conv_a + [{"role": "user", "content": text}]
            r, m = chat(args.url, args.model, msgs, args.max_tokens)
            record("w2_small_increment", f"~{inc}tok ({n})", m)
            conv_a = msgs + [
                {"role": "assistant",
                 "content": r["choices"][0]["message"].get("content", "") or "ok"}
            ]

    if "w3" in selected:
        tool_text, n_tool = fit_content(args.url, args.model, 2829, 44)
        msgs = conv_a + [
            {"role": "user", "content": "<tool_response>\n" + tool_text + "\n</tool_response>"}
        ]
        r, m = chat(args.url, args.model, msgs, args.max_tokens)
        record("w3_medium_tool_output", f"~2829tok ({n_tool})", m)
        conv_a = msgs + [
            {"role": "assistant",
             "content": r["choices"][0]["message"].get("content", "") or "ok"}
        ]

    if "w4" in selected:
        # Expand to ~9K then inject ~7767-token tool output.
        fill, _ = fit_content(args.url, args.model, 3000, 55)
        base_msgs = conv_a + [{"role": "user", "content": fill}]
        # Warm this frontier; the prompt checkpoint ends at assistant framing
        # and is a prefix of the assistant reply plus next tool turn.
        r_base, m = chat(args.url, args.model, base_msgs, 1)
        record("w4_build_9k_frontier", "prefill to ~9K", m)
        tool_text, n_tool = fit_content(args.url, args.model, 7767, 66)
        msgs = base_msgs + [
            {"role": "assistant",
             "content": r_base["choices"][0]["message"].get("content", "") or "ok"},
            {"role": "user",
             "content": "<tool_response>\n" + tool_text + "\n</tool_response>"},
        ]
        r, m = chat(args.url, args.model, msgs, args.max_tokens)
        record("w4_large_tool_output", f"~7767tok ({n_tool})", m)
        conv_a = msgs + [
            {"role": "assistant",
             "content": r["choices"][0]["message"].get("content", "") or "ok"}
        ]

    if "w5" in selected:
        for depth in args.w5_depth or (16384, 32768):
            prefix, _ = fit_content(args.url, args.model, depth, 70 + depth // 4096)
            base_msgs = [{"role": "user", "content": prefix}]
            # Establish the prefix checkpoint/live frontier.
            r, m = chat(args.url, args.model, base_msgs, 1)
            record("w5_build_prefix", f"~{depth}tok", m)
            for add in (512, 2048, 4096):
                add_text, n_add = fit_content(args.url, args.model, add, 80 + add)
                msgs = base_msgs + [
                    {"role": "assistant",
                     "content": r["choices"][0]["message"].get("content", "") or "ok"},
                    {"role": "user",
                     "content": "<tool_response>\n" + add_text + "\n</tool_response>"},
                ]
                reply, m = chat(args.url, args.model, msgs, args.max_tokens)
                if args.check_w5 and add == 2048:
                    controls.append((depth, msgs, reply["choices"][0], m))
                record("w5_long_context_tool",
                       f"depth~{depth}, +{add}tok ({n_add})", m)

    if "w7" in selected:
        _, m = chat(args.url, args.model, [
            {"role": "system", "content": system_b},
            {"role": "user", "content": "Project B first question: summarize the build."},
        ], args.max_tokens)
        record("w7_project_b_first", "different project tail", m)
        _, m = chat(args.url, args.model, [
            {"role": "system", "content": system_b},
            {"role": "user", "content": "Project B second question: list test targets."},
        ], args.max_tokens)
        record("w7_project_b_reopen", "same project B system, new user", m)
        # Project A still restores its own prefix, not project B state.
        _, m = chat(args.url, args.model, [
            {"role": "system", "content": system_a},
            {"role": "user", "content": "Project A isolation check: summarize the build."},
        ], args.max_tokens)
        record("w7_project_a_isolation", "project A after project B", m)

    # Run controls last: even a bypass can replace the live generation state.
    for depth, msgs, warm, metrics in controls:
        cold, m = chat(args.url, args.model, msgs, args.max_tokens, cache_prompt=False)
        choice = cold["choices"][0]
        m["matches_warm"] = (m["cached_tokens"] == 0 and
                             m["prefill_tokens"] == m["prompt_tokens"] == metrics["prompt_tokens"] and
                             m["generated_tokens"] == metrics["generated_tokens"] > 0 and
                             choice["message"] == warm["message"] and
                             choice["finish_reason"] == warm["finish_reason"])
        record("w5_uncached_control", f"depth~{depth}, +2048", m)

    out = {"url": args.url, "model": args.model,
           "global_prefix_tokens": count_tokens(
               args.url, args.model,
               [{"role": "system", "content": global_prefix},
                {"role": "user", "content": "x"}]),
           "rows": rows}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.out}")
    if args.check_w5:
        check_w5(rows)
        if not controls or any(not row.get("matches_warm", True) for row in rows):
            raise SystemExit("W5 uncached control mismatch")


if __name__ == "__main__":
    main()
