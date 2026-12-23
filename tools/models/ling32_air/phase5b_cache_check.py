#!/usr/bin/env python3
"""HTTP cache correctness checks against a running Ling-3.2-air server.

Covers greedy cold vs RAM restore, seeded sampled cold vs restore, a shared
system prefix with a different user turn, an independent retry, and recovery
after a cancelled streaming request. Emits one JSON summary for
`cache_correctness.csv`.
"""
import argparse
import http.client
import json
import os
import socket
import time
import urllib.parse

WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo "
         "lima mike november oscar papa quebec romeo sierra tango uniform").split()


def synth(seed, n):
    return " ".join(WORDS[(seed * 3 + i) % len(WORDS)] for i in range(n))


def post(url, path, body, timeout=600):
    u = urllib.parse.urlsplit(url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)
    conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = conn.getresponse()
    raw = r.read()
    conn.close()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {raw.decode()}")
    return json.loads(raw)


def chat(url, model, messages, *, temperature=0, seed=None, max_tokens=8,
         logprobs=False):
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": False,
    }
    if seed is not None:
        body["seed"] = seed
    if logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = 3
    reply = post(url, "/v1/chat/completions", body)
    usage = reply["usage"]
    gufo = usage.get("gufo", {})
    msg = reply["choices"][0]["message"]
    return {
        "text": msg.get("content") or "",
        "finish": reply["choices"][0].get("finish_reason"),
        "logprobs": reply["choices"][0].get("logprobs"),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "cached_tokens": usage.get("cached_tokens", 0),
        "prefill_tokens": gufo.get("prefill_tokens", 0),
        "ttft_ms": gufo.get("ttft_ms", 0.0),
        "reuse": gufo.get("component_cache", {}).get("reuse", "none"),
        "miss_reason": gufo.get("cache_miss_reason", ""),
    }


def cancel_stream(url, model, messages):
    u = urllib.parse.urlsplit(url)
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": 32,
        "stream": True,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    raw = json.dumps(body).encode()
    sock = socket.create_connection((u.hostname, u.port), timeout=30)
    req = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: {u.hostname}\r\n"
           f"Content-Type: application/json\r\nContent-Length: {len(raw)}\r\n"
           "Connection: close\r\n\r\n").encode() + raw
    sock.sendall(req)
    sock.settimeout(30)
    data = b""
    deadline = time.time() + 60
    while time.time() < deadline and b"data: " not in data:
        chunk = sock.recv(4096)
        if not chunk:
            break
        data += chunk
    sock.close()
    return len(data) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18093")
    ap.add_argument("--model", default="ling-3.2-air")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy",
                "https_proxy", "all_proxy"):
        os.environ.pop(key, None)
    rows = []

    def report(name, passed, detail=""):
        rows.append({"check": name, "passed": bool(passed), "detail": detail})
        print(f"{name}: {'PASS' if passed else 'FAIL'} {detail}", flush=True)

    system = "Global test system prompt phase5b-cache-check.\n" + synth(1, 900)
    prompt_a = [{"role": "system", "content": system},
                {"role": "user", "content": "Reply with only the word alpha."}]

    # Greedy cold then exact cached restore.
    cold = chat(args.url, args.model, prompt_a, max_tokens=12)
    warm = chat(args.url, args.model, prompt_a, max_tokens=12)
    report("greedy_exact_retry",
           warm["cached_tokens"] == warm["prompt_tokens"] and
           warm["prefill_tokens"] == 0 and warm["text"] == cold["text"] and
           warm["finish"] == cold["finish"],
           f"prompt={cold['prompt_tokens']} cached={warm['cached_tokens']} "
           f"prefill={warm['prefill_tokens']} text_equal={warm['text']==cold['text']}")

    # Seeded sampled request, cold then restore (same prompt, different seed
    # than the greedy run to avoid the cached greedy prompt boundary sharing).
    prompt_s = [{"role": "system", "content": system + "\nseeded"},
                {"role": "user", "content": "Count: one two three."}]
    seeded_cold = chat(args.url, args.model, prompt_s, temperature=0.8,
                       seed=777, max_tokens=12, logprobs=True)
    seeded_warm = chat(args.url, args.model, prompt_s, temperature=0.8,
                       seed=777, max_tokens=12, logprobs=True)
    report("seeded_sampled_retry",
           seeded_warm["cached_tokens"] == seeded_warm["prompt_tokens"] and
           seeded_warm["prefill_tokens"] == 0 and
           seeded_warm["text"] == seeded_cold["text"] and
           seeded_warm["logprobs"] == seeded_cold["logprobs"],
           f"prompt={seeded_cold['prompt_tokens']} "
           f"cached={seeded_warm['cached_tokens']} "
           f"text_equal={seeded_warm['text']==seeded_cold['text']}")

    # Same leading system prefix, different user turn: branch checkpoint must
    # restore the system prefix without mixing the old user turn state.
    branch = chat(args.url, args.model,
                  [{"role": "system", "content": system},
                   {"role": "user", "content": "What is two plus two? Answer 4 only."}],
                  max_tokens=8)
    report("same_system_new_user",
           branch["reuse"] in ("ram", "live") and
           branch["cached_tokens"] >= 0.9 * branch["prompt_tokens"] and
           branch["prefill_tokens"] <= 64,
           f"prompt={branch['prompt_tokens']} cached={branch['cached_tokens']} "
           f"prefill={branch['prefill_tokens']} ttft={branch['ttft_ms']:.1f}ms")

    # Cancellation during streaming, then a valid request must still complete.
    cancelled = cancel_stream(args.url, args.model,
                              [{"role": "system", "content": system},
                               {"role": "user", "content": "Write a long list of numbers."}])
    recovery = chat(args.url, args.model,
                    [{"role": "user", "content": "Say ok."}], max_tokens=4)
    report("cancellation_recovery", cancelled and bool(recovery["finish"]),
           f"stream_started={cancelled} recovery_finish={recovery['finish']}")

    # Context boundary: oversized request must be rejected cleanly.
    big = [{"role": "user", "content": synth(2, 60000)}]
    try:
        post(args.url, "/v1/chat/completions", {
            "model": args.model, "messages": big, "max_tokens": 1,
            "temperature": 0, "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False},
        })
        report("context_boundary_refused", False, "oversized request accepted")
    except Exception as error:
        report("context_boundary_refused", "400" in str(error) or "context" in str(error),
               str(error)[:120])

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"rows": rows}, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
