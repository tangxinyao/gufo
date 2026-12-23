#!/usr/bin/env python3
"""Compare two ling32_precision_eval output directories.

Computes teacher-forcing logits metrics (exactly aligned rows), top-k
agreement, KL/NLL/PPL, routing agreement, KDA/KV/hidden/layer errors.
Usage: compare_precision.py <exact_dir> <candidate_dir> [--json OUT]
"""
import argparse
import json
import math
import os
import struct
import sys

import numpy as np


def load_f32(path):
    if not os.path.exists(path):
        return None
    return np.fromfile(path, dtype=np.float32)


def load_meta(d):
    with open(os.path.join(d, "meta.json")) as f:
        return json.load(f)


def softmax_logprobs(logits):
    x = logits.astype(np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    z = x - m
    lse = np.log(np.sum(np.exp(z), axis=-1, keepdims=True))
    return z - lse


def metrics(ref, got):
    ref = ref.astype(np.float64)
    got = got.astype(np.float64)
    d = np.abs(ref - got)
    nr = np.linalg.norm(ref)
    ng = np.linalg.norm(got)
    dot = np.sum(ref * got)
    rel = np.linalg.norm(ref - got) / nr if nr > 0 else 0.0
    cos = dot / (nr * ng) if nr > 0 and ng > 0 else 1.0
    return {
        "max_abs": float(np.max(d)) if d.size else 0.0,
        "mean_abs": float(np.mean(d)) if d.size else 0.0,
        "rmse": float(np.sqrt(np.mean(d * d))) if d.size else 0.0,
        "rel_l2": float(rel),
        "cosine": float(cos),
        "p50": float(np.percentile(d, 50)) if d.size else 0.0,
        "p95": float(np.percentile(d, 95)) if d.size else 0.0,
        "p99": float(np.percentile(d, 99)) if d.size else 0.0,
        "nan_inf": int(np.sum(~np.isfinite(got))),
    }


def logits_metrics(ref, got):
    # ref/got: [rows, vocab]
    if ref.shape != got.shape:
        return {"error": f"shape mismatch {ref.shape} vs {got.shape}"}
    out = metrics(ref, got)
    rows = ref.shape[0]
    if rows == 0:
        return out
    ref_top1 = np.argmax(ref, axis=1)
    got_top1 = np.argmax(got, axis=1)
    out["top1_agreement"] = float(np.mean(ref_top1 == got_top1))
    # top-k overlap
    for k in (5, 10):
        ref_idx = np.argpartition(-ref, k - 1, axis=1)[:, :k]
        got_idx = np.argpartition(-got, k - 1, axis=1)[:, :k]
        overlap = []
        for r in range(rows):
            a = set(ref_idx[r].tolist())
            b = set(got_idx[r].tolist())
            overlap.append(len(a & b) / k)
        out[f"top{k}_overlap"] = float(np.mean(overlap))
    # Numerically stable KL(P_exact || P_candidate) and NLL/PPL using target
    # token = argmax of exact logits? Teacher-forcing target is provided by
    # callers via nll separately; KL is distribution shift.
    lp_ref = softmax_logprobs(ref)
    lp_got = softmax_logprobs(got)
    p_ref = np.exp(lp_ref)
    kl = np.sum(p_ref * (lp_ref - lp_got), axis=1)
    out["kl_mean"] = float(np.mean(kl))
    out["kl_max"] = float(np.max(kl))
    out["kl_p50"] = float(np.median(kl))
    out["kl_p95"] = float(np.percentile(kl, 95))
    out["kl_p99"] = float(np.percentile(kl, 99))
    out["kl_per_row"] = [float(x) for x in kl]
    out["rows"] = int(rows)
    out["samples"] = int(ref.size)
    # Top-1 margin comparison (exact argmax margin, candidate margin on same
    # or own top1). Use sorted values.
    rpart = np.partition(ref, -2, axis=1)
    gpart = np.partition(got, -2, axis=1)
    rmargin = rpart[:, -1] - rpart[:, -2]
    gmargin = gpart[:, -1] - gpart[:, -2]
    diff = ref_top1 != got_top1
    out["top1_disagreements"] = int(np.sum(diff))
    out["top1_disagreement_exact_margin_mean"] = (
        float(np.mean(rmargin[diff])) if np.any(diff) else 0.0)
    out["top1_disagreement_candidate_margin_mean"] = (
        float(np.mean(gmargin[diff])) if np.any(diff) else 0.0)
    out["top1_margin_mean"] = float(np.mean(rmargin))
    return out


def route_metrics(ref_dir, got_dir):
    rp = os.path.join(ref_dir, "routes.tsv")
    gp = os.path.join(got_dir, "routes.tsv")
    if not os.path.exists(rp) or not os.path.exists(gp):
        return None

    def load(path):
        rows = {}
        weights = {}
        with open(path) as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) < 5:
                    continue
                layer, row, slot = int(p[0]), int(p[1]), int(p[2])
                key = (layer, row)
                rows.setdefault(key, []).append(int(p[3]))
                weights.setdefault(key, []).append(float(p[4]))
        return rows, weights

    r, rw = load(rp)
    g, gw = load(gp)
    common = sorted(set(r) & set(g))
    if not common:
        return {"error": "no common routing rows"}
    top1 = 0
    topk_overlap = 0
    topk = 8
    weight_diff = []
    expert_diff = 0
    for k in common:
        a = r[k]
        b = g[k]
        top1 += int(a[0] == b[0])
        topk_overlap += len(set(a) & set(b)) / max(1, len(set(a) | set(b)))
        weight_diff.append(np.max(np.abs(np.array(rw[k]) - np.array(gw[k]))))
        expert_diff += int(a != b)
    selected_set = 0
    for k in common:
        if set(r[k]) == set(g[k]):
            selected_set += 1
    return {
        "rows": len(common),
        "route_rows": len(common),
        "route_layers": len(set(k[0] for k in common)),
        # Slot 0 is the highest-score expert of the selected top-k set.
        "first_expert_agreement": top1 / len(common),
        # Backward-compatible key name; same definition as above.
        "top1_set_agreement": top1 / len(common),
        "selected_set_agreement": selected_set / len(common),
        "topk_jaccard_mean": topk_overlap / len(common),
        "exact_route_order_agreement": 1.0 - expert_diff / len(common),
        "routing_weight_max_abs_mean": float(np.mean(weight_diff)),
        "routing_weight_max_abs_max": float(np.max(weight_diff)),
    }


def state_metrics(ref_dir, got_dir, meta):
    out = {}
    for tag in ("prefill", "decode"):
        rp = os.path.join(ref_dir, f"kda_{tag}.bin")
        gp = os.path.join(got_dir, f"kda_{tag}.bin")
        if os.path.exists(rp) and os.path.exists(gp):
            r = np.fromfile(rp, dtype=np.uint8).view(np.float32)
            g = np.fromfile(gp, dtype=np.uint8).view(np.float32)
            out[f"kda_{tag}"] = metrics(r, g)
    kv = {}
    for f in sorted(os.listdir(ref_dir)):
        if not f.startswith("kv_") or not f.endswith(".bin"):
            continue
        gp = os.path.join(got_dir, f)
        if not os.path.exists(gp):
            continue
        r = np.fromfile(os.path.join(ref_dir, f), dtype=np.float32)
        g = np.fromfile(gp, dtype=np.float32)
        kv[f] = metrics(r, g)
    if kv:
        # aggregate over sampled rows/layers
        out["kv"] = {
            "files": len(kv),
            "max_abs": max(v["max_abs"] for v in kv.values()),
            "mean_abs": float(np.mean([v["mean_abs"] for v in kv.values()])),
            "rel_l2_mean": float(np.mean([v["rel_l2"] for v in kv.values()])),
            "cosine_min": min(v["cosine"] for v in kv.values()),
            "per_file": kv,
        }
    return out


def layer_metrics(ref_dir, got_dir):
    out = {}
    files = sorted(f for f in os.listdir(ref_dir)
                   if f.startswith("layer_capture_") and f.endswith(".f32"))
    for f in files:
        gp = os.path.join(got_dir, f)
        if not os.path.exists(gp):
            continue
        r = load_f32(os.path.join(ref_dir, f))
        g = load_f32(gp)
        out[f] = metrics(r, g)
    return out


def load_tokens(path):
    if not os.path.exists(path):
        return None
    return np.fromfile(path, dtype=np.uint32)


def nll_ppl(ref_dir, got_dir, meta):
    """Teacher-forcing NLL/PPL on shifted prompt tokens and forced decode."""
    vocab = meta["vocab_size"]
    out = {}
    # Prompt all-position logits: row i predicts prompt[i+1].
    ptokens = load_tokens(os.path.join(got_dir, "prompt_tokens.bin"))
    refp = load_f32(os.path.join(ref_dir, "prompt_logits.f32"))
    gotp = load_f32(os.path.join(got_dir, "prompt_logits.f32"))
    if (ptokens is not None and len(ptokens) >= 2 and refp is not None and
            gotp is not None and len(refp) == len(gotp) ==
            len(ptokens) * vocab):
        ref = refp.reshape(len(ptokens), vocab)[:-1]
        got = gotp.reshape(len(ptokens), vocab)[:-1]
        target = ptokens[1:].astype(np.int64)
        n = len(target)
        lp_ref = softmax_logprobs(ref)
        lp_got = softmax_logprobs(got)
        nll_ref = -float(np.mean(lp_ref[np.arange(n), target]))
        nll_got = -float(np.mean(lp_got[np.arange(n), target]))
        out["prompt"] = {
            "logits_rows": int(len(ptokens)),
            "target_tokens": n,
            "nll_exact": nll_ref,
            "nll_candidate": nll_got,
            "nll_delta": nll_got - nll_ref,
            "ppl_exact": float(math.exp(nll_ref)),
            "ppl_candidate": float(math.exp(nll_got)),
            "ppl_relative_delta": float(math.exp(nll_got) / math.exp(nll_ref) - 1.0),
        }
    # Forced decode tokens: decode_logits row i predicts read decode token i.
    dtokens = load_tokens(os.path.join(got_dir, "decode_tokens.bin"))
    refd = load_f32(os.path.join(ref_dir, "decode_logits.f32"))
    gotd = load_f32(os.path.join(got_dir, "decode_logits.f32"))
    if (dtokens is not None and len(dtokens) > 0 and refd is not None and
            gotd is not None and len(refd) == len(gotd) ==
            len(dtokens) * vocab):
        ref = refd.reshape(len(dtokens), vocab)
        got = gotd.reshape(len(dtokens), vocab)
        target = dtokens.astype(np.int64)
        n = len(target)
        lp_ref = softmax_logprobs(ref)
        lp_got = softmax_logprobs(got)
        nll_ref = -float(np.mean(lp_ref[np.arange(n), target]))
        nll_got = -float(np.mean(lp_got[np.arange(n), target]))
        out["decode"] = {
            "logits_rows": int(len(dtokens)),
            "target_tokens": n,
            "nll_exact": nll_ref,
            "nll_candidate": nll_got,
            "nll_delta": nll_got - nll_ref,
            "ppl_exact": float(math.exp(nll_ref)),
            "ppl_candidate": float(math.exp(nll_got)),
            "ppl_relative_delta": float(math.exp(nll_got) / math.exp(nll_ref) - 1.0),
        }
    if not out:
        return None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exact_dir")
    ap.add_argument("candidate_dir")
    ap.add_argument("--json")
    args = ap.parse_args()
    em = load_meta(args.exact_dir)
    cm = load_meta(args.candidate_dir)
    vocab = em["vocab_size"]
    prompt_rows = em["prompt_logits_rows"]
    refp = load_f32(os.path.join(args.exact_dir, "prompt_logits.f32"))
    gotp = load_f32(os.path.join(args.candidate_dir, "prompt_logits.f32"))
    refd = load_f32(os.path.join(args.exact_dir, "decode_logits.f32"))
    gotd = load_f32(os.path.join(args.candidate_dir, "decode_logits.f32"))
    out = {
        "exact": em,
        "candidate": cm,
        "policy": cm.get("policy"),
        "dispatch": cm.get("dispatch"),
        "metrics_source": {
            "prompt_tokens": em.get("prompt_tokens"),
            "decode_tokens": em.get("decode_tokens"),
            "prompt_logits_rows": prompt_rows,
            "decode_logits_rows": meta_decode_len(em),
            "decode_target_tokens": meta_decode_len(em),
            "vocab_size": vocab,
            "hidden_size": em.get("hidden_size"),
            "kda_state_floats": int(em.get("kda_state_bytes", 0)) // 4,
            "kv_row_bytes": em.get("kv_row_bytes"),
            "kl_definition": "KL(P_exact || P_candidate) over full vocabulary in FP64 with stable log-softmax",
            "prompt_alignment": "row i is the logits after prompt token i; NLL target is prompt[i+1]",
            "decode_alignment": "row 0 duplicates the last prompt row (prefill frontier); row i>0 is logits after feeding decode[i-1]; NLL target for row i is decode_tokens[i]",
            "routing_definition": "prefill MoE rows; first_expert_agreement = slot0 equality, selected_set_agreement = full top-k set equality, jaccard over sets, order = slot-by-slot equality",
        },
    }
    if refp is not None and gotp is not None and refp.size == gotp.size:
        out["prompt_logits"] = logits_metrics(
            refp.reshape(-1, vocab), gotp.reshape(-1, vocab))
    else:
        out["prompt_logits"] = {"error": "missing or size mismatch"}
    if refd is not None and gotd is not None and refd.size == gotd.size:
        k = refd.size // vocab
        out["decode_logits"] = logits_metrics(
            refd.reshape(k, vocab), gotd.reshape(k, vocab))
        # exact-suffix distribution shift
        out["decode_logits"]["rows"] = k
    else:
        out["decode_logits"] = {"error": "missing or size mismatch"}
    # Also compute all-row combined metrics averaged over both sets.
    if "error" not in out["prompt_logits"] and "error" not in out["decode_logits"]:
        all_m = {}
        for key in ("max_abs", "mean_abs", "rmse", "rel_l2", "cosine",
                    "p50", "p95", "p99", "kl_mean", "top1_agreement",
                    "top5_overlap", "top10_overlap"):
            vals = []
            for block in ("prompt_logits", "decode_logits"):
                v = out[block].get(key)
                if v is not None:
                    vals.append(v)
            if vals:
                all_m[key] = float(np.mean(vals))
        out["combined_logits"] = all_m
    refh = load_f32(os.path.join(args.exact_dir, "prompt_last_hidden.f32"))
    goth = load_f32(os.path.join(args.candidate_dir, "prompt_last_hidden.f32"))
    if refh is not None and goth is not None:
        out["prompt_last_hidden"] = metrics(refh, goth)
    refdh = load_f32(os.path.join(args.exact_dir, "decode_hidden.f32"))
    gotdh = load_f32(os.path.join(args.candidate_dir, "decode_hidden.f32"))
    if refdh is not None and gotdh is not None and refdh.size == gotdh.size:
        out["decode_hidden"] = metrics(refdh, gotdh)
    routes = route_metrics(args.exact_dir, args.candidate_dir)
    if routes:
        out["routing"] = routes
    nll = nll_ppl(args.exact_dir, args.candidate_dir, cm)
    if nll:
        out["nll_ppl"] = nll
    state = state_metrics(args.exact_dir, args.candidate_dir, cm)
    if state:
        out["state"] = state
    layers = layer_metrics(args.exact_dir, args.candidate_dir)
    if layers:
        out["layers"] = layers
        out["metrics_source"]["layer_capture_files"] = len(layers)
    text = json.dumps(out, indent=2)
    if args.json:
        with open(args.json, "w") as f:
            f.write(text + "\n")
    else:
        print(text)


def meta_decode_len(meta):
    return int(meta.get("decode_tokens", 0))


if __name__ == "__main__":
    main()
