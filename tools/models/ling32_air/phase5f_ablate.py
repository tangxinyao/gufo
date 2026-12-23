#!/usr/bin/env python3
"""Compare focused Ling FP16 ablations to Exact on one real teacher-forced stream."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

import compare_precision as cp


CLASSES = ("dense-ffn", "kda-input", "kda-gate", "kda-output", "mla-query",
           "mla-kv", "mla-gate", "mla-output", "shared-expert")
PRESETS = ("balanced-fp16", "dense-wmma-fp16", "expert-down-fp16",
           "sensitive-projection-exact", "selective-fp16-v2")
LAYERS = 42
MLA_LAYERS = range(5, LAYERS, 6)
DEFAULT_CHUNK = 512
FULL_PROMPT_LIMIT = 128  # Phase 5A.1 calibration and validation lengths
GATES = {"kl_mean_max": 0.01, "cosine_min": 0.999,
         "top1_agreement_min": 0.95, "ppl_relative_delta_max": 0.01}


def policy(case, trial=()):
    prefix, _, number = case.rpartition("-")
    if case == "trial" and trial:
        return ["--precision", "balanced-fp16", *trial]
    if case.startswith("trial-"):
        # Measure a single change without introducing balanced's rounding.
        name = case.removeprefix("trial-")
        base = "exact" if name.startswith("exact-") else "balanced-fp16"
        kernel = name.removeprefix("exact-")
        if kernel in ("mla-prefill", "mla-expanded"):
            return ["--precision", base, "--trial-" + kernel]
        op, _, value = kernel.rpartition("-")
        if op in ("gate-up", "mla-decode") and value.isdecimal():
            return ["--precision", base, "--trial-" + op, value]
    if case in PRESETS or case == "exact":
        return ["--precision", case]
    if case == "balanced-with-kda-output":
        # balanced-fp16 already keeps kda-output Exact. Remove only that mask.
        return ["--precision", "selective-wmma", "--ling-expert-down", "selective-fp16"]
    if prefix in ("balanced-layer", "balanced-first") and number.isdecimal():
        first = prefix == "balanced-first"
        if (1 if first else 0) <= int(number) < LAYERS:
            selector = f"first:{number}" if first else number
            return ["--precision", "balanced-fp16", "--ling-exact-layers", selector,
                    "--ling-expert-exact-layers", selector]
    name, sep, layer = case.partition("@")
    if name.startswith("only-") and name[5:] in CLASSES:
        # Exact masks are ORed, so complement both to isolate a class at a layer.
        flags = ["--precision", "dense-wmma-fp16", "--ling-exact-classes",
                 ",".join(c for c in CLASSES if c != name[5:])]
        if not sep:
            return flags
        if layer in map(str, range(LAYERS)):
            others = [str(i) for i in range(LAYERS) if str(i) != layer]
            return flags + ["--ling-exact-layers", ",".join(others)]
    raise ValueError(f"invalid case: {case}")


def routes(directory, rows):
    # LingGpuModel captures only chunk_row_start == 0. Require every top-8
    # slot for all 40 MoE trunk layers, not just the intersection of two dumps.
    data = np.loadtxt(directory / "routes.tsv", delimiter="\t")
    if data.shape != ((LAYERS - 2) * rows * 8, 5) or not np.isfinite(data).all():
        raise ValueError(f"{directory}: incomplete or nonfinite routes")
    data = data.reshape(LAYERS - 2, rows, 8, 5)
    experts = data[..., 3].astype(int)
    if not ((data[..., 0] == np.arange(2, LAYERS)[:, None, None]).all()
            and (data[..., 1] == np.arange(rows)[:, None]).all()
            and (data[..., 2] == np.arange(8)).all()
            and (data[..., 3] == experts).all() and experts.min() >= 0
            and experts.max() < 512 and np.diff(np.sort(experts), axis=-1).all()):
        raise ValueError(f"{directory}: invalid routing alignment or experts")
    return experts, data[..., 4]


def routing(exact, candidate):
    ref, ref_weights = exact
    got, got_weights = candidate
    result = {"prefill_rows_per_layer": ref.shape[1],
              "weight_max_abs": float(np.max(np.abs(ref_weights - got_weights)))}
    for key, diff in (("order", (ref != got).any(axis=-1)),
                      ("top1", ref[..., 0] != got[..., 0]),
                      ("set", (np.sort(ref) != np.sort(got)).any(axis=-1))):
        result[key + "_agreement"] = 1 - float(diff.mean())
        first = None
        if diff.any():
            i, row = map(int, np.argwhere(diff)[0])
            first = dict(layer=i + 2, row=row, exact=ref[i, row].tolist(),
                         candidate=got[i, row].tolist())
        result["first_" + key] = first
    return result


def capture(path, rows, width):
    if width <= 0 or path.stat().st_size != rows * width * 4:
        raise ValueError(f"{path}: wrong capture size")
    data = np.memmap(path, dtype="<f4", mode="r", shape=(rows, width))
    if not np.isfinite(data).all() or not data.any(axis=1).all():
        raise ValueError(f"{path}: nonfinite or empty row")
    return data


def state_metrics(ref_dir, got_dir, meta):
    # KDA dumps include unused zero slots. Compare the full state, not the
    # mean of per-slot errors, and avoid sorting 24M values for percentiles.
    out, kv = {}, []
    for phase, rows in (("prefill", meta["prompt_tokens"]),
                        ("decode", meta["prompt_tokens"] + meta["decode_tokens"])):
        kda = f"kda_{phase}.bin"
        ref, got = (capture(d / kda, 1, meta["kda_state_bytes"] // 4).ravel()
                    for d in (ref_dir, got_dir))
        diff_sq = ref_sq = 0.0
        for start in range(0, ref.size, 1 << 20):
            block = slice(start, start + (1 << 20))
            x = ref[block].astype(np.float64)
            ref_sq += np.sum(x * x)
            diff_sq += np.sum((x - got[block]) ** 2)
        out[f"kda_{phase}_rel_l2"] = float(np.sqrt(diff_sq / ref_sq))
        for layer in MLA_LAYERS:
            for row in sorted({0, rows // 2, rows - 1}):
                name = f"kv_{phase}_l{layer}_r{row}.bin"
                kv.append(cp.metrics(*(capture(d / name, 1, meta["kv_row_bytes"] // 4)
                                       for d in (ref_dir, got_dir))))
    out.update(kv_files=len(kv), kv_rel_l2_mean=float(np.mean([v["rel_l2"] for v in kv])),
               kv_cosine_min=min(v["cosine"] for v in kv))
    return out


def int_arg(flags, flag):
    return int(flags[flags.index(flag) + 1]) if flag in flags else None


def check_trials(flags, meta, experts):
    # A positive WMMA counter alone only proves the balanced base ran.
    full, tail = divmod(meta["prompt_tokens"], meta.get("chunk_rows", DEFAULT_CHUNK))
    mla_chunks = full + (tail > 1)
    expected = {
        "trial_gate_up": ("_min_hot", (LAYERS - 2) * (full + (tail >= 8))),
        "trial_mla_prefill": ("", len(MLA_LAYERS) * mla_chunks),
        "trial_mla_expanded": ("", len(MLA_LAYERS) * mla_chunks),
        "trial_mla_decode": ("_splits", len(MLA_LAYERS) * meta["decode_tokens"]),
    }
    for key, (suffix, calls) in expected.items():
        flag = "--" + key.replace("_", "-")
        value = (int_arg(flags, flag) or 0) if suffix else flag in flags
        actual = meta["dispatch"].get(key + "_calls", 0)
        if (meta.get(key + suffix, 0) != value or actual != (calls if value else 0)
                or (value and not actual)):
            raise ValueError(f"{flag}: unexpected trial setting or dispatch count {actual}")
    threshold = int_arg(flags, "--trial-gate-up")
    if threshold is not None:
        counts = np.array([np.bincount(layer.ravel(), minlength=512) for layer in experts])
        if not (counts >= threshold).any():
            raise ValueError("no hot Gate/Up routes in first chunk; lower MIN_HOT")


def evaluate(command, case, flags, directory, prompt, decode):
    subprocess.run([*command, *flags, "--out", directory], check=True)
    meta = cp.load_meta(directory)
    for tag, tokens in (("prompt", prompt), ("decode", decode)):
        if (meta[tag + "_tokens"] != len(tokens) or
                (directory / f"{tag}_tokens.bin").read_bytes() != tokens.tobytes()):
            raise ValueError(f"{case}: mismatched {tag} history")
    vocab = meta["vocab_size"]
    rows = len(prompt) if "--all-prompt-logits" in command else 1
    prefill = capture(directory / "prompt_logits.f32", rows, vocab)
    logits = capture(directory / "decode_logits.f32", len(decode), vocab)
    capture(directory / "final_logits.f32", 1, vocab)  # no known next target
    capture(directory / "prompt_last_hidden.f32", 1, meta["hidden_size"])
    capture(directory / "decode_hidden.f32", len(decode), meta["hidden_size"])
    if meta["prompt_logits_rows"] != rows or not np.array_equal(prefill[-1], logits[0]):
        raise ValueError(f"{case}: invalid prefill frontier")
    dispatch = meta["dispatch"]
    if dispatch["wmma_int8"] or (dispatch["wmma_fp16"] > 0) != (flags[1] != "exact"):
        raise ValueError(f"{case}: unexpected dispatch; check layer/class and prompt length")
    if flags[1] == "exact" and meta.get("base_policy", meta["policy"]) != "dense=exact,expert_down=exact":
        raise ValueError("expected Exact reference")
    base = meta.get("base_policy", meta["policy"]).split(",")
    if flags[1] == "balanced-fp16" and not (
            meta["dense"] == meta["expert_down"] == "selective" and
            "dense_exact_classes=0x8" in base and "expert_down_selective_fp16=true" in base and
            dispatch["expert_routes"] > 0 and dispatch["fp16_cast_calls"] > 0):
        raise ValueError(f"{case}: missing balanced FP16 base")
    chunk = int_arg(command, "--chunk")
    if (("chunk_rows" in meta or chunk != DEFAULT_CHUNK)
            and meta.get("chunk_rows") != min(chunk, meta["max_context"])):
        raise ValueError(f"{case}: unexpected prefill chunk size")
    captured = routes(directory, min(len(prompt), chunk))
    check_trials(flags, meta, captured[0])
    return directory, meta, prefill, logits, captured


def compare(exact, candidate):
    got_dir, meta, got_prompt, got, got_routes = candidate
    ref_dir, ref_meta, ref_prompt, ref, ref_routes = exact
    for key in ("vocab_size", "hidden_size", "max_context", "kda_state_bytes", "kv_row_bytes"):
        if ref_meta[key] != meta[key]:
            raise ValueError(f"{key} mismatch")
    # cp.nll_ppl scores prompt[i+1] from all-position row i and decode[i]
    # from decode row i. Decode row 0 is the prefill frontier, not step 1.
    ppl = cp.nll_ppl(ref_dir, got_dir, meta)
    prompt_phase = "prompt" if len(ref_prompt) > 1 else "prompt_last"
    blocks = {prompt_phase: cp.logits_metrics(ref_prompt, got_prompt),
              "decode": cp.logits_metrics(ref, got)}
    diff = np.flatnonzero(ref.argmax(axis=1) != got.argmax(axis=1))
    failures = []
    for phase, block in blocks.items():
        del block["kl_per_row"]
        if block["kl_mean"] > GATES["kl_mean_max"]:
            failures.append(phase + ".kl_mean")
        if block["cosine"] < GATES["cosine_min"]:
            failures.append(phase + ".cosine")
        if block["top1_agreement"] < GATES["top1_agreement_min"]:
            failures.append(phase + ".top1_agreement")
        if phase != "prompt_last" and ppl[phase]["ppl_relative_delta"] > GATES["ppl_relative_delta_max"]:
            failures.append(phase + ".ppl_relative_delta")
    # Capture timings include instrumentation, not HTTP throughput. Preserve
    # them before removing each candidate's temporary tensor directory.
    timing = {k: meta[k] for k in ("pp_ms", "tg_ms", "pp_tps", "tg_tps") if k in meta}
    return dict(policy=meta["policy"], dispatch=meta["dispatch"], timing=timing, **blocks,
                nll_ppl=ppl["decode"], prompt_nll_ppl=ppl.get("prompt"),
                first_decode_top1=int(diff[0]) if diff.size else None,
                state=state_metrics(ref_dir, got_dir, meta),
                routing=routing(ref_routes, got_routes), failures=failures)


def source_id(path):
    # Detect a rebuild or GGUF replacement during the matrix without
    # re-reading the entire 72 GiB model for each process.
    stat = path.stat()
    return dict(path=str(path.resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                device=stat.st_dev, inode=stat.st_ino)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", type=Path, required=True, help="ling32_precision_eval binary")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokens-bin", type=Path, required=True, help="contiguous little-endian uint32 IDs")
    parser.add_argument("--depth", type=int, action="append", required=True, help="prompt length (repeatable)")
    parser.add_argument("--decode", type=int, default=256, help="force this many subsequent tokens")
    parser.add_argument("--chunk", type=int, default=DEFAULT_CHUNK, metavar="N",
                        help="prefill rows per chunk for all cases and Exact (1–4096, default %(default)s)")
    parser.add_argument("--case", action="append", required=True, help=(
        "repeatable: " + ", ".join(PRESETS) + ", balanced-with-kda-output, balanced-first-N, "
        "balanced-layer-N, trial-gate-up-MIN_HOT, trial-mla-prefill, trial-mla-expanded, "
        "trial-mla-decode-SPLITS (use trial-exact- instead of trial- for an Exact base), "
        "trial (balanced-fp16 plus explicit --trial-* flags) "
        "or only-CLASS[@LAYER]; classes: "
        + ", ".join(CLASSES)))
    parser.add_argument("--trial-gate-up", type=int, metavar="MIN_HOT",
                        help="grouped FP16 expert Gate/Up (1–9 routes per expert)")
    mla = parser.add_mutually_exclusive_group()
    mla.add_argument("--trial-mla-prefill", action="store_true", help="absorbed WMMA prefill")
    mla.add_argument("--trial-mla-expanded", action="store_true", help="non-absorbed MLA prefill")
    parser.add_argument("--trial-mla-decode", type=int, metavar="SPLITS",
                        help="fused split-KV decode (1–1024 splits)")
    parser.add_argument("--json", type=Path, required=True, help="new summary file")
    args = parser.parse_args()
    if not 1 <= args.chunk <= 4096:
        parser.error("--chunk must be in [1,4096]")
    trial = []
    if args.trial_gate_up is not None:
        trial.extend(["--trial-gate-up", str(args.trial_gate_up)])
    if args.trial_mla_prefill:
        trial.append("--trial-mla-prefill")
    if args.trial_mla_expanded:
        trial.append("--trial-mla-expanded")
    if args.trial_mla_decode is not None:
        trial.extend(["--trial-mla-decode", str(args.trial_mla_decode)])
    if bool(trial) != ("trial" in args.case):
        parser.error("choose --case trial together with at least one --trial-* flag")
    try:
        cases = {name: policy(name, trial) for name in args.case}
    except ValueError as exc:
        parser.error(str(exc))
    if "exact" in cases:
        parser.error("Exact is already run once per depth")
    for flags in cases.values():
        hot = int_arg(flags, "--trial-gate-up")
        splits = int_arg(flags, "--trial-mla-decode")
        if hot is not None and not 1 <= hot <= 9:
            parser.error("Gate/Up requires MIN_HOT in [1,9]")
        if splits is not None and (not 1 <= splits <= 1024 or args.decode < 2):
            parser.error("MLA decode requires SPLITS in [1,1024] and --decode >= 2")
        if flags[1].startswith(("balanced", "selective")) and min(args.chunk, *args.depth) < 64:
            parser.error("balanced and selective policies require --depth and --chunk >= 64 to dispatch FP16")
    end = max(args.depth) + args.decode
    token_bytes = args.tokens_bin.stat().st_size
    if min(args.depth) < 2 or args.decode <= 0 or token_bytes % 4 or end * 4 > token_bytes:
        parser.error("need depth >= 2, decode > 0 and depth + decode contiguous IDs")
    if args.json.exists():
        parser.error("choose a new summary file")
    tokens = np.fromfile(args.tokens_bin, dtype="<u4", count=end)
    sources = [source_id(args.eval), source_id(args.model)]
    with args.eval.open("rb") as binary:
        eval_sha256 = hashlib.file_digest(binary, "sha256").hexdigest()
    command = [str(args.eval.resolve()), "--model", str(args.model.resolve()),
               "--chunk", str(args.chunk), "--dump-routes", "--no-router-logits",
               "--dump-state", "--kv-mode", "edges"]
    results, references = [], []
    for depth in dict.fromkeys(args.depth):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            prompt, decode = tokens[:depth], tokens[depth:depth + args.decode]
            prompt.tofile(work / "prompt.bin")
            decode.tofile(work / "decode.bin")
            cmd = [*command, "--tokens-bin", work / "prompt.bin", "--decode-bin", work / "decode.bin"]
            if depth <= FULL_PROMPT_LIMIT:
                cmd.append("--all-prompt-logits")
            exact = evaluate(cmd, "exact", policy("exact"), work, prompt, decode)
            references.append(exact[1])
            for name, flags in cases.items():
                with TemporaryDirectory(dir=work) as scratch:
                    candidate = evaluate(cmd, name, flags, Path(scratch), prompt, decode)
                    if [source_id(args.eval), source_id(args.model)] != sources:
                        raise ValueError("eval binary or model changed during evaluation")
                    result = compare(exact, candidate)
                    del candidate  # release file mappings before removing this dump
                    results.append(dict(depth=depth, case=name, **result))
                    status = "FAIL " + ",".join(result["failures"]) if result["failures"] else "PASS"
                    first = result["routing"]["first_set"]
                    location = f'L{first["layer"]}:R{first["row"]}' if first else "none"
                    ppl = result["nll_ppl"]
                    print(depth, name, status, "first_set", location,
                          "first_decode_top1", result["first_decode_top1"],
                          f'PPL {ppl["ppl_exact"]:.5g} -> {ppl["ppl_candidate"]:.5g}',
                          f'({ppl["ppl_relative_delta"]:+.3%})', flush=True)
            del exact
    report = dict(command=command, cases=cases, gates=GATES, decode=args.decode,
                  sources=sources, eval_sha256=eval_sha256, exact=references,
                  all_prompt_logits_max_depth=FULL_PROMPT_LIMIT,
                  tokens_bin=str(args.tokens_bin.resolve()),
                  token_prefix_sha256=hashlib.sha256(tokens).hexdigest(), results=results)
    with args.json.open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return int(any(row["failures"] for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
