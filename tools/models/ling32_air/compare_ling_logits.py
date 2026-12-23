#!/usr/bin/env python3
"""Compare Ling-3.2-air logits dumps (Gufo CPU reference vs llama.cpp oracle).

    compare_ling_logits.py REF_DIR RUN_DIR [RUN_DIR ...]

Each directory holds `logits.f32`, one float32 vocabulary row per prompt
position. Prints argmax agreement, mean/max absolute difference, KL from REF
and NLL over the teacher-forced next tokens (`tokens.txt`).
"""
import sys

import numpy as np

VOCAB = 157184


def load(directory):
    raw = np.memmap(f"{directory}/logits.f32", np.float32, "r")
    if raw.size % VOCAB != 0:
        raise SystemExit(f"{directory}: size {raw.size} is not a multiple of {VOCAB}")
    return raw.reshape(-1, VOCAB)


def tokens(directory, rows):
    path = f"{directory}/tokens.txt"
    try:
        ids = [int(x) for x in open(path).read().strip().split(",")]
    except OSError:
        return None
    return ids


def log_softmax(x):
    x = x.astype(np.float64)
    top = x.max(1, keepdims=True)
    return x - (top + np.log(np.exp(x - top).sum(1, keepdims=True)))


def main():
    ref_dir = sys.argv[1]
    runs = sys.argv[2:]
    ref = load(ref_dir)
    n = ref.shape[0]
    ids = tokens(ref_dir, n)
    ref_lsm = log_softmax(ref[:n])
    ref_argmax = ref_lsm.argmax(1)
    print(f"ref: {ref_dir} ({n} rows)")
    if ids is not None and len(ids) >= n + 1:
        ref_nll = -ref_lsm[np.arange(n), np.array(ids[1:n + 1])]
        print(f"  ref NLL mean {ref_nll.mean():.4f} ppl {np.exp(ref_nll.mean()):.3f}")
    for directory in runs:
        run = load(directory)
        m = min(n, run.shape[0])
        a = ref_lsm[:m]
        b = log_softmax(run[:m])
        argmax_agree = (a.argmax(1) == b.argmax(1)).mean()
        diff = np.abs(ref[:m] - run[:m])
        kl = (np.exp(a) * (a - b)).sum(1)
        line = (
            f"{directory}: rows {run.shape[0]}, argmax agree {argmax_agree:.4f}, "
            f"max|d| {diff.max():.4e}, mean|d| {diff.mean():.4e}, "
            f"KL mean {kl.mean():.3e} p99 {np.percentile(kl, 99):.3e} "
            f"max {kl.max():.3e}"
        )
        if ids is not None and len(ids) >= m + 1:
            target = np.array(ids[1:m + 1])
            ref_nll = -a[np.arange(m), target]
            run_nll = -b[np.arange(m), target]
            line += (
                f", NLL run {run_nll.mean():.4f} "
                f"(ref {ref_nll.mean():.4f}, d {run_nll.mean() - ref_nll.mean():+.4f})"
            )
        print(line)


if __name__ == "__main__":
    main()
