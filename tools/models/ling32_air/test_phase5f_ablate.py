"""CPU-only eval fixture; run directly with Python and NumPy."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import phase5f_ablate as ablate


def fake_eval(cmd, *, check):
    def arg(flag):
        return cmd[cmd.index(flag) + 1]

    directory = arg("--out")
    policy = arg("--precision")
    prompt = np.fromfile(arg("--tokens-bin"), "<u4")
    decode = np.fromfile(arg("--decode-bin"), "<u4")
    prompt.tofile(directory / "prompt_tokens.bin")
    decode.tofile(directory / "decode_tokens.bin")
    full = "--all-prompt-logits" in cmd
    dispatch = dict(wmma_fp16=int(policy != "exact"), wmma_int8=0,
                    expert_routes=42 if policy == "balanced-fp16" else 0,
                    fp16_cast_calls=int(policy not in ("exact", "expert-down-fp16")))
    chunk = int(arg("--chunk"))
    chunks = [len(prompt[i:i + chunk]) for i in range(0, len(prompt), chunk)]
    hot = int(arg("--trial-gate-up")) if "--trial-gate-up" in cmd else 0
    pre = "--trial-mla-prefill" in cmd
    expanded = "--trial-mla-expanded" in cmd
    splits = int(arg("--trial-mla-decode")) if "--trial-mla-decode" in cmd else 0
    dispatch.update(trial_gate_up_calls=40 * sum(r >= 8 for r in chunks) if hot else 0,
                    trial_mla_prefill_calls=7 * sum(r >= 2 for r in chunks) if pre else 0,
                    trial_mla_expanded_calls=7 * sum(r >= 2 for r in chunks) if expanded else 0,
                    trial_mla_decode_calls=7 * len(decode) if splits else 0)
    canonical = {"exact": "dense=exact,expert_down=exact",
                 "balanced-fp16": ("dense=selective,expert_down=selective,dense_exact_classes=0x8,"
                                   "expert_down_selective_fp16=true")}
    base = canonical.get(policy, policy)
    label = base + (f",trial_gate_up={hot}" if hot else "")
    if pre:
        label += ",trial_mla_prefill=absorbed-wmma"
    if expanded:
        label += ",trial_mla_expanded=expanded-wmma"
    meta = dict(policy=label + (f",trial_mla_decode={splits}" if splits else ""), base_policy=base,
                chunk_rows=min(chunk, len(prompt) + len(decode) + 8),
                trial_gate_up_min_hot=hot, trial_mla_prefill=pre, trial_mla_expanded=expanded,
                trial_mla_decode_splits=splits,
                prompt_tokens=len(prompt), decode_tokens=len(decode),
                vocab_size=12, hidden_size=2, max_context=len(prompt) + len(decode) + 8,
                prompt_logits_rows=len(prompt) if full else 1, dispatch=dispatch,
                dense="selective", expert_down="selective", kda_state_bytes=8, kv_row_bytes=8)
    (directory / "meta.json").write_text(json.dumps(meta))
    logits = np.eye(12, dtype="<f4")[decode] * 5
    prefill = np.eye(12, dtype="<f4")[prompt[1:]] * 3
    routes = np.indices((40, chunks[0], 8)).reshape(3, -1).T
    routes[:, 0] += 2
    routes = np.column_stack((routes, routes[:, 2], np.ones(len(routes), int)))
    if policy == "dense-wmma-fp16":
        logits[1, 11] = 10
        routes[:2, 3] = [1, 0]  # order only
        routes[8, 3] = 9        # first set difference
    if policy == "expert-down-fp16":
        prefill[:4, 11] = 10
    np.savetxt(directory / "routes.tsv", routes, fmt="%d", delimiter="\t")
    np.vstack([prefill if full else prefill[:0], logits[0]]).tofile(directory / "prompt_logits.f32")
    logits.tofile(directory / "decode_logits.f32")
    np.arange(12, dtype="<f4").tofile(directory / "final_logits.f32")
    np.ones(2, dtype="<f4").tofile(directory / "prompt_last_hidden.f32")
    np.ones((len(decode), 2), dtype="<f4").tofile(directory / "decode_hidden.f32")
    for phase, n in (("prefill", len(prompt)), ("decode", len(prompt) + len(decode))):
        state = np.array([1, int(policy != "exact")], dtype="<f4")
        state.tofile(directory / f"kda_{phase}.bin")
        for layer in range(5, 42, 6):
            for row in {0, n // 2, n - 1}:
                state.tofile(directory / f"kv_{phase}_l{layer}_r{row}.bin")


class AblationTest(unittest.TestCase):
    def matrix(self, *flags, depth=64, decode=3, evaluate=fake_eval):
        with TemporaryDirectory() as tmp:
            tokens, report = Path(tmp) / "tokens", Path(tmp) / "results"
            (np.arange(depth + decode, dtype="<u4") % 10).tofile(tokens)
            binary, model = Path(tmp) / "eval", Path(tmp) / "model"
            binary.write_bytes(b"test eval")
            model.write_bytes(b"test model")
            argv = ["ablate", "--eval", str(binary), "--model", str(model), "--tokens-bin", str(tokens),
                    "--depth", str(depth), "--decode", str(decode), "--json", str(report), *flags]
            with (patch("sys.argv", argv), patch("builtins.print"), patch("sys.stderr"),
                  patch("subprocess.run", side_effect=evaluate) as run):
                rc = ablate.main()
            commands = [call.args[0] for call in run.call_args_list]
            for cmd in commands:
                self.assertFalse(cmd[cmd.index("--out") + 1].exists())
            return rc, json.loads(report.read_text()), commands

    def test_isolated_layer(self):
        flags = ablate.policy("only-kda-output@0")
        self.assertEqual(set(flags[3].split(",")), set(ablate.CLASSES) - {"kda-output"})
        self.assertEqual(list(map(int, flags[5].split(","))), list(range(1, 42)))
        with self.assertRaises(ValueError):
            ablate.policy("only-kda-output@42")

    def test_matrix(self):
        rc, report, cmds = self.matrix("--case", "balanced-first-2", "--case", "only-kda-output@0",
                                       "--case", "expert-down-fp16")
        self.assertEqual(rc, 1)
        self.assertEqual(len(cmds), 4)
        good, bad, prompt_bad = report["results"]
        self.assertEqual(good["failures"], [])
        self.assertEqual(good["prompt_nll_ppl"]["target_tokens"], 63)
        self.assertAlmostEqual(good["prompt_nll_ppl"]["ppl_exact"], 1 + 11 * np.exp(-3))
        self.assertEqual(good["nll_ppl"]["target_tokens"], 3)
        self.assertAlmostEqual(good["nll_ppl"]["ppl_exact"], 1 + 11 * np.exp(-5))
        self.assertEqual(bad["first_decode_top1"], 1)
        self.assertEqual(bad["routing"]["first_order"]["row"], 0)
        self.assertEqual(bad["routing"]["first_set"]["row"], 1)
        self.assertEqual(bad["routing"]["first_set"]["layer"], 2)
        self.assertEqual(bad["failures"], ["decode.kl_mean", "decode.cosine",
                                           "decode.top1_agreement", "decode.ppl_relative_delta"])
        self.assertEqual(prompt_bad["failures"], ["prompt.kl_mean", "prompt.cosine",
                                                  "prompt.top1_agreement", "prompt.ppl_relative_delta"])
        self.assertEqual(good["state"]["kda_prefill_rel_l2"], 1)
        self.assertEqual(good["state"]["kv_files"], 42)
        self.assertAlmostEqual(good["state"]["kv_cosine_min"], 1 / np.sqrt(2))

    def test_long_trial(self):
        flags = ["--trial-gate-up", "8", "--trial-mla-prefill", "--trial-mla-decode", "128"]
        rc, report, cmds = self.matrix("--case", "trial", "--case", "balanced-fp16", *flags, depth=8195)
        self.assertEqual(rc, 0)
        self.assertEqual(report["cases"]["trial"], ["--precision", "balanced-fp16", *flags])
        for i, cmd in enumerate(cmds):
            self.assertNotIn("--all-prompt-logits", cmd)
            self.assertEqual(cmd[cmd.index("--kv-mode") + 1], "edges")
            for flag in flags:
                self.assertEqual(flag in cmd, i == 1)
        result = report["results"][0]
        self.assertEqual(result["dispatch"]["trial_mla_prefill_calls"], 17 * 7)
        self.assertEqual(result["dispatch"]["trial_gate_up_calls"], 16 * 40)
        self.assertEqual(result["dispatch"]["trial_mla_decode_calls"], 3 * 7)
        self.assertIsNone(result["prompt_nll_ppl"])
        self.assertEqual(result["prompt_last"]["rows"], 1)
        self.assertEqual(result["routing"]["prefill_rows_per_layer"], 512)
        self.assertAlmostEqual(result["nll_ppl"]["ppl_candidate"], 1 + 11 * np.exp(-5))

    def test_exact_prefill_trials(self):
        for name in ("mla-expanded", "mla-prefill", "gate-up-1"):
            flags = ablate.policy("trial-" + name)
            flags[1] = "exact"
            self.assertEqual(ablate.policy("trial-exact-" + name), flags)

    def test_exact_decode_trial(self):
        rc, report, cmds = self.matrix("--case", "trial-exact-mla-decode-64")
        self.assertEqual(rc, 0)
        self.assertEqual(len(cmds), 2)
        self.assertEqual(report["cases"]["trial-exact-mla-decode-64"],
                         ["--precision", "exact", "--trial-mla-decode", "64"])
        dispatch = report["results"][0]["dispatch"]
        self.assertEqual(dispatch["wmma_fp16"], 0)
        self.assertEqual(dispatch["trial_mla_decode_calls"], 21)

    def test_shared_trial_reference(self):
        cases = {"balanced-fp16": [],
                 "trial-gate-up-8": ["--trial-gate-up", "8"],
                 "trial-mla-prefill": ["--trial-mla-prefill"],
                 "trial-mla-expanded": ["--trial-mla-expanded"],
                 "trial-mla-decode-128": ["--trial-mla-decode", "128"],
                 "trial": ["--trial-gate-up", "8", "--trial-mla-expanded", "--trial-mla-decode", "128"]}
        flags = [arg for name in cases for arg in ("--case", name)]
        rc, report, cmds = self.matrix(*flags, *cases["trial"], "--chunk", "64", depth=129)
        self.assertEqual(rc, 0)
        self.assertEqual(len(report["exact"]), 1)
        self.assertEqual(len(cmds), 1 + len(cases))
        self.assertEqual(cmds[0][cmds[0].index("--precision"):-2], ["--precision", "exact"])
        for cmd in cmds:
            self.assertEqual(cmd[cmd.index("--chunk") + 1], "64")
        for (name, opts), cmd in zip(cases.items(), cmds[1:]):
            expected = ["--precision", "balanced-fp16", *opts]
            self.assertEqual(report["cases"][name], expected)
            self.assertEqual(cmd[cmd.index("--precision"):-2], expected)
        combined = report["results"][-1]
        self.assertEqual(combined["routing"]["prefill_rows_per_layer"], 64)
        self.assertEqual(combined["dispatch"]["trial_mla_expanded_calls"], 2 * 7)
        self.assertEqual(combined["dispatch"]["trial_gate_up_calls"], 2 * 40)

    def test_large_chunk(self):
        rc, report, cmds = self.matrix("--case", "trial-mla-expanded", "--chunk", "4096", depth=515)
        self.assertEqual(rc, 0)
        self.assertEqual(report["exact"][0]["chunk_rows"], 515 + 3 + 8)
        self.assertEqual(report["results"][0]["routing"]["prefill_rows_per_layer"], 515)
        self.assertEqual(report["results"][0]["dispatch"]["trial_mla_expanded_calls"], 7)
        for cmd in cmds:
            self.assertEqual(cmd[cmd.index("--chunk") + 1], "4096")

    def test_trial_usage(self):
        for flags in (("--case", "trial"), ("--case", "balanced-fp16", "--trial-mla-prefill"),
                      ("--case", "trial", "--trial-gate-up", "0"),
                      ("--case", "trial", "--trial-mla-decode", "1025"),
                      ("--case", "trial", "--trial-mla-expanded", "--trial-mla-prefill"),
                      ("--case", "trial-mla-expanded", "--trial-mla-expanded"),
                      ("--case", "trial-gate-up-10"), ("--case", "trial-mla-decode-0"),
                      ("--case", "balanced-fp16", "--chunk", "4097"),
                      ("--case", "balanced-fp16", "--chunk", "63"),
                      ("--case", "dense-wmma-fp16", "--chunk", "0")):
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                self.matrix(*flags)
        with self.assertRaises(SystemExit):
            self.matrix("--case", "trial", "--trial-mla-decode", "1", decode=1)

    def test_invalid_expanded_trial(self):
        for field in ("trial_mla_expanded", "trial_mla_expanded_calls", "chunk_rows"):
            def corrupt(cmd, *, check):
                fake_eval(cmd, check=check)
                if "--trial-mla-expanded" not in cmd:
                    return
                path = cmd[cmd.index("--out") + 1] / "meta.json"
                meta = json.loads(path.read_text())
                if field == "trial_mla_expanded_calls":
                    meta["dispatch"][field] += 1
                else:
                    del meta[field]
                path.write_text(json.dumps(meta))

            with self.subTest(field=field), self.assertRaises(ValueError):
                self.matrix("--case", "trial", "--trial-mla-expanded", "--chunk", "64", evaluate=corrupt)

    def test_changed_source(self):
        def replace_model(cmd, *, check):
            fake_eval(cmd, check=check)
            Path(cmd[cmd.index("--model") + 1]).write_bytes(b"replacement")

        with self.assertRaisesRegex(ValueError, "model changed"):
            self.matrix("--case", "balanced-fp16", evaluate=replace_model)

    def test_invalid_captures(self):
        for name in ("decode_tokens.bin", "routes.tsv", "kda_decode.bin", "kv_prefill_l41_r63.bin",
                     "final_logits.f32", "prompt_logits.f32", "decode_hidden.f32", "meta.json"):
            def corrupt(cmd, *, check):
                fake_eval(cmd, check=check)
                if "--trial-mla-prefill" not in cmd:
                    return
                path = cmd[cmd.index("--out") + 1] / name
                if name == "meta.json":
                    meta = json.loads(path.read_text())
                    meta["dispatch"]["trial_mla_prefill_calls"] = 0
                    path.write_text(json.dumps(meta))
                elif name == "routes.tsv":
                    path.write_text(path.read_text().split("\n", 1)[1])
                else:
                    with path.open("r+b") as f:
                        f.write(np.float32(np.nan).tobytes())

            with self.subTest(name=name), self.assertRaises(ValueError):
                self.matrix("--case", "trial", "--trial-mla-prefill", evaluate=corrupt)


if __name__ == "__main__":
    unittest.main()
