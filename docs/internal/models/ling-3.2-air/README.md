# Ling-3.2-air developer guide

Start with the [local server example](../../../models/ling-3.2-air.md).
This is a source-tree prototype, not a standalone extension package. The
model isn't in `extensions.lock`. No model files are bundled.

## Where to review

Paths below are relative to [the model directory](../../../../src/models/ling32_air/).

| Concern | Implementation | First check |
| --- | --- | --- |
| GGUF acceptance and tensor layout | `ling_probe.cpp`, `ling_config.cpp`, `ling_weights.cpp` | `ling32_probe_test`, `ling32_weights_test` |
| Tokenization, chat and image positions | `ling_tokenizer.cpp`, `ling_chat.cpp`, `ling_vision_prompt.cpp` | `ling32_text_test`, `ling32_vision_test` |
| CPU reference and GPU forward pass | `ling_cpu.cpp`, `ling_gpu.cpp`, `kernels/` | `ling32_kernel_test` and independent logits |
| Draft verification and rollback | `ling_mtp_backend.cpp`, `ling_spec_verifier.cpp` | `ling32_spec_verify`, `ling32_lookup_test` |
| Continuations and serving | `ling_continuation_adapter.cpp`, `ling_runner.cpp` | `ling32_phase_test`, then HTTP replay |

See the [forward equations](FORWARD.md), [quality checks](QUALITY.md),
[benchmark scope](BENCHMARKS.md) and [experiments](EXPERIMENTS.md).

## Focused checks

Set `MODEL` and `GUFO_LING32_TOKENIZER` as in the server example. From the
repository root, build the model with tests enabled:

```sh
cmake --preset gpu-test -DGUFO_EXTENSIONS=ling32_air -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build --preset gpu-test --parallel 4 --target gufo ling32_probe_test \
  ling32_text_test ling32_vision_test ling32_weights_test ling32_lookup_test \
  ling32_kernel_test ling32_spec_verify ling32_phase_test ling32_vision_hip_test
export GUFO_LING32_GGUF="$MODEL"
export GUFO_LING32_MMPROJ=/path/to/mmproj-Ling-3.2-air-BF16.gguf
export B=build/gpu-test/extensions/build/ling32_air/build
build/gpu-test/gufo diagnose --section extensions
"$B/ling32_weights_test" "$MODEL"
ctest --test-dir build/gpu-test -L ling32-air -L cpu --output-on-failure
```

The CPU label describes execution. The lookup policy test links the HIP
backend, so this example uses a HIP build. On a free GPU with enough memory,
run `ctest --test-dir build/gpu-test -L ling32-air -L hip -j 1 --output-on-failure`.
Check the skipped list: external tests need the GGUF or the projector, and
the text test needs the tokenizer to exercise its token goldens.

For HTTP checks install the [functional test dependencies](../../../../tests/functional/README.md)
and use a fresh output directory per mode. This records candidate results;
it doesn't compare performance against an upstream baseline.

```sh
OUT=$(mktemp -d)
for mode in off mtp; do
  python3 tests/functional/run.py --output "$OUT/$mode" \
    --sampling-preset provider --record-baseline --request-timeout 600 \
    --suite ling32-air --suite long-context --suite cache -- \
    build/gpu-test/gufo serve llm --model "$MODEL" --mmproj "$GUFO_LING32_MMPROJ" \
    --speculative "$mode" --context 16384 --sessions 1 --cache-ram-bytes 4294967296
done
```

The [validation tools](../../../../tools/models/ling32_air/README.md) compare
forced logits, profile stages and isolate attention experiments.

## Packaging boundary

The extension uses Gufo's registry and text runner, but its build also
links the in-tree Qwen libraries and includes shared HIP headers. A passing
in-tree build does not establish that an installed SDK is sufficient. Check
those dependencies, checkpoint distribution rights and a pinned model
manifest before proposing a standalone community release.
