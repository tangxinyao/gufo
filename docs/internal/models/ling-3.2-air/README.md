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

## Packaging boundary

The extension uses Gufo's registry and text runner, but its build also
links the in-tree Qwen libraries and includes shared HIP headers. A passing
in-tree build does not establish that an installed SDK is sufficient. Check
those dependencies, checkpoint distribution rights and a pinned model
manifest before proposing a standalone community release.
