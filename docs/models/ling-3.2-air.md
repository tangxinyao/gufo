# Ling-3.2-air

Run inclusionAI's Ling-3.2-air locally for text and image input. This experimental extension builds from source on this branch; it's not in Gufo's release lock or the community registry.

## What you need

The tested Linux host has a Radeon 8060S (`gfx1151`) and 128 GB of shared
memory. The text weights alone take 71.72 GiB. Leave room for the runtime,
context, snapshots and any vision weights. Other GPUs and Windows aren't
qualified here.

| File | Purpose |
| --- | --- |
| `Ling-3.2-air-Q4_K_M.gguf` | Single-file `bailingmoe3` text weights, including the draft layer |
| `tokenizer.json` | Tokenizer from the matching Ling checkpoint |
| `mmproj-Ling-3.2-air-BF16.gguf` | Optional vision encoder and projector |

Use local files. Set `GUFO_LING32_TOKENIZER` if the tokenizer isn't next to
the GGUF. The provider ID is `ling32-air-q4`; the example below gives the
HTTP service a separate name.

## Build and serve

Install the [source build prerequisites](../install/source.md), then run
these commands from the checkout. Replace the example file paths first.

```sh
cmake --preset release -DGUFO_EXTENSIONS=ling32_air -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build --preset release --parallel 4 --target gufo
export MODEL=/path/to/Ling-3.2-air-Q4_K_M.gguf
export GUFO_LING32_TOKENIZER=/path/to/tokenizer.json
build/release/gufo serve llm --host 127.0.0.1 --port 18080 \
  --model "$MODEL" --served-model-name ling-3.2-air \
  --context 16384 --sessions 1 --think off --speculative off
```

From another terminal:

```sh
curl -fsS http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ling-3.2-air","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":32}'
```

- To serve images, add `--mmproj /path/to/mmproj-Ling-3.2-air-BF16.gguf`.
- To try **multi-token prediction (MTP)**, replace `--speculative off` with
  `--speculative mtp`. The target model verifies proposed tokens. Copying
  repeated text can benefit; unrelated new text may take longer.
- To test longer histories, increase `--context` and leave space for the
  response. A larger context limit doesn't guarantee better recall.

Use the default Exact policy for comparisons. Experimental prefill policies
change arithmetic and can change the answer. See [quality limits](../internal/models/ling-3.2-air/QUALITY.md)
and [measurements](../internal/models/ling-3.2-air/BENCHMARKS.md).
