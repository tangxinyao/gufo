# Ling-3.2-air validation tools

Run from the repository root after the [test build](../../../docs/internal/models/ling-3.2-air/README.md#focused-checks).
Use a free GPU for model runs. Keep outputs outside the source tree. The Python
comparators require NumPy. Set `MODEL`, `GUFO_LING32_TOKENIZER` and, for images,
`GUFO_LING32_MMPROJ` to local files.

```sh
T=tools/models/ling32_air
B=build/gpu-test/extensions/build/ling32_air/build
OUT=$(mktemp -d)
cmake --build --preset gpu-test --parallel 4 --target ling32_gpu_logits \
  ling32_cpu_logits ling32_mtp_logits ling32_precision_eval ling32_mla_bench \
  ling32_quant_bench ling32_spec_verify
python3 "$T/test_phase5f_ablate.py"
```

## Independent reference

Set `LLAMA_CPP_ROOT` to a llama.cpp checkout built with shared `llama`,
`ggml` and `mtmd` libraries. The commands below assume a Linux CPU build
in `build/bin`. The reference clients compile against llama.cpp revision
`d01252fb5e5a67f1536cf58ee79f45c1c01a7a66`; these clients aren't part of Gufo.

```sh
L=$LLAMA_CPP_ROOT
LIB=$L/build/bin
for name in llama_oracle llama_mtp_oracle ling_vision_oracle; do
  c++ -std=c++20 -O2 -I"$L/include" -I"$L/ggml/include" -I"$L/tools/mtmd" \
    "$T/$name.cpp" -L"$LIB" -Wl,-rpath,"$LIB" -lllama -lggml -lmtmd -o "$OUT/$name"
done
IDS=678,7706,300,11406,341
"$OUT/llama_oracle" --model "$MODEL" --tokens "$IDS" --out "$OUT/ref" --ctx 32
"$B/ling32_gpu_logits" --model "$MODEL" --tokens "$IDS" --out "$OUT/gpu"
python3 "$T/compare_ling_logits.py" "$OUT/ref" "$OUT/gpu"
```

Compare the draft layer separately. Both clients use the same target hidden
states; the draft client shifts them by one token. For image tests, set
`IMAGE` to the same PPM file for both encoders.

```sh
"$OUT/llama_mtp_oracle" --model "$MODEL" --tokens "$IDS" --out "$OUT/ref-mtp"
"$B/ling32_mtp_logits" --model "$MODEL" --tokens "$IDS" \
  --hidden "$OUT/ref-mtp/target_hidden.f32" --out "$OUT/gpu-mtp"
python3 "$T/compare_ling_logits.py" "$OUT/ref-mtp" "$OUT/gpu-mtp"
"$OUT/ling_vision_oracle" --model "$MODEL" --mmproj "$GUFO_LING32_MMPROJ" \
  --image "$IMAGE" --out "$OUT/vision"
GUFO_LING32_MMPROJ_IMAGE="$IMAGE" GUFO_LING32_MMPROJ_REF="$OUT/vision" \
  "$B/ling32_vision_hip_test"
```

## Verification cost and adaptive attention probes

Use real token IDs: contiguous little-endian unsigned 32-bit integers without
a header. For the crossover test, set `HISTORY` to a file with exactly 32,764
IDs. Run verification with `32`, `40` and `adaptive` and check the printed
split counts. The adaptive test must exercise both sides of position 32,768.
It compares batch execution and rollback with scalar AR using the same policy.
It doesn't compare the policy to an independent reference.

```sh
for splits in 32 40 adaptive; do
  "$B/ling32_spec_verify" --model "$MODEL" --bench-rows --split-kv "$splits" \
    --tokens-bin "$HISTORY" --max-context 131072
done
"$B/ling32_quant_bench" "$MODEL" --router-bench
"$B/ling32_mla_bench" --contexts 64,257 --rows 1,2,7,8,64 \
  --variants 0 --split-kv 1,32,40 --verify --reps 1
```

Use the same input for a short teacher-forced comparison. The harness captures
Exact once per depth and exits nonzero if a candidate misses the numerical
limits. `trial-exact-` isolates a change on Exact; `trial-` uses the balanced
base. Do not enable a mixed expert threshold for shared cached generation:
later rows can change the precision used for earlier rows.

```sh
python3 "$T/phase5f_ablate.py" --eval "$B/ling32_precision_eval" --model "$MODEL" \
  --tokens-bin "$HISTORY" --depth 512 --decode 64 --chunk 512 \
  --case trial-exact-mla-decode-32 --json "$OUT/ablation.json"
```

## HTTP and profiling

On an isolated server with a fresh RAM cache, one session and at least 16,384
context tokens, set `URL` to the server origin without `/v1`. W5 checks branch
reuse after an 8K prefix. The cache script changes cache history; restart the
server between independent controls.

```sh
python3 "$T/phase5b_agent_bench.py" --url "$URL" --model ling-3.2-air \
  --scenarios w5 --w5-depth 8192 --check-w5 --out "$OUT/w5.json"
python3 "$T/phase5b_cache_check.py" --url "$URL" --model ling-3.2-air --out "$OUT/cache.json"
```

Use `tools/prof/prof.py show DB --stages ling` for attribution. Measure HTTP
latency without a profiler and include actual committed output tokens, input
and cache counts, requested mode, draft counts and request wall time.
