# Ling-3.2-air benchmarks

The [structured results](benchmarks.json) are historical measurements on
AMD Strix Halo (`gfx1151`, 128 GB unified memory). They are not a fresh run
of this integration branch. Unmeasured cells are not passes.

## Exact HTTP reference

December 22, 2026. One session, 40,960-token context, greedy decoding,
seed 1, thinking and speculation off. One warmup and five repetitions per
depth using the same Q4_K_M file. The request adds approximately 2,048
prompt tokens and generates 128 tokens after building the history. Rates
are medians. History construction is not timed as part of the request.

| History (tokens) | Prefill (tokens/s) | Decode (tokens/s) |
| ---: | ---: | ---: |
| 0 | 234.55 | 38.64 |
| 4,096 | 207.58 | 35.69 |
| 8,192 | 183.69 | 32.83 |
| 16,384 | 151.10 | 28.49 |
| 32,768 | 109.09 | 22.39 |

Do not combine these rows with mixed-precision or speculative runs.
See [experiments](EXPERIMENTS.md) and [quality limits](QUALITY.md).
