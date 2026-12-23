# Ling-3.2-air experiments

The default policy is Exact. Keep approximate prefill, alternative MLA
reductions and draft experiments separate from the baseline.

| Question | Historical observation on gfx1151, December 2026 | Decision |
| --- | --- | --- |
| Can FP16 prefill replace Exact? | Some code prompts failed cosine and perplexity checks. | Keep Exact as the control. |
| Should split-KV switch from 32 to 40 splits at 16K? | Reverse-order HTTP runs disagreed at 16K; longer histories benefited more consistently. | Switch only at position 32,768 in the adaptive experiment. |
| Should the expert tile threshold fall from eight to four rows? | Seven-row verification improved in isolation, but none of four HTTP workloads showed a wall-time gain. | Retain eight. |
| Does prompt lookup speed up every request? | Repeated content benefited; new code could be slower even when every proposed token was accepted. | Report committed output tokens and wall time. |

The standalone sampled Lookup backend is a test fixture. The direct target
sampling experiment used a separate verifier build. Neither result describes
the normal `--speculative mtp` serving path. See [quality limits](QUALITY.md).
