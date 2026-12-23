# Ling-3.2-air quality checks

Use Exact as the local control. Agreement between two Gufo execution paths
tests consistency, not agreement with an independent model implementation.

## What to check

1. Verify the `bailingmoe3` architecture and all 938 tensors of the tested
   single-file Q4_K_M checkpoint. Reject incompatible shapes or storage types.
2. Compare token IDs and prompt bytes with the upstream tokenizer and chat
   template. Cover thinking, tools, multiple turns and image placeholders.
3. Compare teacher-forced logits with llama.cpp on the same GGUF and token
   IDs. Record prompt length, chunk size, sampling settings and model hashes.
   For image inputs compare the projected embeddings with `mtmd` separately.
4. Compare greedy MTP with target-only decoding on the same prefix. Exercise
   all-accepted, partial and rejected drafts, then check the next token and
   state. Confirm the speculative run actually proposed tokens.
5. Compare a fresh request with RAM and disk restores. Check cached and
   recomputed tokens, cancellation, branch changes and the next response.
   A matching final string alone cannot establish cache correctness.

## Independent comparisons

Historical December 2026 checks used the same single-file GGUF and fixed
IDs in Gufo and llama.cpp. Greedy top-1 matched on two trunk prompts (5 and
10 positions) and five MTP rows. Mean KL was 0.0059–0.0073 on the trunk and
0.142 on MTP. The small sample and higher draft KL do not establish
long-generation or sampling equivalence. For the MTP comparison both
implementations consume the same target hidden rows shifted by one token.
See the [oracle instructions](../../../../tools/models/ling32_air/README.md).

## Known limits

Historical runs on gfx1151 in December 2026 passed focused Exact cache and
long-context checks in both off and MTP modes at a 16,384-token context.
These are not results for a rebuild against a later Gufo revision. Snapshot
admission can still fail under pressure. The wide-tool agent case produced
extra update fields and remains unresolved.

The experimental mixed-precision search did not meet the numerical contract.
On one 4,096-token code prefix the prompt cosine was 0.995311 and perplexity
rose 1.53% against Exact. The screening limits were prompt and decode cosine
at least 0.999, mean KL at most 0.01, top-1 agreement at least 95% and
perplexity growth at most 1%. Do not treat a matching argmax as a pass.
A policy that selects arithmetic from whole-chunk expert counts also needs
to prove that extending a prompt cannot change the cached prefix.
