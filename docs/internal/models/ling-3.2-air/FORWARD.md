# Ling-3.2-air forward-pass spec

The resident path runs up to 512 prompt rows through each layer in production
(64-row verified/recorded boundary and exact dense-projection slices). MLA
attention shares each staged KV tile across multiple heads in LDS; prefill and
verification use head-grouped exact kernels with the original scalar dot and
online-softmax order (`Heads=32` for rows >= 8, `Heads=16` for 2..7 rows).
Single-row decode at position >= 63 uses a three-kernel exact path: parallel
per-key scores, parallel prefix-maximum factors encoding the original
branch/expf operand, and dimension-parallel value accumulation with the
identical branch and sum recurrence, byte-identical to the scalar kernel; the
value phase double-buffers its 32-key V/factor tile. Single-row exact
projections fuse matrices that share an activation (KDA q/k/v/f/beta/g_a, MLA
q/kv_a/gate) and generate gate/up SwiGLU directly; KDA recurrence reads its
F32 `ssm_dt` and `ssm_a` device weights without per-layer D2D copies, and
per-head RMSNorm+gate is fused. The isolated Mode D experiment selects Q8_1+INT8 WMMA for prompt
prefill (matching scalar Q8_1 for width-1 tails) while keeping committed
decode, MTP verification/correction and lookup verification exact FP32;
production remains the exact path. Q4_K/Q6_K batched projections use the
shared Qwen exact FP32-activation small-batch kernel (eight-row groups, with
Q6_K sixteen-row LogicalLanes groups for M>=16). MoE routes are compacted on
device into expert tile groups of up to eight routes; grouped MoE projections
stage activations in LDS and share gate/up decoding; the F32 router and MLA
per-head matrices reuse one weight row across token rows. KDA applies
convolution and F32 recurrence in token order. MLA writes the block's KV rows
but reads only through each query's absolute position. All batched kernels
preserve the scalar path's arithmetic order and byte-identical hidden/logits.
Single-row, streamed and unimplemented-format fallbacks remain available. MTP
neural drafting starts with a single cautious draft, requires sustained high
acceptance to grow, buffers committed rows lazily during backoff, flushes them
through one batched MTP KV pass before a probe or cache snapshot, and uses
depth-scaled backoff steps while Prompt Lookup stays eligible. Isolated
deterministic split-KV and WMMA/FP16 experiments exist outside the production
default; the production path remains Exact FP32.

During verification the model records KDA projected operands for up to 64 rows
and keeps the last verification logits rows in a per-session device buffer.
Partial commits restore the recurrent state, replay only the recorded KDA
operands for the accepted prefix and clear rejected KV rows. Wide lookup copies
(up to 64 verification rows: width 4/8/16/32/64) run through one ForwardRows
pass with GPU argmax; the greedy fast path copies only per-row token ids to
host. MTP catch-up runs the anchor and accepted rows through the MTP layer in
one batched KV-only pass. The last target hidden state and logits must describe
the committed frontier, not the proposal.

Forward-pass reference for re-implementing `bailingmoe3` in Gufo. Primary
sources, with `file:line` cites:

- llama.cpp `src/models/bailingmoe3.cpp` (tensors, KDA/MLA/MoE/MTP graph).
- llama.cpp `src/models/delta-net-base.cpp` and
  `ggml/src/ggml-cpu/ops.cpp` (`ggml_gated_delta_net_ext`, the recurrence).
- HF `modeling_bailing_moe_v3_vl.py` from `inclusionAI/Ling-3.2-air` (the
  reference implementation; KDA defers its recurrence to external
  `chunk_kda`/`fused_recurrent_kda`, so the expanded math comes from llama.cpp).

Marking: **[F]** = read from code; **[I]** = inferred; **[U]** = unverified.

## 0. Headline [F]

| item | value |
|---|---|
| layers | 42 main + 1 MTP |
| KDA layers | 35; MLA layers 5, 11, 17, 23, 29, 35, 41 |
| hidden / heads | 2560 / 32 |
| KDA head dim / state | 128; state is 128×128 per head |
| MLA dims | `kv_lora_rank=512`, `qk_nope=128`, `qk_rope=64`, `v_head=128` |
| Q projection | `q_lora_rank=null` (direct `q_proj`) |
| MoE | 512 routed + 1 shared, top-8, expert 768, 2 dense lead layers (6144) |
| position | M-RoPE `mrope_section=[8,12,12]`, `rope_theta=6000000`, YaRN ×4 |

KDA recurrent state `S` and conv history are **F32** in llama.cpp
(`llama-model.cpp` create_memory: `recurrent_type_r/s = GGML_TYPE_F32`; 35
layers × 128×128×32 = 73.4 MB). YaRN comes from the top-level `rope_scaling`
in `config.json`: `{rope_type:"yarn", factor:4.0,
original_max_position_embeddings:262144, partial_rotary_factor:0.5,
rope_theta:6000000}`; top-level `max_position_embeddings:1048576`. RoPE applies
only to the 7 MLA layers + MTP (the KDA layers take no position input).

## 1. KDA recurrence (35 layers) [F]

Sources: `bailingmoe3.cpp:250-289` (graph) and `ops.cpp:11298-11520` (the op
body). Per head, state `S` is `head_dim × head_dim` = 128×128, stored
transposed so `S[i][j]` lives at row `j` of the buffer. `d_conv = 4`.

Inputs to the recurrence, per token, per head:

```
q/k/v = SiLU(conv1d(q_proj(x) / k_proj(x) / v_proj(x)))   # short conv, kernel 4
q, k  = L2_norm(q), L2_norm(k)                            # use_qk_l2norm
A     = exp(A_log)                                        # per head, shape [32]
gate  = -5.0 * sigmoid((f_proj(x) + dt_bias) ⊙ A)         # per (head, channel), 128-dim
beta  = sigmoid(b_proj(x))                                # per head
```

The per-channel decay factor is `exp(gate)`; because `gate ∈ [-5, 0]`, the
factor is in `[e⁻⁵, 1]` — the `kda_safe_gate` bound prevents collapse. The
recurrence (one step, `ops.cpp:11480-11513`, `kda = (g->ne[0] == S_v)`):

```
S[i][:] *= exp(gate[i])            # decay, per channel i  (GDN uses one scalar per head)
u[j]  = Σ_i S[i][j] · k[i]         # retrieval
d[j]  = (v[j] - u[j]) · beta       # delta
S[i][j] += k[i] · d[j]             # outer-product update
o[j]  = (Σ_i S[i][j] · q[i]) / √Sv # readout, scale 1/√128
```

The gated output and projection:

```
out = RMSNorm(o) * sigmoid(g_proj(x))   # o_norm + g_proj output gate
out = o_proj(out)
```

Difference from Gufo's Gated DeltaNet (`src/models/qwen/ssm.cpp`): the decay is
**per-channel** (`exp(g[i])` over 128 channels) rather than one scalar per head,
and the readout scale is `1/√128`, not `1/√S_k`. The existing `deltanet_decode.hip`
cannot express the per-channel gate; extend it.

## 2. gated MLA (7 layers) [F]

Sources: `bailingmoe3.cpp:290-340`, `modeling_bailing_moe_v3_vl.py:1101-1236`.

```
q = q_proj(x)                            # [32·192=6144] since q_lora_rank=null
q_pass, q_rot = split(q, 128, 64)
compressed = kv_a_proj_with_mqa(x)       # [512 + 64 = 576]
k_pass, k_rot = split(compressed, 512, 64)
k_pass, value = split(kv_b_proj(norm(k_pass)), 128, 128)
RoPE(q_rot, k_rot)
attn = softmax(q_pass·k_pass + q_rot·k_rot, scale 1/√192) · value
gate = sigmoid(g_proj(x))                # head-wise, [32]
out  = dense(attn * gate[:, :, :, None])
```

`num_key_value_heads` is written as 1 at conversion (MQA); `k_rot` broadcasts
across heads. `qk_head_dim = 192`, `kq_scale = 1/√192`.

## 3. MoE router and block [F]

Sources: `modeling_bailing_moe_v3_vl.py:431-595`, `bailingmoe3.cpp:340-360`.

```
logits = x @ gate.weight                  # fp32
scores = sigmoid(logits)                  # score_function=sigmoid
route  = scores + expert_bias             # 512 dim; bias on probs (router_bias_on_logits=false)
# grouped top-k (llama-graph.cpp build_moe_ffn): 64 experts/group × 8 groups;
# per-group argsort_top_k(2) summed → group score; argsort_top_k(group,4);
# mask the other 4 groups with -∞; then argsort_top_k(selection,8).
probs, idx = group_limited_topk(route)
weight = scores[idx] / sum(scores[idx])   # norm_topk_prob
weight *= 2.5                             # routed_scaling_factor
y = Σ weight_i · SwiGLU_expert_i(x)
y += shared_expert(x)
```

`BailingMoeV3MLP` is `down(gate * up)` with `silu`, plus per-layer clamps:
`gate.clamp(max=L)`, `up.clamp(min=-L, max=L)` where `L` comes from
`expert_swiglu_limit_list` (42 entries: 35×0 then the **last 7 layers = 4**) and
`share_expert_swiglu_limit_list` (42 entries: 34×0 then the **last 8 layers** =
5,5,5,5,5,5,7,7). Layers 0–1 are dense (`first_k_dense_replace=2`), width 6144.

## 4. MTP (1 layer) [F]

`modeling_bailing_moe_v3_vl.py:1442-1513`; `bailingmoe3.cpp` `graph_mtp` +
`load_arch_tensors` (the `il = n_layer` block). `enorm(embeds)` and
`hnorm(hidden)` are concatenated and projected by `eh_proj` (`[2·2560 → 2560]`),
then a residual **gated MLA** attention + MoE block (same structure as the trunk
MLA layers, not KDA), ending in `layer_out_norm` (`shared_head_norm`). The draft
logits come from the **shared `output` (lm_head)**, not a separate head. Its
attention uses M-RoPE like the trunk (`build_rope` with `il=42`).

GGUF tensors (shapes `[out, in]` unless noted): `nextn.eh_proj.weight`
[5120,2560], `nextn.enorm.weight` / `nextn.hnorm.weight` [2560],
`layer_out_norm.weight` [2560]; attention `attn_q` [6144,2560],
`attn_kv_a_mqa` [576,2560], `attn_kv_a_norm` [512], `attn_k_b` [128,512,32],
`attn_v_b` [512,128,32], `attn_gate` [32,2560], `attn_out` [4096,2560]; MoE
`ffn_gate_inp` [512,2560], `ffn_exp_probs_b` [512], `ffn_gate/up_exps`
[768,2560,512], `ffn_down_exps` [2560,768,512], `ffn_*_shexp`.

## 5. Tensors (HF name → GGUF, shapes)

Shapes are HF `[out, in]` unless noted. `blk.{N}` is the layer. GGUF shapes from
`bailingmoe3.cpp:77-152`. dtype: weights are FP8 in the source and arrive as
BF16/Q4_K/Q8_0 in the GGUF after conversion; norms/biases stay F32.

| HF tensor | GGUF | HF shape | notes |
|---|---|---|---|
| `model.word_embeddings.weight` | `token_embd.weight` | [157184, 2560] | |
| `model.norm.weight` | `output_norm.weight` | [2560] | F32 |
| `lm_head.weight` | `output.weight` | [157184, 2560] | untied |
| `layers.{N}.input_layernorm.weight` | `blk.{N}.attn_norm.weight` | [2560] | F32 |
| `layers.{N}.post_attention_layernorm.weight` | `blk.{N}.ffn_norm.weight` | [2560] | F32 |
| KDA `attention.q_proj.weight` | `blk.{N}.attn_q.weight` | [4096, 2560] | 128·32 |
| KDA `attention.q_conv1d.weight` | `blk.{N}.ssm_conv1d_q.weight` | [4, 4096] | conv kernel |
| KDA `attention.k_proj.weight` / `k_conv1d` | `attn_k` / `ssm_conv1d_k` | [4096, 2560] / [4, 4096] | |
| KDA `attention.v_proj.weight` / `v_conv1d` | `attn_v` / `ssm_conv1d_v` | [4096, 2560] / [4, 4096] | |
| KDA `attention.f_proj.weight` | `blk.{N}.ssm_f_a.weight` | [4096, 2560] | decay-gate proj |
| KDA `attention.b_proj.weight` | `blk.{N}.ssm_beta.weight` | [32, 2560] | |
| KDA `attention.A_log` | `blk.{N}.ssm_a.weight` | [32] | `exp(A_log)` at convert |
| KDA `attention.dt_bias` | `blk.{N}.ssm_dt.bias` | [4096] | |
| KDA `attention.g_proj.weight` | `blk.{N}.ssm_g_a.weight` | [4096, 2560] | output-gate proj |
| KDA `attention.o_norm.weight` | `blk.{N}.ssm_norm.weight` | [128] | RMS over head dim |
| KDA `attention.o_proj.weight` | `blk.{N}.attn_out.weight` | [2560, 4096] | |
| MLA `attention.q_proj.weight` | `blk.{N}.attn_q.weight` | [6144, 2560] | 32·192 |
| MLA `attention.kv_a_proj_with_mqa.weight` | `blk.{N}.attn_kv_a_mqa.weight` | [576, 2560] | 512+64 |
| MLA `attention.kv_a_layernorm.weight` | `blk.{N}.attn_kv_a_norm.weight` | [512] | F32 |
| MLA `attention.kv_b_proj.weight` | `attn_k_b` + `attn_v_b` | [8192, 512] | split 128/128 |
| MLA `attention.g_proj.weight` | `blk.{N}.attn_gate.weight` | [32, 2560] | head-wise |
| MLA `attention.dense.weight` | `blk.{N}.attn_out.weight` | [2560, 4096] | 32·128 |
| MoE `mlp.gate.weight` | `blk.{N}.ffn_gate_inp.weight` | [512, 2560] | router |
| MoE `mlp.gate.expert_bias` | `blk.{N}.ffn_exp_probs_b.bias` | [512] | F32 |
| MoE `mlp.experts.{e}.gate/up_proj.weight` | `ffn_gate/up_exps.weight` | [768, 2560] | 512-expert stack |
| MoE `mlp.experts.{e}.down_proj.weight` | `ffn_down_exps.weight` | [2560, 768] | |
| MoE `mlp.shared_experts.*` | `ffn_*_shexp.weight` | [768, 2560] / [2560, 768] | |
| dense `mlp.gate/up/down_proj.weight` | `ffn_gate/up/down.weight` | [6144, 2560] / [2560, 6144] | layers 0–1 |
| MTP `eh_proj.weight` | `nextn_eh_proj.weight` | [2560, 5120] | 2·hidden |
| MTP `enorm/hnorm/final_layernorm` | `nextn_enorm/hnorm` / `layer_out_norm` | [2560] | F32 |

Expert weights share the FFN tensor name across experts; llama.cpp stacks all
512 into one tensor per projection at conversion (`bailingmoe3.py`).
