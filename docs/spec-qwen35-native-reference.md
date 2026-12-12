# SPEC: Correct Qwen3.5 Native Reference (Phase 3 prerequisite)

Status: DRAFT — supersedes the "wire DeltaNet into dispatch" Phase 3 plan.
Date: 2026-09-12 (Week 15 cycle)
Scope: `crates/pesti-runner` native path for `arch=qwen35` GGUFs (Qwen3.5-4B verified; Qwen3.8-27B/MoE follow).

## Why this spec exists

Phase 3 was scoped as "route DeltaNet layers through the GPU dispatch path".
Investigation on 2026-09-12 found the premise false: **pesti's native CPU
reference for Qwen3.5 does not implement the architecture correctly**, and the
config loader mis-parses this model family. GPU wiring on top of a wrong
reference produces garbage faster. The reference must be corrected first, then
validated against llama.cpp (the numerical ground truth pesti conforms to),
then moved to GPU.

Evidence sources (all read directly):
- GGUF: `~/models/hf/hub/models--unsloth--Qwen3.5-4B-MTP-GGUF/snapshots/86835bf9949e4d14d6860f7910b1340ad4f271a9/Qwen3.5-4B-UD-Q4_K_XL.gguf`
  (inspected with `cargo run -p pesti-gguf --bin gguf-inspect --features=cli`)
- llama.cpp reference: `llama-cpp-sys-2-0.1.146/llama.cpp/src/models/qwen35.cpp`
  and `src/models/delta-net-base.cpp` (vendored under cargo registry)
- pesti code: `transformer/model.rs`, `transformer/hybrid_block.rs`,
  `kernel/dispatch.rs`, `kernel/linear.rs`

## Model facts (Qwen3.5-4B, verified from GGUF metadata)

| Key | Value |
|---|---|
| architecture | `qwen35` |
| block_count | **33** = 32 main layers + 1 MTP layer (`nextn_predict_layers=1`, blk.32) |
| embedding_length | 2560 |
| feed_forward_length | 9216 (dense; `qwen35moe.cpp` exists for MoE variants) |
| attention.head_count / kv | 16 / 4 |
| attention.key_length / value_length | **256 / 256** (attention head_dim = 256, NOT 2560/16=160) |
| rope.dimension_count | 64; `rope.dimension_sections=[11,11,10,0]` (MRoPE); freq_base=1e7 |
| full_attention_interval | 4 → layers with `i % 4 == 3` are full attention (3,7,...,31), rest DeltaNet |
| ssm.conv_kernel | 4 |
| ssm.state_size | 128 (head_k_dim = head_v_dim = 128) |
| ssm.group_count | 16 (num_k_heads for delta net) |
| ssm.time_step_rank | 32 (num_v_heads) |
| ssm.inner_size | 4096 (= 32 × 128) |

Tensor inventory (441 tensors): 24 DeltaNet blocks × 14 tensors, 8 attention
blocks × 11 tensors, blk.32 = attention + `nextn.*` MTP tensors, plus
`token_embd.weight [2560, 248320]` and `output_norm.weight [2560]`.

DeltaNet block tensors: `attn_norm`, `attn_qkv [2560, 8192]`,
`attn_gate [2560, 4096]`, `ssm_conv1d [4, 8192]`, `ssm_a [32]`,
`ssm_alpha.weight [2560, 32]`, `ssm_beta.weight [2560, 32]`, `ssm_dt.bias [32]`,
`ssm_norm.weight [128]`, `ssm_out.weight [4096, 2560]`, `post_attention_norm`,
`ffn_{gate,up,down}`.

Attention block tensors: `attn_q [2560, 8192]` (Q+gate interleaved per head),
`attn_k/attn_v [2560, 1024]`, `attn_output [4096, 2560]`, `attn_q_norm/attn_k_norm [256]`,
`attn_norm`, `post_attention_norm`, `ffn_*`.

## Exact Qwen3.5 DeltaNet decode semantics (llama.cpp reference)

From `qwen35.cpp:build_layer_attn_linear` + `delta-net-base.cpp:build_delta_net_autoregressive`.
Decode = 1 token; state per V-head is a 128×128 f32 matrix `S[a, b]`
(a = key dim, b = value dim).

```
x        = RMSNorm(h, attn_norm)                          # [2560]
qkv      = W_qkv @ x                                      # [8192] = Q(16×128) | K(16×128) | V(32×128)
z        = W_gate @ x                                     # [4096]  (attn_gate.weight — output gate)
beta     = sigmoid(W_beta @ x)                            # [32]
alpha    = W_alpha @ x                                    # [32]
gate_h   = ssm_a[h] * softplus(alpha[h] + dt_bias[h])     # scalar per V-head

# short conv (depthwise, kernel 4) over qkv channels with 3-frame state:
conv_in  = concat(conv_state[3 frames], qkv)              # per channel
conv_out = silu(depthwise_conv(conv_in, W_conv1d[c]))     # [8192]
q, k     = conv_out[0:4096] split → 16 heads × 128        # after SiLU
v        = conv_out[4096:8192] → 32 heads × 128

# per-head normalization + GQA repeat:
q_h, k_h = l2norm(q_head), l2norm(k_head)                 # each 128-dim, eps from f_norm_rms_eps
q/k heads repeated 16→32: v_head h uses q/k head (h % 16) # ggml_repeat tiling semantics
q_h     *= 1/sqrt(128)                                    # delta-net-base.cpp:44,318

# delta-rule state update per V-head h:                  # delta-net-base.cpp:338-365
S       ← exp(gate_h) * S                                 # decay (g is scalar per head for GDA)
sk[b]    = Σ_a S[a,b] · k[a]                              # sk = Sᵀk
d[b]     = beta_h · (v[b] − sk[b])                        # delta correction
S[a,b]  += k[a] · d[b]                                    # S += k ⊗ d
o[b]     = Σ_a S[a,b] · q[a]                              # readout o = Sᵀq

# gated per-head norm + output gate:                     # qwen35.cpp:106-115, 352-359
out      = concat(o_h over 32 heads)                      # [4096]
out_head ← RMSNorm(out_head, ssm_norm[128]) · silu(z_head)   # PER-HEAD norm (weight is [128]!)

y        = W_out @ out                                    # [4096]→[2560] (ssm_out.weight)
h_new    = h + y                                          # residual
h_new    = h_new + FFN(RMSNorm(h_new, post_attention_norm))   # dense SwiGLU 9216
```

`ggml_l2_norm(x, eps)` semantics must be checked against ggml source when
implementing (x·rsqrt(Σx²+eps) vs x/||x||); conformance test will catch it.

## Exact Qwen3.5 attention-layer semantics (for completeness)

From `qwen35.cpp:build_layer_attn`:
- Single Q projection outputs `[n_head × head_dim × 2]`: per head, first
  `head_dim` = Q, second = **output gate** (`attn_q.weight [2560, 8192]`,
  16 heads × 256 × 2).
- Per-head RMSNorm on Q and K (`attn_q_norm/attn_k_norm [256]`).
- RoPE only on first `rope.dimension_count=64` dims; MRoPE sections
  `[11,11,10,0]`. For text-only decode (t=h=w positions) this reduces to
  standard RoPE with n_rot=64, freq_base=1e7.
- Attention scale `1/sqrt(head_dim)=1/16` unless `f_attention_scale` set.
- Output gate: `attn_out *= sigmoid(gate)` BEFORE `attn_output` projection.

## Gap analysis — what pesti has today vs what it needs

### Config parsing (`model.rs::ModelConfig` from header, ~lines 100-260)
| Item | Today | Needed |
|---|---|---|
| head_dim | `embed/num_heads`=160; KV-shape correction looks for `layers.0.attention.wk.weight` (wrong name for qwen35) → stays 160 | **256** from `qwen35.attention.key_length` |
| intermediate_dim | falls to default 11008 (keys are `qwen35.*`, not `llama.*`) | **9216** from `qwen35.feed_forward_length` |
| num_layers | `block_count`=33, no MTP exclusion | **32** main layers; blk.32 (`nextn.*`) excluded (or reserved for spec-decode later) |
| delta dims | `n_qk_heads←ssm.group_count`=16 ✓, `n_v_heads←ssm.time_step_rank`=32 ✓, `d_head/d_state←ssm.state_size`=128 ✓ | OK by luck; make explicit |

### DeltaNet reference (`hybrid_block.rs::QwenHybridDeltaNetLayer`)
| Component | Today | Needed |
|---|---|---|
| conv1d + SiLU | **missing** (loader TODO at model.rs:2648) | depthwise conv, 3-frame state per channel, SiLU |
| L2 norm q/k | missing | per-head L2 norm after conv |
| q scale 1/√128 | missing | apply before readout |
| GQA repeat 16→32 | partial (head mapping `h % n_qk`) | verify tiling order matches ggml_repeat |
| state update | `S = decay·S + β·v⊗k` — **not a delta rule** (no −Sᵀk correction) | `S += k⊗d`, `d = β(v − Sᵀk)` |
| readout | `o = S·q` (layout-dependent) | `o = Sᵀq` with S[a=key, b=value] |
| norm | full-vector RMSNorm with [128] weight on [4096] input → **panics/misnorms** | per-head RMSNorm over 128 dims × silu(z) |
| output gate z | `attn_gate.weight` never loaded | load + apply `·silu(z)` |
| decay | `exp(a_log · dt)` with a_log=ssm_a ✓ same form | OK (verify softplus saturation parity) |

### Attention reference
| Component | Today | Needed |
|---|---|---|
| Q+gate interleaved projection | expected separate wq/wk/wv/wo | single `attn_q` with per-head gate half |
| q/k per-head norm | missing for qwen35 layout | RMSNorm [256] per head |
| output gate sigmoid | missing | `attn_out *= sigmoid(gate)` pre-wo |
| RoPE | standard full-dim | n_rot=64 only, freq_base 1e7 (MRoPE→text reduction) |

### GPU dispatch (`forward_with_dispatch_opt`, model.rs:3292 `_ => continue`)
DeltaNet layers skipped entirely; `is_qwen35_hybrid()` has no callers. After
the CPU reference is correct, wire via new `DeltaNetDispatch` (reuse
`LinearDispatch` → `GpuLinearLayer` cublasLt path and `FeedForwardDispatch`;
host-side recurrence first, VRAM state via `gated_deltanet_cuda.rs` kernel +
new readout kernel as a later increment).

## Implementation stages

1. **Config/loader fixes** — head_dim=256 (key_length), ffn=9216, exclude MTP
   block, load `attn_gate`/`ssm_conv1d`, correct norm dims. Gate: model loads
   without error on CPU build. **DONE (commit 4b67ee7).**
2. **Correct DeltaNet CPU reference** — new module (e.g.
   `transformer/qwen35_gdn.rs`) implementing the semantics above exactly;
   pure-slice functions; unit tests with hand-computed vectors (conv, L2 norm,
   delta update, gated norm). Gate: unit tests pass. **DONE — 12/12 unit
   tests green (decode-step reference + GQA tiling proof); loader/dispatch
   wiring deferred to stage 5.**
3. **Correct attention CPU reference** — interleaved Q+gate, q/k norms,
   output gate, RoPE-64. Gate: unit tests + single-layer comparison.
   **DONE — `transformer/qwen35_attn.rs`, 10/10 unit tests green (QG
   interleave split, per-head RMSNorm, half-split RoPE cross-checked against
   pesti's `RopeConfig`, GQA tiling, gated output); single-layer comparison
   vs llama.cpp deferred to stage 4 conformance.**
4. **End-to-end conformance vs llama.cpp** — greedy decode ≥64 tokens on a
   fixed prompt through pesti native and `LlamaRunner` (llama.cpp FFI) on the
   same GGUF; compare top-1 token agreement (target ≥95%; exact match not
   expected due to quantized-GEMM vs f32 differences) and logit correlation.
   Gate: agreement threshold met; document divergences.
   **DONE — GATE PASS, 2026-12-12.** New `transformer/qwen35_native.rs`
   composes the stage 2/3 primitives over dequantized f32 weights (GGUF
   `[in, out]` layout, tied LM head, MTP block excluded via
   `block_count - nextn_predict_layers`); two-phase harness
   `examples/qwen35_conformance.rs` (llama.cpp phase writes tokens+logits to
   an artifact; native phase does free-run + teacher-forced replay — separate
   processes because `LlamaRunner` leaks its model allocation). Prompt
   "The capital of France is", 64 greedy tokens: **free-run top-1 agreement
   64/64 (no divergence), teacher-forced 64/64 (100%), logit Pearson r =
   1.0000 (mean and min), cosine min = 1.0000**. Native CPU decode: ~2.8
   tok/s scalar f32 (release, threaded matvec) — stage 5 baseline.

   *Model-file deviation:* conformance ran on `unsloth/Qwen3.5-4B-GGUF`
   **BF16** (`~/models/gguf/Qwen3.5-4B-BF16.gguf`, block_count=32, no MTP
   block) rather than the UD-Q4_K_XL file named in "Model facts": pesti's
   dequantizer does not support the IQ1_S/IQ1_M/IQ3_XXS/Q8_1 dtypes those
   unsloth dynamic mixes use (IQ dequant is follow-up work for native quant
   loading). BF16 dequantizes to exact f32, so both engines consume identical
   weights and the run isolates architecture/GEMM-order differences — a
   strictly cleaner gate. Architecture facts are identical across quants of
   this model.

   *Findings baked in:* (a) llama.cpp reports `n_layer=32` for the 33-block
   MTP GGUFs — the nextn block is excluded from normal decode; native matches
   via `block_count - nextn_predict_layers` and tensor-presence layer-kind
   detection cross-checked against `(i+1) % full_attention_interval == 0`.
   (b) Fixed a real bug in `gguf_weight_loader::bf16_f32`: the high byte was
   OR'd into the f32 low mantissa instead of shifted to bits 24-31, producing
   denormal-scale garbage (the branch had never been exercised on a real BF16
   file before this stage). Regression test added.
5. **GPU dispatch wiring** — `DeltaNetDispatch` + attention dispatch for the
   corrected layers; tok/s benchmark vs CPU path (target: ≥3× over the ~12.5
   tok/s llama.cpp-CPU baseline on ftw3 sm_86; local sm_89/sm_120 for dev).

Stages 1-4 complete. Stage 5 (GPU dispatch) next.

### Stage 5 status (2026-12-12)

**Profile (commit `d352116`).** `StepTiming` + `forward_step_timed` in the
native engine; `examples/qwen35_cpu_profile.rs` prints per-class breakdown.
Qwen3.5-4B BF16, CPU release, 16-step free-run: **328.7 ms/step (3.04
tok/s)**, split FFN 50.8% / GDN 29.7% / LM head 12.1% / attention 7.4% /
norms+misc ~0%. Decode is entirely weight-traffic-bound (~16 GB f32/step
against ~54 GB/s effective bandwidth); the per-class byte math checks out.

**Stage 5a (commit `880b6df`): device-resident f16 FFN + LM head.**
`Qwen35GpuFfn` (`kernel/qwen35_gpu_ffn.rs`) uploads all FFN weights once
(BF16→f16 is exact in the normal range; transposed to cuBLAS `[out,in]`
layout) plus the tied head — ~5.8 GiB VRAM — and routes `forward_step`'s
FFN sublayers + LM head through `gemm_f16_d2d` (f32 accumulate) and
`swiglu_f16_n`. No new kernels; per-step PCIe traffic ~0.8 MB. Covers
62.9% of step time. CPU path unchanged when unattached (`cpu_ffn_sublayer`
extracted, behavior-preserving; lib tests 218/218).

Gate: `examples/qwen35_gpu_ffn_gate.rs` — two-phase greedy decode (CPU vs
GPU) in one process, ≥95% top-1 agreement expected ~100% (f16 weights exact,
f32 accumulation; only argmax-tie noise possible). **Gate run DEFERRED** —
all local GPUs held by live services at deferral time (strata Studio on GPU
0 ~13.8 GB, kev-9b + strata split on GPU 1, ftw3 service); user decision
2026-12-12. Run when ≥6 GiB VRAM frees:

```
CUDA_VISIBLE_DEVICES=<idx> cargo run --release -p pesti-runner --features cuda \
  --example qwen35_gpu_ffn_gate -- ~/models/gguf/Qwen3.5-4B-BF16.gguf 32
```

**Stage 5b (planned).** GDN sublayer to device: in/out projections reuse the
5a gemm path; the delta-rule state update needs one new kernel (the legacy
`gated_deltanet_cuda.rs` is mathematically insufficient — missing the delta
correction `d = β(v − Sᵀk)`, L2 q/k norms, per-head gated RMSNorm, output
gate, conv1d+SiLU). GDN state itself is ~25 MB/step; nearly all of its 29.7%
is projection GEMVs, so even a naive device path captures most of it.
Attention (7.4%, 8 layers) can follow via the existing fused decode kernel or
stay on CPU if handoff cost dominates. Target remains ≥3× the ~12.5 tok/s
llama.cpp-CPU baseline; f16 VRAM-resident weights project to ~50-65 tok/s on
sm_89 (16 GB, 672 GB/s) — gate numbers pending.

## Risks / open questions

- ~~`ggml_l2_norm` exact formula (eps placement)~~ — RESOLVED:
  `scale = 1/max(||x||₂, eps)`; eps is a norm floor, not added under the root
  (ggml-cpu `ops.cpp`); qwen35.cpp passes `f_norm_rms_eps`.
- ~~`ggml_repeat_4d` tiling order for GQA repeat~~ — RESOLVED: tiles as
  `v_head h → q/k head h % n_qk_heads` (ggml.c `ggml_repeat`).
- ~~MRoPE text-only reduction assumption~~ — VALIDATED in stage 4 conformance:
  standard half-split RoPE over the first 64 dims matches llama.cpp (IMRope)
  to Pearson r = 1.0 across 64 decode steps; no RoPE-shaped divergence.
- ~~blk.32 MTP layer~~ — RESOLVED empirically: llama.cpp runs 32 layers on the
  33-block MTP GGUF (nextn block excluded from normal decode); native excludes
  it the same way. Spec-decode integration remains out of scope.
- Qwen3.8-27B (MoE): `qwen35moe.cpp` is the reference then; expert routing +
  shared-expert handling not yet analyzed. Separate spec section when tackled.
- The existing `QwenHybridDeltaNetLayer`/`DeltaNetLayer` CPU path may serve
  other conversions (in_proj_* naming). Do not delete; add the corrected
  qwen35 path alongside and route by arch/tensor signature.