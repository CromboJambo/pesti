# Qwen4-exp Native Reference — Staged Implementation Spec

Status: **stage 0 planning** (2026-12-28). Characterization complete from GGUF header
analysis; no native implementation yet. Follows the `spec-qwen35-native-reference.md`
pattern: verify against the FFI oracle at every stage, never re-derive from memory.

## Scope

Native (pure-Rust) inference for `general.architecture = qwen4exp` GGUF files in
pesti-runner, with minimal-to-no FFI at runtime. The bundled llama.cpp
(`llama-cpp-sys-2` 0.1.161) **supports QWEN4EXP** — it is the conformance oracle and
the semantic reference for tensor contract + forward order. Strata
(Niko1221/Strata, cloned at `~/.hermes/cache/scratch/strata-src`) is the secondary
reference: its `hy4flash_gguf` backend targets exactly this family and its
expert-streaming design informs the speed work (see §7).

Test file: unsloth `Qwen4-35B-A3B-GGUF/UD-Q2_K_XL` (2-part split GGUF, ~32 GB),
downloading to `/home/crombo/models/hf/hub/qwen4-ud-q2-k-xl-part{1,2}.gguf.part`.

## 1. Verified header facts (UD-Q2_K_XL part 1, gguf-inspect --json)

### Config keys (`qwen4exp.*`)

| Key | Value | Notes |
|---|---|---|
| block_count | 41 | 40 main + 1 nextn/MTP (`blk.40.nextn.*`) |
| context_length | 1,048,576 | 1M ctx |
| embedding_length | 2048 | |
| attention.head_count / head_count_kv | 16 / 2 | GQA |
| attention.key_length / value_length | 256 / 256 | wide heads (≠ embed/heads = 128) |
| attention.layer_types | recurrent, full_attention alternating, period 4 | also explicit `recurrent_layers` bool[41] |
| attention.full_attention_interval | 4 | |
| expert_count | 256 | MoE |
| expert_used_count | 8 | top-8 routing |
| expert_feed_forward_length | 512 | per-expert FFN width |
| expert_shared_feed_forward_length | 512 | shared expert present |
| hyper_connection.count / low_rank | 4 / 256 | multi-stream residuals |
| attention.indexer.head_count / key_length / top_k | 4 / 128 / 2048 | lightning indexer (DSA-style) |
| attention.compress_ratios | int[41], mostly 0, =4 at layers ≡3 mod 4 (+last) | per-layer KV compression |
| ple.layers / ngram_size / heads_per_ngram / conv_kernel | [1] / 3 / 8 / 4 | PLE = per-layer n-gram embeddings |
| ple.embedding_length_per_layer_input | 128 | |
| ple.head_vocab_sizes | int[16] ≈ 10,000,0xx each | cumulative via head_offsets |
| ple.layer_multipliers | uint64[] — **bit-packed**, not scalars | llama.cpp: `ple_layer_multipliers` array |
| rope.dimension_sections / freq_base / dimension_count | [11,11,10,0] / 10M / 64 | same as qwen35 |
| ssm.conv_kernel / state_size / group_count / time_step_rank / inner_size | 4 / 128 / 16 / 32 / 4096 | same SSM params as qwen35 |
| general.file_type | 10 | |

### Tensor layout (per block)

Recurrent (DeltaNet) blocks — e.g. `blk.0`:
- `ssm_conv1d.weight [4×8192] F32`
- `ssm_a [32] F32`, `ssm_dt.bias [32] F32`, `ssm_norm.weight [128] F32`
- `ssm_beta_alpha.weight [2048×64] Q8_0` — **fused** beta+alpha (qwen35 has separate ssm_alpha/ssm_beta)
- `in_proj_z.weight [2048×4096] BF16`, `in_proj_a/b.weight [2048×32/2048×32] F32`
- `attn_gate.weight [2048×4096] Q8_0`
- MoE FFN (all layers):
  - `ffn_gate_inp.weight [2048×256] F32` — router
  - `ffn_gate_inp_shexp.weight [2048] F32` — shared-expert gate scalar
  - `ffn_gate_exps.weight [2048×512×256] IQ3_XXS` — fused 3D experts (d_model × ffn_exp × n_experts)
  - `ffn_up_exps.weight [2048×512×256] IQ3_XXS`
  - `ffn_down_exps.weight [512×2048×256] IQ3_S`
  - `ffn_norm.weight [2048] F32`, `post_attention_norm.weight [2048] F32`

Full-attention blocks — e.g. `blk.3`:
- `attn_q.weight [2048×8192] Q8_0` — Q|gate interleaved (16×256×2), same as qwen35
- `attn_k/attn_v.weight [2048×512] Q8_0` — 2 kv heads × 256
- `attn_output.weight [4096×2048] Q8_0` — in = n_head×key_length
- `attn_q_norm/attn_k_norm.weight [256] F32`
- Indexer: `indexer.q_proj [2048×512] BF16`, `indexer.k_proj [2048×128] BF16`, `indexer.q_norm/k_norm [128] F32`
- Hyper-connections: `hc_attn_down_inject.weight [8192×260] Q8_0`, `hc_attn_norm.weight [8192]`, `hc_ffn_down_inject.weight [8192×260] Q8_0`, `hc_ffn_norm.weight [8192]` — 8192 = 4 streams × 2048; 260 ≈ low_rank 256 + count 4 (verify)
- Same MoE FFN tensors as recurrent blocks

Global:
- `token_embd.weight [2048×248320] IQ4_NL` — **not tied**
- `output.weight [2048×248320] Q6_K` — separate head
- `output_norm.weight [2048] F32`
- Hyper-connection output head: `output_hc_up.weight [256×8192]`, `output_hc_down.weight [8192×256]`, `output_hc_norm.weight [8192]`
- Nextn/MTP block `blk.40.nextn.*`: `eh_proj`, `enorm`, `hnorm`, `hc_head_up/down/norm`, `post_attention_norm`, `ssm_*`, `attn_gate`

### Dtype histogram (UD-Q2_K_XL — "dynamic" per-tensor quants)

F32 335, Q8_0 262, Q5_K 150, **IQ3_XXS 80** (expert gate/up), IQ3_S 24 (expert down),
BF16 24, Q4_K 17, **IQ4_XS 16**, Q6_K 1 (output), **IQ4_NL 1** (token_embd), F16 1.
~911 tensors total. pesti's `dequantize_tensor` errors on all IQ variants today.

## 2. Semantic reference sources (llama.cpp 0.1.161 + upstream master)

Root: `~/.cargo/registry/src/index.crates.io-*/llama-cpp-sys-2-0.1.161/llama.cpp/`

**ORACLE STATUS (2026-12-28): BLOCKER → PIVOT.** Two-layer problem:

1. *Tokenizer (FIXED in fork):* 0.1.161 rejects `tokenizer.ggml.pre = "qwen4"`.
   Upstream master registers:

```cpp
} else if (tokenizer_pre == "qwen4") {
    pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;
    ignore_merges = true;
    clean_spaces = false;
}
```

→ **Qwen4 tokenization = QWEN35 splitter with merges IGNORED.** Cherry-picked
verbatim into `.deps/llama-cpp-sys-2` fork + `[patch.crates-io]` (uncommitted —
path-patch to gitignored dir breaks fresh clones; promote fork to fleet Gitea or
drop when a release carries it). Verified: vocab loads, split part-2 tensor
`per_layer_token_embd.weight` (10986 MiB) loads lazy via canonical-name symlinks.

2. *Tensor naming/semantics (OPEN — structural):* vendored llama.cpp is **0.6.0**,
   master is **1.2.0**. Master reworked qwen4exp hyper-connections:
   `hc_attn_down_inject`/`hc_ffn_down_inject` = "[down | inject] in one weight"
   (llama-model.h:632-633) vs 0.6's separate fn/base/scale decomposition. The
   unsloth conversion targets master-era naming → 0.6 fails
   `check_tensor_dims: blk.0.hc_attn_down.weight not found`. Cherry-picking the
   qwen4 delta onto 0.6 graph infra = whack-a-mole; swapping the whole tree =
   binding drift against sys-crate 0.1.161. **FFI oracle DEFERRED** until a
   llama-cpp-sys-2 release tracks master naming.

**Oracle pivot:** strata (production-proven on exactly these files — "written for
Qwen3.8-Flash-Next/qwen4exp") is the baseline candidate. `strata 0.2.23` installed
on jambo (`~/.local/bin/strata`) but `serve` requires `--profile CONFIG.json`, and
jambo VRAM is nearly full (GPU0 15.3/16.4 GiB, GPU1 12.3/16.3 — Studio/hermes-main)
→ no second Qwen4 instance on jambo now. Capture baselines on ftw3 (strata already
serves qwen4-compact there) or a VRAM-headroom window; note quant-tier mismatch if
using ftw3's compact tier vs our UD-Q2_K_XL. **Master source is the semantic
reference for native work regardless** (shallow clone: `scratch/llama-cpp-master`)
— runtime goal is pure Rust, zero FFI.

**NATIVE TOKENIZER GAP (stage 2):** pesti `tokenizer.rs::from_gguf` requires
`tokenizer.ggml.merges` and applies merges unconditionally; it never reads
`tokenizer.ggml.pre`. For qwen4 it must skip merge application (same splitter as
qwen35 — which conformance-verified 64/64 — minus merges).

- `src/llama-model.cpp` — tensor names, QKV split segments (QWEN4EXP grouped with
  QWEN3NEXT/QWEN35/QWEN35MOE/CLEF at ~line 613), nextn eh_proj scales (~1705)
- `src/llama-hparams.h` — `indexer_*` fields (283–298: n_head, head_size, top_k,
  kpool + select_tail/row/by_order, block_size, local_blocks, is_indexer_full_impl),
  `n_ff_shexp` (111), `dsv4_hc_mult`/`dsv4_hc_sinkhorn_iters` (303–304),
  PLE defines (13–14: LLAMA_MAX_PLE_NGRAM 8, LLAMA_MAX_PLE_HEADS 64) +
  `ple_layer_multipliers` bit-packing (327); master adds 3 qwen4 refs
- `src/llama-graph.cpp` — forward construction (locate via hparams flags; arch enum
  not referenced directly there)
- `src/llama-memory-hybrid-idx.{h,cpp}` — indexer-aware hybrid KV memory
- `src/llama-kv-cache.{h,cpp}` — compress_ratio handling

Strata (`~/.hermes/cache/scratch/strata-src`): **"Strata was written for one model
(Qwen3.8-Flash-Next, `qwen4exp`)"** (`engine/include/strata/artifact/model_family.hpp:3`)
— Qwen4Exp family = Qwen3.8-Flash-Next + fine-tunes/pruned variants (Swift 1.5, the
Coder). Strata does NOT consume llama.cpp's Qwen4 GGUFs directly:
`gguf_reader.hpp::split_qwen4_merged()` (~582) rewrites merged projections
(attn_qkv_gate, ssm_beta_alpha) into a trunk view via `tools/qwen4_split_gguf.py`;
app/host scripts (`add-qwen4-*.mjs`) patch GGUF metadata at ingest. These are
Python/TS reference implementations of the tensor-split semantics — cross-check
against llama.cpp before trusting either alone (open Q8). Engine backends:
`hy4flash_gguf/`, `inkling2/` (see §7 survey).

## 3. Deltas from qwen35 (what must be built)

1. **MoE FFN**: router top-8 over 256 experts + shared expert; fused 3D expert
   tensors `[d_model × ffn_exp × n_experts]` (GGUF ne[0]-fastest layout — verify
   axis order against llama.cpp split code); per-expert dequant on demand.
2. **Hyper-connections**: 4 residual streams (8192-wide state), down_inject mixes
   [8192×260], sinkhorn-normalized combination (dsv4_hc_* params). Replaces the
   single-stream residual + post-attn/post-ffn norm pattern.
3. **Lightning indexer**: q/k projections → top-k (2048) KV selection per query,
   key-pool rows (3 slots, pooled key in last), block structure; sparse attention
   over selected positions only. compress_ratios=4 layers interact with KV cache.
4. **PLE**: per-layer n-gram embeddings (ngram 3, 8 heads/ngram, conv 4, ~10M vocab
   per head, bit-packed layer multipliers). Only `ple.layers=[1]` here — one layer.
5. **Fused ssm_beta_alpha** [d×64] split into beta|alpha halves (verify order vs
   qwen35's separate tensors).
6. **Explicit recurrent_layers bool array** instead of derived i%4!=3.
7. **HC output head**: 8192→mix→256 up/down before `output.weight`.
8. **Nextn/MTP block** with its own hc_head_* — excluded from main forward
   (nextn_predict_layers=1), same as qwen35.

## 4. Memory reality (drives load-path design)

35B params × f32 = ~140 GB > jambo's 62 GB RAM. The current
`load_gguf_weights` (dequantize-all-to-f32 + raw_tensors) cannot hold this model.
Required: streaming/lazy path — mmap raw quantized data, dequantize per-tensor or
per-expert on demand, keep hot experts cached. `pesti-expert-cache` crate is the
designed home for this (VRAM adaptive cache / RAM pinned arena / SSD mmap tier +
doorbell overlap); it currently has **no production callers**. `GgufWeights.raw_tensors`
+ QuantizedLinear tile-dequant is the existing partial mechanism.

## 5. Staged plan

- **Stage 0 — load-path prerequisites** (unblocks everything):
  - 0a. Split GGUF: determine part-2 format (header vs raw continuation); support
    via concatenation or parser continuation offsets.
    **DONE 2026-12-28 (`ca8a28e`)**: `pesti-gguf/src/split.rs` — `parse_gguf_split()`
    resolves every tensor to its declaring segment at that segment's own data-section
    offset; loader (`load_gguf_weights*`) is segment-aware. Verified on the real file:
    912 tensors / 2 segments, PLE table at segment 1 offset 192.
  - 0b. IQ dequant kernels: IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL (minimum for this file;
    consider full IQ family — fleet UD files use more). Reference: llama.cpp
    `src/llama-quant.cpp` / imatrix-quants. Cross-test strategy: strata format
    vectors if available, else end-to-end vs FFI generation.
    **DONE 2026-12-28**: pure-Rust ports in `pesti-runner/src/iq_dequant.rs` +
    mechanically-generated tables (`iq_dequant_tables.rs`, entry counts asserted
    against master's `ggml-common.h`). Dual-reference verification vs a standalone C
    harness compiled from llama.cpp **master** (vendored 0.6.0 lacks these kernels'
    current form): bit-exact on synthetic goldens (embedded in-repo, 4 formats) AND
    real Qwen4-exp tensor slices — 8192 blocks/format vs master C, byte-identical:
    IQ3_XXS `blk.0.ffn_gate_exps`, IQ3_S `blk.0.ffn_down_exps`, IQ4_XS
    `blk.16.ffn_down_exps`, IQ4_NL `per_layer_token_embd` (cross-segment).
    Tooling: `examples/iq_verify.rs` (`--scan` inventories IQ tensors; extract mode
    dumps raw+f32 for harness comparison). Wired into `dequantize_tensor` + K/IQ
    inference block sizes.
    **New dtype-layout fact** (corrected by `iq_verify --budget` histogram): down experts
    are IQ3_S ×24 (blk 0–15 **and** 24–31) + IQ4_XS ×16 (blk 16–23 **and** 32–39) —
    banded, not a linear switch; `token_embd.weight` and the PLE table are IQ4_NL;
    gate/up experts are IQ3_XXS on all 40 blocks. Expert class = 123 tensors:
    120 IQ (blk 0–39) + **3 Q4_K — blk.40 (nextn/MTP) carries a full routed MoE
    FFN in the same [in,out,n_experts] layout** (header-parse verified; dtype 12 =
    Q4_K). Shared experts are separate per-block 2D tensors (`ffn_gate_shexp/up_shexp
    [2048×512]`, `ffn_down_shexp [512×2048]`, `ffn_gate_inp_shexp [2048]` F32; 164
    total = 41 blocks × 4) — dense class, computed as a regular FFN and added (master
    `qwen4exp.cpp:351-354,1629-1634`, "as in the Qwen3Next reference"). Axis order
    resolved → §6.2.
  - 0c. Lazy/streaming load design (expert-cache integration sketch).
- **Stage 1 — FFI baseline**: ~~conformance corpus capture on UD-Q2_K_XL via
  pesti-cli FFI runner~~ **DEFERRED 2026-12-28**: the local llama-cpp-sys-2 fork
  fixes the `qwen4` pre-tokenizer, but vendored llama.cpp 0.6.0 predates master's
  qwen4exp hyper-connection tensor rework (`hc_*_down_inject` merged weights) that
  the unsloth conversion targets — FFI load fails on `blk.0.hc_attn_down.weight not
  found`. Structural gap, not a cherry-pick fix. Baseline instead: **strata**
  (production-proven on exactly this family) for speed; llama.cpp **master** source
  (`scratch/llama-cpp-master`) as the semantic reference for native math.
- **Stage 2 — config + arch mapping**: **DONE 2026-12-29** — `qwen4exp_native.rs`:
  header-level `derive_config(&GgufHeader)` (lazy-load compatible; no tensor
  materialization) covering all qwen4exp.* keys incl. bool/int32/uint64 arrays;
  routing decision = **hybrid, qwen35 pattern**: `ModelArch::Qwen4Exp` variant for
  detection + generic-path rejection in `from_gguf_weights`, string arch check inside
  the native module. Real-file test asserts every value against the stage-0 KV dump.
  New facts: `attention.recurrent_layers` is a BOOL array (GGUF type 7 — parser
  yields `GgufKvValue::Bool`, integer accessors skip it); blk.40 (MTP) = full
  attention + compress_ratio 4; PLE table carries 498 reserved rows beyond
  Σ head_vocab_sizes (160,003,584 cols vs 160,003,086 summed).
- **Stage 3 — MoE FFN native**: **DONE 2026-12-29** — `transformer/qwen4exp_moe.rs`:
  full recipe extracted from master with inline citations (softmax gating, top-k +
  F16-min-clamped renormalization, no weight scale, SwiGLU experts, sigmoid-gated
  shared expert added). `moe_ffn_forward` + slab extraction (`dequant_expert_slab`,
  dtype geometry from the verified `GgufDtype` tables) + `DequantizedSharedExpert`.
  FFI intermediate capture unavailable (stage 1 deferred) → verification is
  synthetic bit-exact tests (7/7: router/GEMV/softmax/top-k/clamp/slab offsets/
  IQ3_XXS+Q4_K+Q5_K dispatch/full-forward vs independent reference, `to_bits`
  equality); stage-gated e2e lands with the stage-5 conformance gate.
- **Stage 4 — hc + indexer + PLE semantics**: **4a EXTRACTION DONE 2026-12-29** →
  §9 (complete layer architecture from master `qwen4exp.cpp`: HC math, GDN dims,
  QSA indexer, PLE constraints; open questions #6/#7 resolved). Implementation
  sub-stages 4b-4e planned in §9.7; per-sublayer trace comparison (qwen35 pattern)
  lands with 4e.
- **Stage 5 — conformance gate**: teacher-forced top-1 ≥95% + logit r ≥0.99 on
  UD-Q2_K_XL (judge by TF, not free-run — qwen35 lesson).
  **DONE 2026-12-28 (`aeb774f` + `b9dd154`)**: 48-position gate **PASS** —
  top-1 46/48 = 95.8%, mean logit r=0.992216 (min 0.9536), native 1979s.
  Residual-drift root cause: master's Q8_0 matmul kernel noise floor (~1e-2/
  layer), proven by independent clean-F32 recompute matching pesti at rel=4e-7
  vs master at 1.2e-2 (§14). Strata-level 40×48 trace profile: no jump layers,
  QSA < GDN drift, PLE clean; worst position p25 = chaotic amplification of
  reference-kernel noise through recurrent state, top-1 preserved (§15).
- **Stage 6 — speed**: integrate expert streaming (strata survey → pesti), finish
  plan.rs CUDA-graph capture for jambo GPUs, measure vs FFI + strata.

## 6. Open questions (resolve during stages)

1. ~~Split GGUF part-2 format~~ — **RESOLVED (2026-12-28)**: each part is an
   independent GGUF v3 file. Part 2's mini-header carries KV
   `split.no=1, split.count=2, split.tensors.count=912` and declares exactly one
   tensor: `per_layer_token_embd.weight [128×160003584] IQ4_NL` (stored
   11,520,258,048 B, offset 0 relative to part-2 data). Part 1's header does NOT
   list it (911 tensors; 911+1=912 ✓). Stage 0a design: multi-segment
   `GgufWeights` — parse part 1 normally, then each sibling part's mini-header,
   map declared tensors to (segment, offset) slices. Filename pattern
   `-0000N-of-0000M.gguf` for discovery; `split.*` keys for validation.
2. ~~Expert tensor axis order in the fused 3D layout~~ **RESOLVED (0c-ii,
   2026-12-29): `[in_dim, out_dim, n_experts]` — experts on the SLOWEST axis
   (ne[2])**. gate/up = [n_embd=2048, n_ff_exp=512, n_expert=256]; down =
   [n_ff_exp=512, n_embd=2048, n_expert=256]. Per-expert contiguous slab of
   in×out elements (1,048,576 = 4096 IQ blocks), ne[0] fastest within the slab.
   Evidence: master `qwen4exp.cpp:348-349` create_tensor dims match the file's
   declared dims exactly (master validates at load; unsloth files run in
   production); `build_lora_mm_id` → `ggml_mul_mat_id_ext` consumes the 3D
   tensor directly, no permute (`llama-graph.cpp:2059,2732-2747`); same
   convention in afmoe/arctic/qwen35moe; strata's splitter passes expert tensors
   through unchanged (only merged 2D projections get axis-1 splits). GEMV
   implication: gate/up slab is d_model-fastest → each ffn column is a contiguous
   2048-elem dot operand (IQ blocks never straddle columns: 2048/256 = 8 per
   column); down slab is ffn-fastest → strided access or transpose-at-dequant.
3. hc_down_inject [8192×260]: exact decomposition of 260 (low_rank+count?) and
   sinkhorn iteration semantics.
4. Indexer top-k selection: per-query or per-block? k-pool row update order?
5. PLE forward: n-gram hash → embedding lookup → conv → add to residual where?
   **Table identified**: `per_layer_token_embd.weight [128×160003584] IQ4_NL` lives
   in split part 2 (128 = embedding_length_per_layer_input; 160M ≈ Σ head_vocab_sizes
   over 16 n-gram heads). **Lookup formula extracted (stage 3, `qwen4exp.cpp:1660-1665`
   comment)**: `mixed_n = XOR_i(t[p−i]·m[i])` over the last n tokens (m =
   `ple.layer_multipliers`); `row_h = mixed_n % head_vocab_sizes[h] + head_offsets[h]`;
   hash runs host-side (ggml lacks int64/xor); EOS (`ple.eos_token_id`) resets the
   window. **Geometry refined (stage 2)**: Σ head_vocab_sizes = 160,003,086 exactly;
   head_offsets are exact cumulative sums of sizes; the table carries 498
   reserved/padding rows beyond the head ranges — reservation scheme open. Still
   open: heads_per_ngram(8) → 16 head-range mapping, conv kernel semantics,
   residual injection point (stage 4).
6. ~~compress_ratios=4: KV-cache compression for those layers — how does it interact
   with the indexer's selected positions?~~ **RESOLVED (stage 4a, §9.4)**:
   compress_ratio = the QSA indexer's pool block size (kpool=4). Indexer keys are
   cached per cell as [raw|pooled]; pooled key = mean of 4 consecutive raw keys →
   RMSNorm → RoPE at pool position. Attention selects top `indexer_top_k/kpool`
   = 512 pools (= 2048 cells) + the incomplete tail block; everything else masked.
7. ~~ssm_beta_alpha [d×64] split order (beta|alpha vs alpha|beta).~~ **RESOLVED
   (stage 4a, §9.3)**: **[beta(32) | alpha(32)]** — master merges via
   `create_merged(SSM_BETA_ALPHA_CAT, BETA, ALPHA, …)` and the merged-weight
   convention is `[a | b]` (`qwen4exp.cpp:323`, :283 comment).
8. Does strata hy4flash_gguf diverge semantically from llama.cpp anywhere (e.g.
   their own hc/indexer implementation)? Cross-check before trusting either alone.

## 7. Strata speed survey (DONE 2026-12-28 → `docs/strata-speed-survey.md`)

Full file:line evidence + measured-vs-architectural tags in the survey file. Ranked
by expected pesti payoff:

1. **Two-priority NVMe/RAM expert streaming** — demand reads preempt 512 KiB-chunked
   speculative prefetch; gate/up compute starts while `down` still reading;
   prefetch→demand promotion avoids duplicate I/O (`ink_cold_store.hpp:284-397,471-500`,
   `ssd_stream_scheduler.hpp`, `moe_wave_plan.hpp`). llama.cpp has NO per-token expert
   residency management. → completes `pesti-expert-cache`'s sketch (2-priority queue,
   split waits, copyback insert); wire into runner MoE FFN (currently materializes all).
2. **Zero-sync in-graph CPU/GPU doorbell** — device kernel inside the captured graph
   writes misses+input to mapped host mailboxes; NUMA-bound AVX pools compute cold
   experts concurrently; token-end kernels decay counts/promote hot experts
   (`hybrid_doorbell.h:7-18,37-50`, `hybrid_doorbell.cu:230-368`). → adopt protocol in
   `pesti-expert-cache/src/doorbell.rs`.
3. **Whole-pass CUDA graph capture** — pointer-stable buffers (VMM base never moves),
   graph-key invalidation by address/shape, permanent eager fallback on failure; one
   launch per token (`ink_runner.cuh:7390-7425`, `forward.cu:3305-3346`). → finish
   plan.rs CUDA backend with this invalidation pattern.
4. **Online expert heat + persisted profile** — lazy halve/100-token decay, sampled-CLOCK
   admission, 32-token-half-life EMA blended with static prior, ranked profile saved/loaded
   for warm cold-starts (`expert_heat.hpp:11-49`, `ink_elastic_sec4.hpp:36-115`). (`terminal/serve/expert_heat.py` is only a UI viewer.) → upgrade `RoutingHeatMap`.
5. **KV quantization (int8/fp8/K8V8/K8V4) + 64-token pages** — measured on Qwen4-35B:
   int8 KL 0.0070, fastest prompt processing (3,604 vs 2,841 tok/s @32K), decode unchanged
   (`ink_batch.h:14-36`, `docs/QWEN4_35B.md` §5). → pesti kv_cache.rs is plain Vec<f32>;
   biggest long-context gap; benefits ALL models (not qwen4-gated).
6. **Adaptive speculative decoding** — cost model + per-position acceptance priors learned
   per session; lookup drafting 2-5 accepted/check on Qwen4-35B without MTP
   (`spec/controller.cpp:16-60`, `gpu_sampler.cu`). → port controller + lookup drafter.
7. **Small-window matvec kernels** — MMVQ-IL interleaved activations (bitwise-identical,
   per-arch rows tables) + EXPDEC smem expert grouping (~60% scattered-load overhead
   eliminated). Only pays off once verify windows/batching exist. Copy parity-gate harness.
8. **Conversation/prompt-state cache** — 57K-token prompt restored in 0.301s via
   graph-stable device allocations (`conversation_cache.hpp:12-16`).

**Not worth porting**: pipeline-windows multi-GPU (mismatched jambo cards), peer VRAM/UMA
(3+ cards), batched DMA (no demonstrated e2e gain), QSA rows kernel (Flash-Next-specific).
Tail-skip (+18-23% on 8-12GB cards, measured) = opt-in flag later; changes outputs.
**Already in pesti — extend, don't rebuild**: fused decode attention, sampler, plan.rs
capture abstraction, expert-cache skeleton.

**Sequencing insight**: techniques 1-4 are the qwen4-MoE enablers (stage 6 of §5);
technique 5 (KV quant) is independent and benefits current models now; 6-8 are
post-conformance speed work.

## 8. Stage 0c — lazy/streaming load design (expert-cache integration sketch)

### 8.1 Measured memory budget (`iq_verify --budget`, UD-Q2_K_XL, 2026-12-29)

| class | tensors | stored GB | eager-f32 GB |
|---|---|---|---|
| experts (`*_exps`) | 123 | 13.7 | **132.1** |
| tables (token_embd, PLE, output) | 3 | 12.2 | **86.0** |
| dense (attn/ssm/hc/norm/router) | 786 | 1.7 | 7.5 |
| **TOTAL** | 912 | 27.7 | **225.5** |

Dtype histogram: IQ3_XXS ×80 (85.9 GB f32), IQ3_S ×24 (25.8), IQ4_XS ×16 (17.2),
IQ4_NL ×2 (84.0 — PLE alone is 20.48B elems = 81.9 GB f32), Q8_0 ×262, Q5_K ×150,
Q4_K ×17, Q6_K ×1, F32 ×335, BF16 ×24, F16 ×1.

**Key insights:**
1. Eager f32 materialization = 225.5 GB (peak 253 GB via `load_gguf_weights`, which
   also retains raw) — the old "~140 GB" estimate missed the PLE table (20.5B elems).
2. **The PLE table alone (81.9 GB f32) exceeds jambo's total RAM (62 GB)** — it must
   stay IQ4_NL-raw and dequantize per-row, not just the experts.
3. Dense class fits trivially (7.5 GB f32) — attention/ssm/hc/norm/router keep the
   existing eager path unchanged.
4. Stored total is 27.7 GB — the whole model fits on NVMe with room; the problem is
   purely f32 materialization, not storage.

### 8.2 Tier architecture (mapped to `pesti-expert-cache`)

- **Tier D — dense, eager**: dequantize to f32 at load → existing `Linear` wiring.
  ~7.5 GB resident. No change from today's path.
- **Tier T — tables, row-lazy**: PLE `per_layer_token_embd.weight` stays IQ4_NL raw on
  mmap; dequantize per-row on n-gram lookup with an LRU row cache (access pattern is
  sparse: 160M rows, a token touches ~16 head rows). `token_embd.weight` (2.0 GB f32)
  and `output.weight` (2.0 GB) go eager — they fit and are accessed densely.
- **Tier E — experts, expert-cache**: IQ3_XXS/IQ3_S/IQ4_XS raw stays mmap'd in the GGUF
  parts; `ExpertCache` manages VRAM/RAM residency via `RoutingHeatMap`; misses compute
  on CPU through `SsdExpertSource`. Working set per token: top-8 of 256 routed + shared.

Residency target on jambo (62 GB): dense 7.5 + tables 4.0 eager + PLE raw mmap 11.5
(page-cache evictable) + expert cache budget (~20-30 GB VRAM/RAM for hot experts) +
KV cache — fits with headroom; cold experts are NVMe reads, not OOM.

### 8.3 Integration seams (concrete)

1. **`LazyGgufWeights`** (new, pesti-runner beside `gguf_weight_loader.rs`): wraps
   `SplitGguf` + mmap handles; `tensor_raw(name) -> &[u8]`, `dequant_tensor(name) ->
   Vec<f32>` on demand, `tensor_row(name, row) -> Vec<f32>` for Tier T. Replaces the
   eager HashMap for qwen4exp only; existing models keep `load_gguf_weights`.
2. **`LlamaModel::from_lazy_weights`** (new constructor): dense → existing Linear path;
   experts → register raw slices with `ExpertCache` (no materialization); PLE →
   `RowLazyTable` wrapper. Wiring lands stage 3 (needs qwen4exp forward semantics).
3. **`SsdExpertSource::compute_expert`** (`source.rs:~400`, currently zero-fill
   placeholder): per-expert dequant (IQ3_XXS gate/up + IQ3_S/IQ4_XS down via the
   stage-0b kernels) → SwiGLU GEMV using existing int8/f32 kernels. Biggest new code
   in stages 3/6; the dequant half is already done and bit-exact.
4. **Expert axis order** (open question §6.2 — **RESOLVED 0c-ii**): `[in_dim,
   out_dim, n_experts]`, experts slowest; per-expert slab contiguous in×out
   elements. gate/up d_model-fastest (column-contiguous GEMV operands); down
   ffn-fastest (transpose-at-dequant or strided). blk.40 nextn/MTP experts are
   Q4_K, same layout — stage 3b must cover them (dequantize_tensor already does).

### 8.4 Crate gaps vs strata (stage 6 backlog, NOT 0c)

`pesti-expert-cache` has: `ExpertCache` coordinator, `ExpertSource` trait,
`RamExpertSource` (semi-real), `SsdExpertSource` (placeholder), `RoutingHeatMap`,
`DoorbellProtocol`, `PinnedArena` — 2,233 lines, zero production callers.
Missing for strata parity (§7 techniques 1-4): two-priority demand/prefetch queue with
chunk-boundary cancellation, gate/up vs down split waits, prefetch→demand promotion,
copyback insertion, idle preloader, in-graph doorbell, STRP heat-profile persistence.
0c needs only the load-path skeleton; scheduler sophistication is stage 6.

### 8.5 Staged implementation plan

- **0c-i — DONE (this commit)**: fail-fast budget guard in both loaders
  (`guard_eager_materialization`: reject when f32+raw estimate > MemAvailable, with
  `PESTI_ALLOW_BIG_LOAD=1` escape hatch + >50% warn) + `iq_verify --budget` tooling +
  5 unit/real-file tests. Qwen4-exp now dies with a clean pointer to this section
  instead of an OOM-kill mid-load.
- **0c-ii**: expert axis-order verification (master source + strata packer cross-check).
- **Stage 2**: config/arch mapping (`qwen4exp.*` keys; routing decision).
- **Stage 3a**: `LazyGgufWeights` + `RowLazyTable`(PLE) + `from_lazy_weights` skeleton
  (dense eager, experts registered, compute stubbed).
- **Stage 3b**: real `SsdExpertSource::compute_expert` + router/top-k wiring.
- **Stage 6**: two-priority scheduler, doorbell, heat persistence (strata parity).

### 8.6 Guard behavior (0c-i, verified)

`load_gguf_weights` / `load_gguf_weights_f32_only` parse the header first, then compare
Σ(element_count×4) [+ Σ stored when raw is retained] against `/proc/meminfo`
MemAvailable. Qwen4-exp on jambo: 253 GB needed vs ~55 GB available →
`RunnerError::ModelLoad("eager f32 materialization needs 253.2 GB ... requires the
streaming/lazy load path (design: docs/spec-qwen4-native-reference.md §8; override:
PESTI_ALLOW_BIG_LOAD=1)")`. Regression: `qwen4_exp_guard_rejects_when_ram_short`
(header-only parse, skips on hosts where the guard wouldn't fire — zero OOM risk).

## 9. Stage 4a — layer architecture extraction (2026-12-29, master `qwen4exp.cpp`)

All line refs are `scratch/llama-cpp-master/src/models/qwen4exp.cpp` unless noted.
Tensor inventory cross-checked against the UD-Q2_K_XL part-1 header (blk.0 = GDN,
blk.3 = full-attn).

### 9.1 Hyper-connections (DeepSeek-V4 style, hc=4 streams)

- **Trunk**: `res_hc [n_embd × hc]`, initialized as **hc identical copies of the
  token embedding** (`hc_init`, :570-575). Width hc_dim = 4×2048 = 8192.
- **Per-sublayer mix** (`build_hc_mix`, :423-497; two modules per layer: attn + ffn):
  1. `xn = RMSNorm(trunk) ⊙ gamma` — gamma `[n_embd, hc]` (file: flat `(8192,)` F32,
     `TENSOR_ALLOW_RESHAPE`); converter folds each gamma to `(1 + w)`; reduce over the
     trunk, scale per-stream.
  2. `lo_inject = (w_down_inject · xn) / hc` — merged `[hc_dim → hc_lr + hc]` =
     `(8192, 260)` Q8_0 (`create_merged(...DOWN_INJECT, DOWN, INJECT, hc_dim, hc_lr, hc)`,
     :300-303); split into `lo[256] | inject[4]`.
  3. `lo = silu(lo)`; `gate = w_up · lo` — `w_up [hc_lr → hc_dim]` = `(256, 8192)` Q8_0.
  4. `gated = xn ⊙ sigmoid(gate)` reshaped `[n_embd, hc]`; **mixed = mean over the
     streams** → single-stream sublayer input. (`inject[4]` returned for combine.)
- **Combine** (`build_hc_combine`, :499-537): `w = 2·sigmoid(inject)` per stream
  ("2*sigmoid centres the scatter weights on 1, so a zero injection is a plain
  residual add"); `res_c += block_out · w[c]` — identity comb: every stream receives
  the same block output scaled by its own weight.
- **Final mixer = the output norm** (there is no separate final norm, :225): global
  `hc_head_norm [n_embd, hc]` / `hc_head_down [hc_dim, hc_lr]` / `hc_head_up
  [hc_lr, hc_dim]`, mix without inject → `lm_head`.

### 9.2 Layer flow (:577-640)

Per `il ∈ 0..39`: `[PLE if is_ple(il)]` → `hc_mix(attn)` → GDN (`is_recr`) or QSA
attention → `hc_combine` → `hc_mix(ffn)` → MoE FFN (stage 3 module) → `hc_combine`.
The MTP head reads the hc-wide residual **before** the final mixer.

### 9.3 GDN layers (`recurrent_layers[i]=1`; tensors :305-327, wiring :1451+)

Dims (:281-289): `head_k_dim = head_v_dim = ssm.state_size = 128`;
`n_k_heads = ssm.group_count = 16`; **`n_v_heads = ssm.time_step_rank = 32`**
(time_step_rank doubles as the value-head count); `key_dim = 2048`, `value_dim = 4096`,
`conv_dim = key_dim·2 + value_dim = 8192`.

| Tensor | Shape (file) | Role |
|---|---|---|
| `attn_qkv_gate` | `(2048, 12288)` Q5_K | merged `[q(2048)｜k(2048)｜v(4096)｜z(4096)]` (:320-321) |
| `ssm_conv1d` | `(4, 8192)` F32 | depthwise causal conv over `[q｜k｜v]` — **z excluded** |
| `ssm_beta_alpha` | `(2048, 64)` Q8_0 | **`[beta(32)｜alpha(32)]`** ([a\|b] merge convention, :323) → open q.7 resolved |
| `ssm_a` | `(32,)` F32 | per-v-head decay |
| `ssm_dt.bias` | `(32,)` F32 | per-v-head dt bias |
| `ssm_norm` | `(128,)` F32 | RMSNorm over head_v_dim |
| `ssm_out` | `(4096, 2048)` Q8_0 | output projection |

Recurrence: the graph inherits **`llm_build_delta_net_base`** — the same delta-net
algorithm as Qwen3.5 → **reuse pesti `qwen35_gdn.rs` / `gated_deltanet.rs` with the
new dims**; `build_layer_attn_linear` (:1451+) is the wiring reference (4b).

### 9.4 Full attention + QSA indexer (`recurrent=0` layers; :1360-1450, :1055-1360)

- `attn_q (2048, 8192)` Q8_0: **per-head `[q(256)｜gate(256)]` interleaved** —
  `build_qkv` with head width ×2; Qcur and gate are strided views of the same output
  ("Each query head packs the query and gate together", :1381).
- `attn_k/v (2048, 512)` Q8_0 (2 kv heads × 256); `attn_output (4096, 2048)` Q8_0.
- Per-head RMSNorm on Q and K (`attn_q/k_norm (256,)`); **gate is not normed**.
- RoPE: `dimension_count=64`, sections `[11, 11, 10, 0]` ("IMRoPE") — sectioned
  partial rope; exact semantics in `build_rope` (4c read target).
- `kq_scale = 1/√256` (`f_attention_scale` unset in KV).
- Output gating: `attn_out ⊙ sigmoid(gate)` per head → `wo`.
- **QSA** (layers with `compress_ratios[i]=4`; open q.6 resolved — compress_ratio is
  the indexer's pool block size):
  - Indexer projections are **BF16** (dtype 30): `index_q_proj (2048, 512)` = 4 heads
    × 128, `index_k_proj (2048, 128)`; `index_q/k_norm (128,)`.
  - Cache rows store `[raw_key(128)｜pooled_key(128)]` per cell. **Pooling = mean of
    kpool=4 consecutive cells' raw keys → RMSNorm(index_k_norm) → RoPE at the pool
    position**; pooling precedes norm/rotation so raw keys get neither (:1073).
  - Scoring: `q = index_q_proj·cur` → norm → rope; **lightning indexer**: rectified
    head scores summed unweighted, every head weight = `1/√128` (:1170-1173).
  - Selection: top **512 pools** (`indexer_top_k/kpool` = 2048/4) **+ tail** (the
    incomplete trailing block is always kept, `select_tail=true`); attention masked
    to selected cells (−inf elsewhere); dead slots scatter to dump rows (flash-attn
    compat detail, :1230+).

### 9.5 PLE (layer 1 only; `build_ple` :1842+ — 4d read target)

- Constraint: PLE layers must be GDN layers (:200-202 throws otherwise);
  `ple.layers=[1]` ✓ blk.1 is recurrent.
- **Injection point**: `build_ple(recr_state, ple_emb, res_hc, il)` runs on the trunk
  **before** the attn hc_mix (:587-589).
- Hash (:1660-1665 comment): `mixed_n = XOR_i(t[p−i]·m[i])` over the last n tokens;
  `row_h = mixed_n % vocab[h] + offset[h]`; host-side (ggml lacks int64/xor); EOS
  (`ple.eos_token_id`) resets the window.
- **Padding resolved**: "the converter pads the table" (:248) — master only requires
  rows ≥ max(offsets+sizes); the 498-row delta (160,003,584 − 160,003,086) is
  converter padding. Table loads `TENSOR_READ_LAZY` (:262) — matches §8 tier T.
- Resolved in 4d (§9.7): heads mapping = `(n_gram−1)·heads_per_ngram` formula;
  conv = dilated depthwise causal (dil=n_gram, hist=9); trunk combination =
  `res_hc += gated + conv_out`.

### 9.6 MTP block (blk.40; `graph_mtp` :665-762) — deferred

Separate graph: previous hc-wide residual `h [n_embd×hc]` + token embedding →
`enorm`/`hnorm` → `eh_proj` concat projection → its own hc/attn(QSA)/ffn modules →
nextn `hc_head` mixer → logits. Native v1 = main stack only; MTP is optional
(speculative decoding) and lands after stage 5.

### 9.7 Sub-stage plan

- **4b GDN — DONE 2026-12-29**: `transformer/qwen4exp_gdn.rs` — `GdnLayerWeights`
  (tier-D f32; `from_raw` dequant seam via `dequant_by_dtype`, Q8_0 arm added) +
  `gdn_layer_forward` (qkvz split at conv_channels → beta|alpha split → decode step
  → ssm_out). `qwen35_gdn.rs` parameterized: `GdnGateAct::{Silu, Sigmoid}` +
  `gated_rmsnorm_sigmoid` (the one numerical difference, qwen4exp.cpp:806);
  `qwen35_gdn_decode_step` kept as a bit-exact Silu wrapper (refactor-guard test).
  4 synthetic tests incl. two-token forward vs independent reference — exact.
  PITFALLS: reference conv-ring shift must slice per channel (`ring[c*kh..]`) like
  the kernel, not the flat buffer; `dequantize_q8_0_ggml` takes `(data,
  element_count)` unlike the block-count K-quant dequantizers; conv1d file layout
  `(ne0=kernel, ne1=channels)` maps 1:1 onto `conv_w[c*kernel+k]`.
- **4c QSA attention — DONE 2026-12-29**: `transformer/qwen4exp_attn.rs` —
  `Qwen4ExpAttnDims` / `QsaLayerWeights` (`from_raw`: attn_q/k/v/output Q8_0,
  indexer q/k BF16, norms F32; new `dequantize_bf16_ggml` arm) / `QsaState`
  (KV + per-cell raw indexer keys + pooled keys). Math extracted from master:
  lightning score `Σ_h relu(q_h·pooled_p)·1/√idx_dim` in ops.cpp's per-head
  accumulation order; pool key = mean(raw members, sequential adds, ×1/kpool) →
  RMSNorm → RoPE at the **last-member position** (qwen4exp.cpp:1073 "pooling
  happens before norm and rotation"); selection = stable top-`indexer_top_k/kpool`
  pools + always-live tail cells of the incomplete block; additive 0/−inf mask
  (master's dump-row remap is flash-attn compat only — skipped); indexer uses the
  *layer* rope params (`build_rope`, not `build_rope_indexer`). `qwen35_attn.rs`
  refactored: `attention_decode_masked(Option<mask>)`, None path bit-exact
  (guard test). Deviations documented: ggml_top_k tie order vs stable sort
  (boundary ties only); Hadamard KV rotation + V undo skipped (f32 cache =
  identity). 6 tests incl. two-token full step bit-exact vs independent
  reference (exercises tail-only path + pool completion + scoring).
  PITFALLS: `dequant_by_dtype(dtype, raw, n)` — dtype FIRST;
  `attention_decode_masked` asserts cache len == `cache_len·kv_dim` exactly →
  pass the used prefix slice, not the full allocation; Q8_0 blocks are 34 B
  (f16 scale + 32×i8); `GgufDtype` is not `as u32`-castable (use literals or
  `.to_u32()`).
- **4d PLE — DONE 2026-12-29**: `transformer/qwen4exp_ple.rs` — full per-layer
  n-gram embedding injection (layer 1 only; master throws if a PLE layer isn't
  recurrent, :200-204). **Hash resolved** (`set_input` :1700-1770):
  `n_heads = (n_gram−1)·heads_per_ngram = 16` — heads [0,8) hash the bigram,
  [8,16) the trigram (:1748-1762); per n-gram size `mixed = XOR_j ctx[j]·m[j]`
  (u64 wrapping), `row_h = mixed % vocab[h] + offset[h]`; EOS-cut: a missing or
  EOS predecessor turns all deeper context slots into EOS (the token's own EOS
  doesn't cut its own context). Host-side by design — ggml has no int64/xor.
  **Table**: IQ4_NL `[128 × 160_003_584]` = exactly 72 B/row (rows never
  straddle blocks); `gather_ple_rows` dequantizes only the 16 gathered rows per
  token (tier-T seam; the 81.9 GB eager-f32 table never materializes). No
  `per_layer_token_embd.scale` tensor in this file → master's optional scale
  path stays dormant. **Forward** (`build_ple` :1842-1935): `ple_key·emb` /
  `ple_value·emb`; grouped RMSNorm over n_embd per hc stream (weights
  `[n_embd, hc]`, stream-major); per-stream dot scaled 1/√n_embd; **signed-sqrt
  gate** `sigmoid(sgn(s)·√max(|s|,1e-6))` (:1875-1878); gated value broadcast;
  second grouped norm; **dilated depthwise causal conv** K=4, dil=n_gram=3,
  hist=9 from the recurrent row (`out[c,t] = Σ_k w[k,c]·x[c,t−(K−1−k)·dil]`,
  :1893-1896; file `[4×8192] F16`, kernel-fastest `w[k+K·c]`); silu; injection
  `res_hc += gated + conv_out` before the sublayer hc-mix (:589). File inventory:
  ple_key [2048×8192] BF16, ple_value [2048×2048] BF16, norms [8192] F32.
  New `dequantize_f16_ggml` + F16 arm in `dequant_by_dtype`. 7 tests: hand-
  computed hash anchors (incl. EOS-cut), gather ≡ whole-table dequant (bit-exact,
  random IQ4_NL bytes), two-token forward bit-exact vs independent reference
  (exercises the zero-prefix ring alignment), config validation, from_raw
  geometry. PITFALLS: conv ring is **right-aligned** (`off = hist − len`, zero
  prefix at sequence start — the recurrent row stores the tail of `state ⊕ x`);
  RMS association mirrors master's two-op order `(v·scale)·w`, which differs in
  the last ulp from `rmsnorm_per_head`'s fused `v·(scale·w)` — deliberate;
  nested-closure captures of Vecs hit E0507 (use explicit loops); text-only v1
  (image-token substitution at :1717-1720 unimplemented); prefill must seed the
  conv ring + hasher window.
- **4e Assembly** — **4e-i DONE 2026-12-29**: `transformer/qwen4exp_hc.rs`
  (hc_init / hc_mix / hc_combine, §10) + PLE silu corrected to the ggml-exact
  form. **4e-ii DONE 2026-12-29**: `transformer/qwen4exp_model.rs` orchestration
  (§11) + Q6_K arm in `dequant_by_dtype` (dtype seam now covers every dtype in
  the file) + **real GGUF loader** `transformer/qwen4exp_gguf.rs` (§12) —
  probe runs UD-Q2_K_XL end-to-end: finite logits, 30 GDN / 10 attn.
  Remaining: 4e-iii per-sublayer trace comparison vs master (qwen35 pattern) —
  also settles the `qwen35_gdn::silu` ~1-ulp question — then stage-5
  conformance gate.


## 10. Stage 4e-i — hyper-connections + head extraction (2026-12-29, master `qwen4exp.cpp`)

Implemented in `transformer/qwen4exp_hc.rs` (hc_init / hc_mix / hc_combine),
6 tests bit-exact vs independent references. All refs master unless noted.

### 10.1 hc_mix (:423-497) — exact op order

1. `xn = RMSNorm(trunk) ⊙ gamma` — **grouped over one stream** (`n_embd`), the
   same op as PLE's grouped norm (shared `grouped_rmsnorm`). Gamma `[n_embd, hc]`
   ships flat `(8192,) F32`; converter folded each to `1 + w`.
2. Merged projection: `lo_inject = (w_down_inject · xn) / hc` — ONE matmul for
   both outputs, `(8192, 260)` Q8_0 (`create_merged(DOWN_INJECT, DOWN, INJECT, …)`);
   scaled by `1/hc` **before** the split into `lo[256] | inject[4]` (:455-461).
3. `lo = silu(lo)`; `gate = w_up · lo`, up `(256, 8192)` Q8_0.
4. `gated = xn ⊙ sigmoid(gate)` (mul by reciprocal-form sigmoid — NOT division;
   `x·(1/y) ≠ x/y` for arbitrary x, caught by the bit-exact test); streams
   collapsed by **sequential add chain** `((s0+s1)+s2)+s3` then `·(1/hc)`
   (:487-495 non-fused path; fused `ggml_dsv4_hc_pre_gated` is semantically equal).

The separate `w_down`/`w_inject` branch (:463, :490) is **unreachable for this
file** — every layer ships merged `down_inject`; the head ships neither. Only
merged + down-only paths implemented (documented in-module).

### 10.2 hc_combine (:499-537)

`w[c] = 2·sigmoid(inject[c])` ("centres the scatter weights on 1, so a zero
injection is a plain residual add" — exact at inject=0: sigmoid(0)=0.5, ·2=1);
identity comb `res[c·n_embd+d] += block[d]·w[c]`, mul-then-add order mirrored.

### 10.3 Head + cvec

- **Final mixer = output norm** (:650-663): `build_hc_mix(res_hc, hc_head_norm,
  hc_head_down, hc_head_up, nullptr, nullptr)` → down-only branch, inject=None;
  no separate final norm exists. File: `output_hc_norm [8192] F32`,
  `output_hc_down/up (8192/256×…) Q8_0` ✓.
- **Logits**: `output.weight [2048×248320] Q6_K` — **untied** lm_head.
  `token_embd.weight [2048×248320] IQ4_NL` separate (1152 B/row → the PLE
  row-lazy gather path generalizes: `gather_ple_rows(table, rows, 2048)`).
  Vocab 248,320; eos 248046, pad 248044. **Gap**: `dequant_by_dtype` has no
  Q6_K arm — needed for 4e-ii real-model wiring.
- **build_cvec** (:640) = Hadamard/cvec hook (llama-graph.cpp:1841); the file
  declares **zero** cvec/hadamard tensors → identity, skipped in native assembly.

### 10.4 ggml silu/sigmoid formulas — settled from source

- `ggml_silu_f32 = x/(1+expf(−x))` (vec.h:1097-1099; scalar tail and every SIMD
  path of `ggml_vec_silu_f32` agree, vec.cpp:495+). **PLE's conv silu was
  `x·sigmoid(x)` (~1 ulp off) — corrected in this commit.** `qwen4exp_moe`'s
  private silu already matches. `qwen35_gdn::silu` (`x·sigmoid(x)`, pub, used by
  `gated_rmsnorm_silu`) does NOT — alignment deferred to 4e-iii where strata
  traces give empirical confirmation before touching committed anchored code.
- sigmoid = `1/(1+exp(−x))` reciprocal form (vec.h:1546-1548 backward shows the
  same core; pesti's `qwen35_gdn::sigmoid` matches).

### 10.5 Per-layer hc tensor inventory (verified, part 1)

`blk.{il}.hc_{attn,ffn}_norm [8192] F32`, `hc_{attn,ffn}_down_inject [8192×260]
Q8_0`, `hc_{attn,ffn}_up [256×8192] Q8_0` — 6 tensors/layer × 40 layers; no
separate inject/down tensors. hc_lr = 256 everywhere.


## 11. Stage 4e-ii — model orchestration (2026-12-29)

`transformer/qwen4exp_model.rs`: `Qwen4ExpModel` / `Qwen4ExpState` /
`decode_step[_emb]`, composing stages 2–4e-i per master :560-663. 7 tests
(synthetic 3-layer mini-stack [GDN, GDN(+PLE), QSA], n_embd=512, hc=2).

### 11.1 The architectural fact that shapes state

**The hc trunk is per-token, not recurrent**: master rebuilds
`res_hc = hc_init(emb)` from the current token's embedding at graph start
(:570-575) — cross-token memory lives exclusively in the GDN conv/ssm states,
the QSA caches and the PLE ring/hasher. `Qwen4ExpState` therefore holds only
those; no trunk persistence. (`t_h_nextn` for MTP is the post-loop trunk —
exposed as `DecodeOut::trunk_final`, :645-647.)

### 11.2 Step flow (citations in-module)

PLE embedding computed **once per step before the layer loop** (master builds
`ple_emb` up front, :587 — the hasher window must advance exactly once per
token even with several PLE layers). Per layer: `[PLE] → hc_mix(attn) →
GDN|QSA → hc_combine → hc_mix(ffn) → MoE → hc_combine`; then the down-only
head mixer (:650-663) and `output.weight` GEMV. `build_cvec` identity (§10.3).
Traces: optional caller-owned `Vec<LayerTrace>` sink (attn_input / ffn_input /
trunk_after per layer) — the 4e-iii strata-comparison hook.

### 11.3 Dims + dtype seam completion

- `gdn_dims_from_cfg`: `n_qk_heads=ssm.group_count`, `n_v_heads=ssm.time_step_rank`,
  `head_dim=ssm.state_size`, `kernel=ssm_conv_kernel` (§9.3).
- `qsa_dims_from_cfg(cfg, il)`: `kpool = compress_ratios[il]` (per-layer).
- **Q6_K arm** added to `dequant_by_dtype` via the existing `k_blocks` helper
  (`dequantize_q6_k_blocks`, dtype 14, 210-byte/256-elem superblocks) — the
  seam now covers **every dtype present in UD-Q2_K_XL** (IQ4_NL, Q4_K, Q5_K,
  Q6_K, Q8_0, BF16, F32, F16). Test: arm ≡ canonical block dequant, bit-exact.

### 11.4 Tier-T reuse + test synthesis notes

- Token embedding rides the PLE row-gather path (`gather_ple_rows`, 1152 B/row
  at n_embd=2048; rows are block-aligned since n_embd % 32 == 0).
- Clean synthetic IQ4_NL blocks: `d = f16(1.0)` (bytes `00 3C`) + deterministic
  nibbles → every value is a finite `KVALUES_IQ4NL` constant (no NaN flow).
- Synthetic MoE experts use **F32 slabs** — `dequant_expert_slab` already has
  an F32 passthrough arm (`block_size(F32) = Some(1)`); no seam change needed.
- `gemv_colmajor` is infallible (no `Result`) — logits GEMV needs no `?`.


## 12. Stage 4e-ii wiring — real GGUF loader (2026-12-29)

`transformer/qwen4exp_gguf.rs::load_qwen4exp_model(path)` + example
`qwen4exp_load_probe`. Verified on UD-Q2_K_XL: **load 32.7s, RSS 9.6GB,
3 teacher-forced steps finite (argmax 382/220/16, trunk norms 179–226),
~42s/step single-threaded scalar.**

### 12.1 Memory strategy (the constraint that shaped the loader)

Raw tensors total ~27.7GB (part1 16.2 + part2 11.5); jambo has ~17GB
available → **tier-T is never copied**. Each split part is mmaped once and
leaked (`Box::leak`) for `'static` slices; `Qwen4ExpModel<'a>` raw fields are
`Cow<'a, [u8]>` (loader borrows, synthetic tests own — behavior-neutral).
Tier-D dequantizes to owned f32 at load: ~9.6GB RSS measured (dominated by
`output.weight` Q6_K → 2GB and 30× GDN qkvz Q5_K). The leak is harness
lifetime by design; the serving path replaces it with pesti-expert-cache
ownership (§0c). `load_gguf_weights`' eager guard is deliberately bypassed —
this loader materializes ~9GB by design, not 140GB.

### 12.2 Real-file tensor map (gguf-inspect, canonical symlinks)

- **Part 2 = exactly one tensor**: `per_layer_token_embd.weight`
  [128×160,003,584] IQ4_NL (11.52GB) — the PLE table. `parse_gguf_split`
  merges its mini-header into part 1's directory.
- **Roles: 30 GDN / 10 attn** — attention at i%4==3 for 0..39 ({3,7,…,39});
  `ple_layers=[1]` (blk.1, a GDN layer ✓ :200-202 constraint).
- GDN layer tensors: `attn_qkv_gate` [2048×12288] Q5_K (q|k|v|z merged),
  **`ssm_out.weight`** [4096×2048] Q8_0 (the GDN output projection — not
  `attn_output`), `ssm_beta_alpha` [2048×64] Q8_0, `ssm_conv1d` [4×8192] F32,
  `ssm_a`/`ssm_dt.bias` [32] F32, `ssm_norm` [128] F32.
- **`ssm_a` is SSM_A_NOSCAN — already −exp(A_log)** (master :324 names it so;
  :1507 comment `-A_log.exp() * softplus`) → passed through, no negation.
- Attn layer: `attn_q` [2048×8192] Q8_0 (per-head [q256|gate256]),
  `attn_k/v` [2048×512], `attn_output` [4096×2048], norms [256];
  indexer `q_proj` [2048×512] / `k_proj` [2048×128] BF16, norms [128].
- MoE: `ffn_gate/up_exps` [2048×512×256] **IQ3_XXS**, `ffn_down_exps`
  [512×2048×256] **IQ3_S** (down differs!), shared `ffn_{gate,up}_shexp`
  [2048×512] + `ffn_down_shexp` [512×2048] Q5_K (n_ff_shexp=512), router
  `ffn_gate_inp` [2048×256] F32.
- Head: `output_hc_{norm,down,up}` — down is **[8192×256]** (no inject column,
  unlike per-layer [8192×260]) ✓ down-only mixer path.
- Top: `token_embd.weight` / `output.weight` [2048×248320] IQ4_NL / Q6_K.
- blk.40 (MTP): full-attn + experts in **Q4_K** variants — not loaded (§9.6).
- Directory is NOT offset-sorted (converter groups by dtype region) — name
  index, not positional access.

### 12.3 Load-time contracts

Every tensor shape is asserted against config-derived dims (`check()`): GDN
channels/value_dim from `gdn_dims_from_cfg`, QSA qg/kv/idx dims, expert 3D
slabs, hc mixers [hc_dim×(hc_lr+hc)] / [hc_lr×hc_dim], PLE table rows =
Σ head_vocab_sizes + 498 reserved (= 160,003,584 ✓). A config/file mismatch
fails at load with the tensor name, not mid-decode.

### 12.4 Probe numbers (context for 4e-iii)

~42s/step decode is single-threaded scalar (MoE top-8 expert slab dequant +
508M-MAC lm_head GEMV dominate) — fine for trace comparison; rayon chunking
(the int8 GEMV pattern, `9a05d57`) is the obvious speedup if generation
throughput ever matters. The probe's LayerTrace sink (attn_input/ffn_input/
trunk_after per layer) is the 4e-iii comparison hook; master side needs
teacher-forced runs on the same token ids (qwen35 conformance pattern:
top-1 agreement + Pearson r).

## 13. Stage 4e-iii — conformance harness + the IQ4_NL sign bug (2026-12-28)

### 13.1 Harness architecture

Two-phase, separate processes (`examples/qwen4exp_conformance.rs`): the
`llama` phase prefills a fixed token sequence teacher-forced and writes a
`P4ECONF1` artifact (magic + tokens + per-position vocab logits); the `native`
phase replays the same ids through `load_qwen4exp_model` + `decode_step` and
reports top-1 agreement, Pearson r over the full logit vector, and max |Δ|.
Separate processes because `LlamaRunner` leaks allocations (~10GB master side,
~12GB native side would not coexist in jambo's 17GB headroom).

The master side runs a **standalone C++ harness** against a scratch build of
llama.cpp master (`~/.hermes/cache/scratch/llama-cpp-master`, `qwen4exp_ref.cpp`)
rather than the vendored `.deps` copy — the vendored tree lags master and the
gate must compare against master's `qwen4exp.cpp` semantics exactly. Manual
batch setup is required: `llama_batch_get_one` is deprecated and never sets
`batch.logits[i]`, so per-position logits come back empty without an explicit
manual batch (`n_tokens` must be set; `llama_batch_init` only allocates).

### 13.2 Master-side activation access — what works and what doesn't

A post-compute graph dumper (hook in `llama_context::graph_compute`, gated by
`LLAMA_DUMP_ACT`) is **unreliable for intermediates**: the ggml scheduler does
lifetime-based buffer reuse, so a dead tensor's buffer gets overwritten by
later compute. Evidence: the two per-layer `hc_mixed-<il>` records dumped
byte-identical, and `hc_mixed-0`'s content fingerprint-matched
`model.input_embed` rows. Only tensors still live at graph end (logits) dump
validly — verified by `result_output` matching the artifact bit-exactly.

The reliable mechanism is llama.cpp's own **embeddings_layer_inp extraction**:
`llama_set_embeddings_layer_inp(ctx, lid, true)` (+ the QWEN4EXP-specific
`llama_set_embeddings_layer_inp_attn`, `src/llama-ext.h:53`) makes the build
tap `t_layer_inp` and `extract_layer_inputs` copy it to a dedicated buffer
right after compute. With the attn flag the tap is `attn_mix.cur` (= pesti's
`LayerTrace.attn_input`); without it, layer 0's tap is
`hc_stream_mean(hc_init)` = the **raw token embedding** (streams identical).
Verified numerically inert: logits artifact bit-identical with taps enabled.

### 13.3 The bug: KVALUES_IQ4NL lost its signs

First gate run failed (top-1 1/6, mean r=0.208). Bisect via the layer-0 tap
comparison: pesti `attn_input` rel=1.8 vs master at layer 0 — divergence
starts before the first sublayer. Raw-embedding comparison (mean tap) then
showed the signature: **norms equal to 6 decimals, |p|==|m| elementwise, but
39.5% of elements sign-flipped** (60.5% exact + 39.5% negated = 100%).

Root cause: `iq_dequant_tables.rs` is generated from master's
`ggml-common.h` by `~/.hermes/cache/scratch/extract_iq_refs.py`, whose
`parse_table` regex (`\b\d+\b`, no `-?`) dropped the minus signs of the signed
`int8_t kvalues_iq4nl` table — master's first eight entries are negative
(`ggml-common.h:1158`: `-127, -104, ..., -10, 1, 13, ...`). The earlier
"bit-exact vs C harness" verification passed **falsely**: the reference tool's
table had been transcribed from the same corrupted extraction, so both sides
shared the bug. Class audit: `iq3xxs_grid`/`iq3s_grid` are `uint32_t`
magnitudes (signs live in separate bit planes) → unaffected; `ksigns_iq2xs`,
`kmask_iq2xs` unsigned → unaffected. `kvalues_iq4nl` was the only signed
table, but it is shared by `dequantize_iq4_xs` (IQ4_XS nibble decode reuses
the same grid) — both goldens regenerated from the fixed reference.

Fixes: table signs restored (`iq_dequant_tables.rs`), generator regex fixed
(`-?` prefix in `parse_table`), scratch `iq_ref/ref.c` table fixed, goldens
in `iq_dequant.rs` regenerated (sign-bit-only deltas). Post-fix: all six
conformance-token embeddings **bit-exact vs master** (rel=0.0). This also
repairs the PLE table path (`gather_ple_rows` → same kernel), which had been
silently corrupting half its grid values.

Post-fix gate rerun: **top-1 agreement 6/6 (100%), mean Pearson r=0.988
(min 0.977), max |Δlogit|=2.64 — GATE PASS.** The per-layer tap comparison
confirms the bisect closed: L0 `attn_input` cosine went from −0.35 to
0.99992, with residual rel drifting 1.2e-2 (L0) → 7.4e-2 (L39) — consistent
with master's BF16 `act_type` intermediates vs pesti's all-F32 path; the
drift is benign at logit level (top-1 unaffected on all six positions).

### 13.4 Methodology lessons

- Reference tables/algorithms must be extracted from master's source text,
  never transcribed from the implementation under test — self-consistent
  comparisons pass falsely.
- Equal norms + elementwise |Δ|=0 on ~40% with sign flips ⇒ table/grid sign
  corruption, not layout or dequant-order bugs.
- Scheduler buffer reuse makes post-hoc intermediate dumps garbage; use the
  ctx's own extraction taps (copied at compute time) for master-side truth.

## 14. Stage 5 — production gate PASS, and the r-floor is master's Q8_0 kernel (2026-12-28)

### 14.1 The question

Stage 4e-iii passed top-1 6/6 but mean logit r=0.988 — under the §7 gate's
r≥0.99 bar. Per-layer tap comparison showed a diffuse ~3e-3 relative deviation
per layer (median rel-elem 3.3e-3 at L0, growing to 7.4e-2 by L39, cos ≥0.9999
everywhere). Candidate explanations: pesti formula bug vs master kernel
precision. Decisive test needed before judging the gate.

### 14.2 Independent F32 recompute (`scripts/recompute_qwen4exp_l0.py`)

Recomputed L0 `attn_input` (= `hc_mix` output; master tap with attn flag on)
for conformance token 0 from raw GGUF bytes — **not** using pesti code:

- Header/KV parse in pure Python (GGUF v3; tensor-info layout: name(u64 len),
  n_dims u32, shape u64×n_dims, dtype u32, offset u64 — variable-width shapes
  broke the first two attempts; validated against gguf-inspect offsets).
- `blk.0.hc_attn_norm.weight` F32 [8192], `hc_attn_down_inject.weight` Q8_0
  [8192×260], `hc_attn_up.weight` Q8_0 [256×8192] — own Q8_0 dequant
  (34B blocks along ne[0]: fp16 d + 32×int8).
- Semantics mirrored from master source: grouped RMSNorm over n_embd per
  stream with GGUF eps (`qwen4exp.attention.layer_norm_rms_epsilon` =
  9.9999997e-07, read by both sides — pesti's `kv_f32` tries the `qwen4exp.`
  prefix first, qwen4exp_native.rs:118), × gamma (stream-major slices), merged
  down_inject matmul ×1/hc, split lo|inject, ggml-exact silu `x/(1+exp(−x))`,
  up matmul → gate, sequential c-ascending gated mean ×1/hc
  (qwen4exp.cpp:439-495; fused kernel ops.cpp:11759 read in full — pure F32
  `1/(1+expf(−g))`, ulp-level).

**Result (L0 pos 0, ‖master‖=21.9):**

| pair | rel | cos |
|---|---|---|
| py vs pesti | **3.96e-07** | 0.99999994 |
| py vs master | **1.24e-02** | 0.99992299 |
| pesti vs master | 1.24e-02 | 0.99992299 |

pesti matches the independent clean-F32 evaluation to ulp level; master
deviates by exactly the pesti-vs-master gap. **The drift is master-side.**

### 14.3 Mechanism

The hc_mix chain's only e-3-capable kernel is the Q8_0 matmul path
(`build_lora_mm` → ggml-cpu mul_mat dispatch, ggml-cpu.c:1361 + repack.cpp's
`ggml_quantize_mat_t<·, Q8_0>`); rms_norm/silu/fused-mean are F32 ulp-level
(fused kernel read in full). Consistent with activation quantization or
reduced-precision internal accumulation in the Q8_0 integer path — exact
sub-mechanism not pinned (UNVERIFIED detail), but irrelevant to the verdict:
pesti's pure-F32 evaluation is the clean reference, master's quantized kernel
sets a ~1e-2/layer noise floor that random-walks to ~7e-2 by L39 (√40 growth ✓).

This also explains the qwen35 precedent (r≥0.9987): Qwen3.5's native path ran
Q4_K/Q6_K weights (dequantize-F32 kernels, ulp-level), while qwen4exp's hc
mixers are Q8_0.

### 14.4 Gate result — PASS, no criteria change needed

48-position teacher-forced replay (fixed prompt tokenized by the model vocab,
ids in the artifact; pesti side stays tokenizer-free). Native 1979s, trace
94.4MB (`qwen4exp_conformance <gguf> native <artifact>`):

| metric | value | bar | verdict |
|---|---|---|---|
| top-1 agreement | **46/48 = 95.8%** | ≥95% | PASS |
| mean logit r | **0.992216** | ≥0.99 | PASS |
| min r | 0.953647 | — | — |
| max \|Δlogit\| | 3.6159 | — | — |

The two divergences (pos 10 tok 60277: native 220 vs llama 3983, r=0.9921;
pos 17 tok 310: native 17008 vs llama 1817, r=0.9927) both sit at r≈0.992 —
near-tie top-2 logits flipped by master's ~1e-2 kernel noise (§14.3), not
systematic error. The smoke test's mean r=0.988 was an unlucky 6-token sample;
over 48 positions the mean clears 0.99 without touching the criteria.

**Stage 5 gate: PASS.** Qwen4-35B-A3B native conformance complete: config,
MoE FFN, GDN, QSA+lightning indexer, PLE, hc modules, 40-layer assembly, and
the production-grade numerical gate all land against the llama.cpp master
reference.

## 15. Strata-level trace comparison — full 40×48 profile (2026-12-28)

### 15.1 Surface and method

`attn_input` is the only surface both sides expose: master's P4E_TAP_ATTN tap
(= attn-mix input, validated == pesti `LayerTrace.attn_input` at L0) vs pesti's
per-layer trace. `ffn_input`/`trunk_after` have no master-side counterpart
taps. Full matrix: 40 layers × 48 positions, cosine + relative L2 per cell
(`scripts/strata_compare.py`, artifacts from the §14.4 gate run).

### 15.2 Per-layer profile (mean over 48 positions)

- L0 mean rel **1.36e-2** — exactly the §14.2 master noise floor; growth is
  smooth (median **1.078×/layer**), **no jump layers** (>2.5× median: none) →
  no module-specific pesti pathology anywhere in the stack.
- QSA layers drift *less* than GDN on average (mean rel 8.94e-2 vs 1.03e-1);
  PLE layer (L1) clean at 1.70e-2 → attention/PLE paths are not the source.
- L39 mean rel 1.20e-1; L0→L39 ratio 8.8× vs √40=6.3× — mildly super-diffusive,
  consistent with per-layer noise injection plus recurrent-state carry.

### 15.3 Position dynamics

- corr(pos, mean rel) = 0.227; thirds 0.073 / 0.117 / 0.101 — plateau, not runaway.
- **p0 pristine at every layer** (cos ≥0.9998): kernel noise alone does not
  amplify without context accumulation.
- **p25 (tok 264) is the worst position**: mean rel 0.346; per-layer cos clean
  ≤L11 (≥0.9988), gradual decay L12–17, collapse L18–24 (trough **0.643 at
  L24**), partial recovery to 0.939 at L39. Not a metric artifact: norms
  comparable (‖master‖=19.2, ‖pesti‖=18.8, median rank), max|Δ|=2.0 vs typical
  0.03. p25 is also the gate's min-r logit position (r=0.9536) — yet top-1
  MATCHes: the diverged subspace is largely orthogonal to what lm_head reads,
  and downstream layers partially recover.
- Hypothesis (UNVERIFIED): MoE expert-routing / near-tie gate flips for this
  token under master's ~1e-2 kernel noise — the gradual multi-layer onset
  spread across GDN *and* QSA alike argues against any single-module bug.
  Confirmation path if ever needed: per-layer expert-selection dumps on both
  sides + two-phase rerun (~40 min). Deferred: verdict-invariant.

### 15.4 Verdict

Strata comparison confirms §14 end-to-end: drift = master's quantized-kernel
noise floor, chaotically amplified through recurrent state at sensitive
positions; pesti shows no module-level pathology (no jumps, QSA/PLE clean, L0
at the independent-recompute floor). The §14.4 gate PASS stands as the
conformance verdict for Qwen4-35B-A3B native.

## 16. Stage 6a — baseline profile + rayon expert parallelization (2026-12-28)

### 16.1 Baseline profile (release, jambo i7-12700K, Qwen4Exp 35B-A3B q2-k-xl tiered)

- **Debug → release**: 6-position artifact native phase 41s/step (debug) →
  4.1–5.5s/step (release; 24.5–32.7s for 6 positions depending on page-cache
  state). Logits identical across build profiles (report values + trace md5
  stable) → no UB/fast-math divergence between debug and release.
- **`time` breakdown**: user+sys ≈ 0.9 cores of 20 → the decode path is
  effectively single-threaded. Grep-verified: zero rayon in
  `qwen4exp_{moe,model,hc,gdn,attn}` (the +3.7% int8-GEMV commit 9a05d57
  touched a different kernel path).
- **Cost model per token**: 40 layers × top-8 experts × 3 slabs (gate/up/down)
  × ~1M elements ≈ **960M dequantized elements + 960M MACs**, each slab a fresh
  `Vec<f32>` (4MB) allocation, all in one sequential loop (`qwen4exp_moe.rs`
  expert loop). At scalar IQ3_XXS/IQ3_S/IQ4_XS dequant rates this alone
  accounts for most of the step time.
- **Tooling notes**: `perf` unavailable on jambo (PMU blocked; even software
  events fail to open), gdb attach blocked (yama `ptrace_scope=1`, debugger
  must be parent). Attribution done via timing model + ablation, not sampling.

### 16.2 Stage 6a — rayon expert parallelization (landed)

- `moe_ffn_forward`: `par_iter` over the top-k experts; each task does
  gate/up/down dequant + both GEMVs + SwiGLU independently. The weighted
  accumulation stays **sequential in slot order**, so fp add order — and
  therefore results — are bit-identical to the serial loop by construction.
- **Verification**: lib tests 7/7 green (`to_bits` vs independent reference
  implementations); trace md5 exact match vs pre-change baseline (`def30f07…`);
  report values identical (top-1 6/6, r=0.988150).
- **Result**: native 24.5s → 11.7s on the 6-position replay = **2.1×**;
  average cores 0.9 → 2.3. Speedup algebra puts MoE at ≈60% of serial decode
  time (estimate; non-MoE ≈40%).
- Pre-existing unrelated flake: `softmask::tests::bench_segmented_vs_masked_causal`
  (timing-sensitive bench; passes in isolation, fails under full-suite parallel
  CPU contention; source unmodified at HEAD). Regression scope otherwise
  284/285.

### 16.3 Next — stage 6b candidates (priority order)

1. **Phase timers in `decode_step`** (env-gated): attribute the remaining
   ~1.95s/step across GDN vs QSA vs hc_mix vs router/shared-expert. Measure
   before optimizing.
2. **Parallelize what attribution implicates**: hc `gemv_colmajor`, shared
   expert, QSA decode attention are all serial today; GDN state recurrence is
   inherently sequential per position but its projections are not.
3. **Dequantized expert cache** (strata technique #4 lite, §7): LRU keyed
   `(layer, expert, matrix)` with a memory budget; composes with 6a (cache
   miss → parallel dequant). Strata evidence: hot-expert reuse is high, so
   this removes repeated dequant work across tokens rather than just spreading
   it.
4. **Finer rayon splitting** if MoE still dominates after non-MoE work: 8
   tasks cap parallelism at 8-way; per-slab tasks or shared-expert overlap
   would use more of the 20 threads.

### 16.4 Phase attribution — first measurement (stage 6b tooling)

`PESTI_Q4_PHASE_TIMING=1` gates per-phase wall accumulators in
`decode_step_emb` (13 slots; `phase_timing::report()`); the conformance
example prints them after the native phase. Disabled overhead: one relaxed
atomic load per site. Trace collection is not timed (production serves
without traces).

6-position replay, release, jambo (run-to-run wall variance ±15% — page
cache/thermal; phase shares stable within a run):

| Phase | s/step | Share |
|---|---|---|
| moe | 0.95–1.19 | ~54% |
| gdn | 0.46 | ~22–26% |
| out_gemv | 0.218 → 0.028 (post-16.5) | 10% → 1.6% |
| qsa | 0.124 | ~6% |
| hc_mix attn+ffn | 0.142 | ~7% |
| ple gather+fwd | 0.045 | ~2% |
| emb / hc_init / combs / head | <0.005 | ~0% |

Phase sums ≈ wall (trace push negligible). Findings:

- **MoE remains #1 after 6a rayon**: only ~2× of the possible 8× (8 expert
  tasks; ~3.8 GB/token of f32 dequant writes + per-slab 4MB Vec allocs) →
  memory/allocation-bound, not task-count-bound. Finer rayon splitting will
  not help much; the levers are a dequant cache (removes repeated work) and/or
  scratch-buffer reuse. **Caveat**: cache benefit scales with sequence length
  — the 6-position artifact understates hot-expert reuse; evaluate on longer
  runs (48-position gate artifact or synthetic generation).
- **GDN is #2 (~26%)**: ~93ms/layer/step across recurrent layers for small
  projections + recurrence — needs sub-phase attribution inside
  `gdn_layer_forward` before optimizing.
- **out_gemv matched the cost model** (311M MAC serial ≈ 0.22s/step) and was
  the easiest win → 16.5.

### 16.5 Stage 6b-i — rayon output GEMV (landed)

- `gemv_colmajor_par` (qwen4exp_moe.rs): vocab-sized output GEMV rows spread
  across the rayon pool; each row's dot keeps the serial order (stable
  `Iterator::sum` does not reassociate fp reductions) → bit-identical by
  construction. Unit test asserts `to_bits` equality vs serial on deterministic
  input.
- `decode_step_emb` logits use the par variant; expert GEMVs stay serial
  inside their (already parallel) expert tasks — no nested oversubscription.
- **Result**: out_gemv 0.218 → 0.028 s/step (**7.8×**); trace md5 exact match
  vs pre-change baseline (`def30f07…`); report values identical; qwen4exp lib
  tests 40/40 green.

### 16.6 Stage 6b-ii — GDN sub-phase attribution + parallel projections (landed)

- Four sub-timers added to `phase_timing` inside `gdn_layer_forward`
  (`gdn_qkvz` / `gdn_ba` / `gdn_decode` / `gdn_out`); sub-phase sums match the
  GDN total exactly (accounting clean).
- **Serial baseline** (shares stable across runs): qkvz **73%**, out **23%**,
  decode (delta-rule recurrence) 3.6%, beta/alpha 0.5% → the two projection
  GEMVs are 96% of GDN; the recurrence is negligible and stays serial
  (inherently sequential per position).
- **Fix**: `gemv_colmajor_par` for qkvz (2048×12288) and out (4096×2048) —
  same bit-identity guarantee as §16.5 (row-independent, serial-order dots).
- **Result**: gdn 0.848 → 0.111 s/step (**7.6×**; qkvz 11.2×, out 9.8×);
  trace md5 exact match; qwen4exp tests 40/40 green. Best native wall yet:
  **8.2s** for the 6-position replay (vs 24.5–32.7s serial baseline). MoE is
  now ~69% of decode wall — the dequant cache (§16.3 item 3) is the remaining
  big lever.

### 16.7 Stage 6b-iii — budgeted expert-slab cache (strata technique #4 lite)

**Design.** `ExpertSlabCache` (qwen4exp_moe.rs): LRU over dequantized expert
slabs keyed `(layer, expert, matrix∈{gate,up,down})`, values `Arc<Vec<f32>>`.
Budget via `PESTI_Q4_EXPERT_CACHE_MB` at load (absent/0 → no cache; zero
behavior change). Mutex held only for map ops — dequantization runs outside
the lock; concurrent same-key misses dedup to the first inserter. Slabs larger
than the whole budget are returned uncached (no thrash). Cached bytes are
exactly `dequant_expert_slab` output → **bit-identical by construction**;
wired through `MoeFfnWeights::{il, cache}` so the rayon expert loop is
unchanged structurally. Unit tests: LRU eviction order + oversize no-cache.

**Why a cache and not finer parallelism.** §16.4 showed MoE gets only ~2× of
the possible 8× from rayon — memory/allocation-bound (~3.8 GB/token of f32
dequant writes + per-slab 4MB Vecs). Full materialization is impossible
(10,240 expert triples × 12MB ≈ 123GB); a budgeted cache converts repeated
per-token dequant work into resident memory for the hot set. Strata's
sampled-CLOCK admission is the heavier version; exact LRU via BTreeMap is
v1 (O(log n) ops, predictable).

**Evaluation protocol.** The 6-position artifact understates expert reuse
(§16.4 caveat), so A/B runs use the 48+ position `qwen4exp_conf64.bin`
artifact: Run A = cache off (new binary; its trace must also match the old
binary's trace md5 `39b45b1d…` — code-path equivalence check), Run B = cache
on at 2048MB. Gates: trace byte-identical between runs; moe s/step delta and
hit rate reported from cache stats (hits/misses/evictions/resident).

**Result — measured net loss; mechanism kept dormant, pivot to §16.8.**
48-position conf64 artifact (vocab 248320), release, quiet machine (~65s/run):

| Run | Cache | moe s/step | hits / misses / evictions | Trace |
|---|---|---|---|---|
| A | off | **0.884** | — | `39b45b1d…` (= old binary ✓) |
| B | 2048MB | 0.954 (+8%) | **0** / 46,080 / 45,568 | identical ✓ |
| C | 5120MB | 1.060 (+20%) | 18,021 (39%) / 28,059 / 26,779 | identical ✓ |

Bit-identity held in every configuration (traces byte-identical; report values
unchanged: 46/48, mean r=0.992216). Two findings:

1. **Capacity structure**: one token touches 960 slabs ≈ 3.84GB of distinct
   slab data — a 2GB budget is smaller than a single token's working set, so
   LRU guarantees ~0% hits regardless of routing concentration (run B). At
   5GB (> working set) reuse becomes measurable: **39% hit rate** — the
   router does concentrate, but not enough to pay for the machinery.
2. **Eviction churn dominates**: ~558 slab frees/step, each a glibc
   mmap/munmap cycle over 4MB → ~1M page faults/step plus `mmap_lock`
   serialization across the rayon pool. This is very likely the real "memory-
   bound" effect behind §16.4's ~2×-of-8× rayon efficiency: fault handling
   neither parallelizes nor scales. Hit savings (39% of dequant) < eviction +
   scattered-Arc-read + lock overhead at every budget tested.

**Pivot (§16.8)**: thread-local scratch slabs — map each worker's slab pages
once, reuse across tasks and steps → zero alloc, zero page faults, zero
mmap_lock traffic after warmup. Attacks the same bottleneck without RAM cost
or eviction machinery. The cache stays in-tree, env-gated off by default
(zero cost when disabled); an arena-backed redesign (pool-recycled slabs +
cache admission) is the only variant worth revisiting if MoE dominates again.

### 16.8 Stage 6b-iii follow-up — allocator tuning tested; MoE floor analysis

- **Allocator-tunable test**: `GLIBC_TUNABLES=glibc.malloc.mmap_threshold=8388608`
  (force 4MB slabs onto the heap, eliminating per-slab mmap/munmap): moe
  1.035 s/step vs Run A baseline 0.884 — **no improvement** (within the ±15%
  run-variance band; possibly slight heap-fragmentation regression). Trace
  identical. glibc's dynamic threshold likely already self-adjusted after the
  first frees, so per-slab mmap churn was not the dominant cost. Allocator
  tuning is not a lever here.
- **Thread-local scratch slabs** (zero-alloc-after-warmup) remain untested:
  they require refactoring the dequant kernels to a write-into-slice API
  (~6 kernels, cross-crate); with the tunable result, expected benefit is
  now uncertain. Not worth the blast radius on current evidence.
- **Cost model for the remaining MoE floor (~0.9 s/step)**: ~960M IQ element
  decodes/step (960 slabs × ~1M elems) at ~7–8ns/element effective under 8-way
  parallelism ≈ 7s serial-equivalent → **IQ dequant compute dominates**, not
  allocation or bandwidth. rayon granularity is per-layer (8 tasks on a
  20-thread pool → 12 idle during each layer's MoE); cross-layer parallelism
  is blocked by the sequential trunk dependency.
- **Candidates if MoE matters again** (all kernel-level, none cheap):
  1. faster IQ3_XXS/IQ3_S decode kernels (LUT/SIMD — microbench ns/element
     first),
  2. write-into-slice dequant API + thread_local scratch (eliminates alloc),
  3. arena-backed cache redesign (§16.7).
