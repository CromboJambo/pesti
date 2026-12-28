# Strata speed techniques for MoE/hybrid GGUF inference — survey & porting map to pesti

Source: shallow clone of github.com/Niko1221/Strata HEAD at `/home/crombo/.hermes/cache/scratch/strata-src`.
All file:line references are to that tree. Claims are tagged **[measured]** (numbers in strata docs/bench reports),
**[architectural]** (code structure implies the benefit, not benchmarked here), or **[speculative]**.

Target context for pesti: CPU + single/dual consumer GPU (jambo: 2 mismatched cards), MoE/hybrid GGUF models
(Qwen4-family 35B-A3B-like: hybrid GDN/linear-attention trunk + routed experts, MTP sidecar possible).

---

## Ranked techniques

### 1. Two-priority NVMe/RAM expert streaming with gate/up–down split waits and 512 KiB chunked speculative prefetch
**Evidence:**
- `engine/src/inkling2/ink_cold_store.hpp:53-55` — "Bounded LRU + 2-Priority Late-Binding Chunked O_DIRECT ColdStore"; `open()` takes a custom allocator so the ring can be a `cudaHostAlloc` pinned DMA ring (`:76,152-166`).
- `engine/src/inkling2/ink_cold_store.hpp:284-345` — `demand_begin()`: resident hit → zero I/O; in-flight prefetch is *promoted* to demand without duplicate I/O (`:307-308`); miss evicts LRU among unpinned, non-I/O-active slots (`:471-483`) and enqueues a split read.
- `engine/src/inkling2/ink_cold_store.hpp:362-372` — `wait_gate_up()` / `wait_down()`: CPU/GPU compute of gate+up starts while the `down` projection's NVMe read is still in flight. This is the key latency-hiding trick for expert FFN.
- `engine/src/inkling2/ink_cold_store.hpp:381-397` — `prefetch_hint()` enqueues late-binding 512 KiB-chunked speculative prefetch for a *future* layer; `engine/include/strata/core/ssd_stream_scheduler.hpp:42-44` (`kPrefetchChunkBytes = 512 KiB`), `:7` ("q_demand whole-expert preempts 512 KiB chunked q_prefetch"), `:340` `promote_to_demand`, `:595` cancellation checked at every chunk boundary.
- `engine/src/inkling2/ink_cold_store.hpp:495-500` — speculative in-flight prefetches capped at `n_slots_/4` so demand always has headroom; `:423-440` background idle preloader (500 ms quiet-time, priority order, never evicts active decode experts); `:399-416` `insert_from_copyback` — full-duplex D2H copyback inserts a VRAM-evicted expert straight into the cold ring.
- Prefill-side planner: `engine/include/strata/core/moe_wave_plan.hpp:5-17` — layer-major NVMe wave plan with prompt-end recency weights `w_pe(e)=Σ 2^{-(T-1-t)/128}`; each distinct miss read at most once; hottest misses land in the final wave so they're resident when decode starts.

**Problem vs llama.cpp:** llama.cpp's offload is a static per-tensor split (`--n-gpu-layers`, `--override-tensor`); there is no per-token expert residency management, no prefetch pipelining, and CPU-computed experts block the GPU. Strata turns "model doesn't fit" from a throughput cliff into a pipelined streaming problem.

**Pesti mapping:** This is almost exactly what `crates/pesti-expert-cache` sketches (three tiers, `DoorbellProtocol`, `PrefetchHandle`) but pesti's crate has no production caller and (per its STATUS comment) lacks: the 2-priority demand/prefetch queue with chunk-boundary cancellation, the gate/up vs down split waits, prefetch→demand promotion, copyback insertion, and the idle preloader. **Port:** implement `TwoPriorityExpertScheduler` semantics in pesti-expert-cache's SSD tier; wire it into pesti-runner's MoE FFN (currently materializes all experts). The wave planner maps to pesti's prefill path as a new module.

---

### 2. Zero-sync CUDA-graph doorbell: GPU↔CPU expert overlap inside a captured decode graph
**Evidence:**
- `engine/src/inkling2/hybrid_doorbell.h:7-18` — architecture comment: device kernel `k_doorbell_plan_and_ring` runs *inside* the captured CUDA decode graph with zero host `cudaStreamSynchronize` per layer; stamps resident VRAM experts, records misses as promotion candidates, writes missed expert IDs + MoE input vector `x` into per-NUMA-node mapped host structs.
- `engine/src/inkling2/hybrid_doorbell.h:37-50` — `InkDoorbell` cache-line-aligned mapped struct (ring seq, ack, layer, top-k expert ids, `x[2304]`, `y[8][2304]`).
- `engine/src/inkling2/hybrid_doorbell.cu:230` `k_doorbell_plan_and_ring`, `:303` `k_doorbell_wait_and_collect` (scatters CPU outputs back with non-cached `__ldcv` loads, `:333`), `:337` `k_decay_counts`, `:342/368` `k_promote_commit`/`k_promote_plan` — decayed-use frequency promotion of hot cold-experts via a low-occupancy background copy stream (`hybrid_doorbell.h:125-129`: decay=0.97, promote_per_tok=12 defaults).
- `engine/src/inkling2/cuda/ink_runner.cuh:1320` — tier policy: "CPU Doorbell (M=1) + Ping-Pong DMA Streaming (M>=2)": single-token decode uses the doorbell; batched windows stream weights by ping-pong DMA instead.
- NUMA-aware CPU expert pool: `hybrid_doorbell.h:12-14,75-83` — AVX-512/AVX2 workers spin on their local node's doorbell, `MPOL_BIND` + first-touch node-local expert memory.

**Problem vs llama.cpp:** llama.cpp has no CPU/GPU MoE overlap at all (CPU layers run strictly between GPU layers). Strata computes cold experts on CPU *concurrently* with GPU attention/dense work for the same token, coordinated by mapped memory inside the graph — no sync points, so the CUDA graph stays valid and launch overhead is one graph launch per token.

**Pesti mapping:** `crates/pesti-expert-cache/src/doorbell.rs` (`DoorbellProtocol`, `DoorbellState`) is the direct counterpart — port the *in-graph* coordination: mapped host mailbox structs, ring/ack sequence protocol, and the rule that the wait kernel lives inside the captured graph. Pair with technique #3 (graph capture) in pesti-runner's plan.rs. NUMA pinning is a cheap add for dual-socket; skip on jambo unless it has 2 nodes.

---

### 3. Per-token whole-pass CUDA graph capture with pointer-stable buffers and graph-key invalidation
**Evidence:**
- `engine/src/inkling2/cuda/ink_runner.cuh:7390-7425` — decode step: if `M==1`, no image step, hybrid not eager, KV not elastic-eager → capture the entire 48-visit forward into a `cudaGraphExec_t` once (keyed by `{M, taps, kv_dtype}`), replay with `cudaGraphLaunch`; on any capture/launch failure it permanently falls back to eager (`:7410-7425`).
- `engine/src/hy4flash_gguf/forward.cu:3305-3346` — hy4flash keeps separate graph families: per-window attention graphs, a `token_graph`, `window_graph[9][4]`, and `verify_graphs[(kMaxK+1)*2]` for speculative verify widths; each invalidated when captured addresses/shapes change (`invalidate_window_graphs`, address/shape comparison at `:5380-5400`).
- `engine/src/hy4flash_gguf/forward.cu:909-911` — `STRATA_HY4_FLASH_GRAPHS=0` escape hatch "for telling what it is worth".
- Pointer stability is engineered, not accidental: `engine/src/inkling2/ink_elastic_sec4.hpp:5-16` — experts live in a CUDA VMM range whose base never moves so all graphs stay valid; `forward.cu:1881-1976` — "Allocate ALL descriptors/index storage before any graph can wait", "Never defer multi-GiB host registration into a decode step or graph capture".
- `engine/src/hy4flash_gguf/forward.cu:5317,5419,6004,6603,6756` — token path capture/replay and verify-graph launch sites.

**Problem vs llama.cpp:** llama.cpp captures CUDA graphs only for small batch shapes in some backends and re-captures on shape change; per-layer kernel-launch overhead dominates decode on consumer cards with 40+ layers. Strata's whole-pass graph + stable addresses = one launch per token regardless of layer count, and the invalidation logic (address/shape keys) is what makes it safe with a growing KV cache and swapping experts.

**Pesti mapping:** `crates/pesti-runner/src/plan.rs` already has `ExecutionPlan`/`CaptureContext`/`PointerBindings`/`CapturedPlan` "inspired by Strata's per-layer CUDA graph capture" but only a CPU impl (CUDA graphs feature-gated TODO). Port: (a) finish the CUDA-graph backend of plan.rs using strata's graph-key + address-validation invalidation pattern; (b) adopt the "capture whole decode pass for M==1, fall back to eager permanently on failure" policy; (c) require pointer-stable arenas (VMM or pre-allocated) as an invariant — this is the enabling constraint pesti must respect.

---

### 4. Learned/online expert heat profiles driving VRAM residency (three variants, all online)
**Evidence:**
- hy4flash: `engine/include/strata/hy4flash_gguf/expert_heat.hpp:11-49` — `ExpertHeat`: exact online counts per (layer,expert), lazily halved every 100 tokens (`decay_tokens=100`); admission via sampled CLOCK victim (`victim()`, 32-sample window) that only admits if incoming score beats the least-frequent resident; used at `forward.cu:1336` (`heat.observe` including CPU-selected misses), `:1359` (`heat.victim`), `:2243-2250` (hot cache ON by default, "decode_admission_only").
- inkling2: `engine/src/inkling2/ink_elastic_sec4.hpp:36-115` — `InkExpertHeatTracker`: 32-token half-life EMA (`kDecayPerToken=0.97857`), prior seeded from the pack's static load order (`prior_[key]=1-0.65*frac`), residency score blends prior with measured rate as confidence ramps over 128 tokens; `record_step` ignores prefill chunks (batch≥16); device-side decayed counts feed back via `set_recent`.
- Persistence: `engine/src/core/expert_cache.cpp:246-275` `rank_learned_profile` sorts (resident, heat desc, prior rank) and `write_expert_profile` (`:277+`) saves a "STRP" ranked-pairs file; `engine/src/program/generate.cpp:21431-21436` — serve loop periodically saves the learned profile; `terminal/serve/expert_heat.py:22-36` parses that file for the web UI (ranks only, no live residency).
- Load-time use: `engine/src/nemochonk/pack/nemochonk_tier_store.cu:421-536` — a saved learned profile is loaded and used to *rebalance tiers at startup* (sort by `learned_rank`, then `decayed_heat`, then static prior); `:1865` `save_learned_profile`.

**Problem vs llama.cpp:** none — llama.cpp has no adaptive expert cache. Strata's twist is the *persistence loop*: an offline-learned prior (from a calibration run or another session) seeds residency, online heat refines it within ~128 tokens, and the ranked profile is saved so the next start begins warm.

**Pesti mapping:** `crates/pesti-expert-cache/src/heat_map.rs` (`RoutingHeatMap`, `HeatUpdateStrategy`) is the counterpart. Port: (a) the lazy-halving decay (cheaper than per-token EMA over all keys); (b) sampled-victim admission (32 samples beats scanning all slots); (c) prior+measured blend with confidence ramp — this is what makes a cold start fast; (d) STRP-style profile save/load so pesti can ship/learn per-model profiles. Note pesti's heat map should feed the *cache admission* decisions of technique #1, closing the loop strata closed between `ExpertHeat` and the tier store.

---

### 5. KV cache quantization (int8 / fp8 / K8V8 / K8V4) with paged allocation
**Evidence:**
- `engine/src/inkling2/ink_batch.h:17-36` — `KvDtype::{FP16, FP8_E4M3, K8V8, K8V4}`; K8V8 = symmetric INT8 K+V with per-64 FP16 scales (16.5 KiB/tok), K8V4 = INT8 K + 4-bit asymmetric V (12.75 KiB/tok); "64 slots fit in 16-32 GB GPU"; 64-token pages for on-demand SWA/global KV allocation (`:14`).
- `docs/QWEN4_35B.md` §5 — Qwen4-35B-A3B KV formats `fp16|int8|fp8|k8v4|q4_0`; measured KL vs fp16-KV on UD-Q4_K_XL/RTX A6000: int8 0.0070, fp8 0.0080, k8v4 0.0101, q4_0 0.0113; needle found in every format; **int8 prompt processing fastest (3,604 vs 2,841 tok/s at 32K), decode same within noise**; recommended default int8. **[measured]**
- Only full-attention layers carry KV in the hybrid models (10 of 40 layers for Qwen4-35B: 20,480 B/tok fp16 → 0.62 GiB at 32K), so quantization matters most for long context on small cards.
- `docs/KV_PREFETCH.md` — overlapping streamed KV uploads with prefill compute on a second stream: prefill −5.3% wall at 32K, −4.1% at 64K **[measured]** (historical build, not pure upstream).

**Problem vs llama.cpp:** llama.cpp has F16/Q8_0 KV (`--cache-type-k/v`) but no paged on-demand allocation for hybrid SWA models and no per-64-scale int8/4-bit V schemes tuned for consumer VRAM budgets.

**Pesti mapping:** `crates/pesti-runner/src/transformer/kv_cache.rs` is plain `Vec<f32>` per layer — the biggest gap relative to strata for long-context consumer runs. Port: int8 KV with per-64 scales first (best measured quality/speed point), paged 64-token pages, and make KV dtype part of the graph key (strata does: `GraphKey{M,taps,kv_dtype}`).

---

### 6. Speculative decoding with an adaptive draft controller + GPU-side verify
**Evidence:**
- `engine/src/spec/controller.cpp:16-60` — cost model `dense + cpu + sync + draft`; per-position acceptance priors (MTP 0.86/draft from measurement; lookup by match-length buckets `{0.35,0.6,0.8,0.92}` from offline replay) *then learned per session* via `observe()` — the controller chooses K and drafter (lookup vs MTP) from measured acceptance, not a fixed flag.
- `engine/src/hy4flash_gguf/mtp.cu` — MTP draft block runs on GPU (draft embedding kernels etc.); `docs/QWEN4_35B.md` §5: Qwen4-35B's MTP sidecar layout is *not yet supported* by the runtime, but `--spec 2` lookup drafting gives 2-5 drafts/check accepted **[measured on 3x V100]**.
- `engine/src/hy4flash_gguf/gpu_sampler.cu:278` — `accept_prefix_k` verifies draft prefixes on GPU; the sampler itself is fused: parallel double-scan top-p avoids a single-thread vocab walk (`:69-71`), unsorted block-stats select (`:90,156`).
- `engine/src/inkling2/ink_serve.h:586-596,1040,1205-1268` — "gov" adaptive speculation at serve level: calibrates plain-step vs spec-step cost (EMA), skips drafting when it doesn't pay (`draft_plain_now`), batched dspark spec steps for multi-slot.
- `docs/HOW_IT_WORKS.md` — MTP drafts up to 3 tokens, one verify pass yields 2.4-3.2 tokens/pass avg; prompt-lookup drafts up to 5 where measured acceptance pays (code edits 6-11% faster) **[measured, marketing doc]**.

**Problem vs llama.cpp:** llama.cpp has basic `--draft` with fixed K and no acceptance learning; no MTP-head support for these hybrid models; sampling runs on CPU after a D2H logits copy. Strata keeps verify+sample on device and *learns* when speculation pays.

**Pesti mapping:** pesti's `spec_conformance.rs` explicitly says speculative decoding is NOT implemented (aspirational specs). New work: (a) port the controller's cost-model + learned acceptance approach (small, high value — it prevents speculation from *hurting* on mismatched hardware); (b) lookup/prompt-lookup drafting first (no extra weights, works with Qwen4 GGUFs today); (c) GPU-resident sampler with parallel top-p scan to avoid the logits D2H round-trip; (d) MTP sidecar support later (strata itself hasn't cracked Qwen4's `nextn.hc_*` layout yet).

---

### 7. Small-batch (verify-window) matvec kernels: interleaved-quant MMVQ + EXPDEC shared-memory expert grouping
**Evidence:**
- `docs/MMVQ_IL_TABLE.md` — `native_mmvq_il` reads an interleaved copy of q8_1 activations for 2-8 token decode/verify windows; per-(quant-type, token-count, row-class) tables of rows-per-warp measured per compute capability (`kIlRowsShared`, `kIlRows_120`, ...); **bitwise identical** to plain kernels, only speed differs; example: Q5_K head at 5 tokens 899→491 µs on RTX PRO 5000 **[measured microbench]**.
- `docs/EXPERTDEC.md` — `expdec_gu_kernel`/`expdec_down_kernel` (`engine/src/kernels/cuda/iq_kernels.cu`): stage a routing group's activation entries in shared memory in a bank-conflict-free layout, codebooks in smem, R rows/lane; motivated by measurement that an extra window entry cost ~60% of a whole expert (~1.6 µs vs ~2.6 µs) on RTX 2080 Ti at 131k decode due to scattered 4-byte q8_1 loads; bitwise identical output; default-on for gate/up on RDNA4, opt-in elsewhere.
- `engine/src/hy4flash_gguf/forward.cu` verify graphs are sized per window width (`verify_graphs[(kMaxK+1)*2]`, `:3341-3346`) — the whole speculative-verify path is graph-captured per width.

**Problem vs llama.cpp:** llama.cpp's decode GEMV/MMVQ path is optimized for M=1; when speculation or batching makes M=2-8, its kernels don't exploit the window and scattered quant-block loads dominate. These kernels are the difference between "speculation works" and "speculation is a wash".

**Pesti mapping:** pesti has `kernel/fused_decode_attention_q4k.rs`, `qwen35_gpu_ffn.rs` etc. New kernel work, but scoped: an interleaved-activation MMVQ for M=2-8 windows with a small per-arch tuning table (strata's `--emit-table` + parity-test harness pattern is worth copying verbatim — bitwise-parity gate before any speed claim). Only relevant once pesti has verify windows (technique #6) or batching.

---

### 8. Conversation/prompt-state cache with graph-stable device allocations
**Evidence:**
- `engine/include/strata/hy4flash_gguf/conversation_cache.hpp:12-16` — "Host images of committed pool-aligned prefixes... The device allocations remain in place for captured CUDA graphs"; `resume()` restores hidden state + KV for a reused prompt.
- `engine/src/inkling2/ink_serve.h:1755-1770` — on engine stop, every idle slot's conversation is parked (RAM cache → disk files, MRU order) so the first turn after restart reads back instead of re-prompting.
- `docs/QWEN4_35B.md` §7 — agent-turn decode with 70.7% cache hit; a 57,745-token prompt restored in 0.301 s (`docs/BATCHED_DMA.md` tail) **[measured]**.

**Problem vs llama.cpp:** llama.cpp's prompt cache is per-slot and lost on restart/slot eviction; strata persists conversation state to disk and resumes into graph-stable allocations.

**Pesti mapping:** pesti-server/pesti-state could own this; the critical design constraint to copy is *device allocations never move* (cache images are host-side; GPU buffers stay put) so captured graphs survive resume. Medium priority for single-user jambo, high for any multi-turn agent workload.

---

## Secondary / conditional techniques

- **Tail-skip (approximate expert skipping)** — `engine/src/inkling2/ink_backend.h:171-173`, `docs/INKLING_TURBO.md`: skip low-weight tail experts; turbo-max measured **+18-23% tok/s on 8-12 GB cards** where expert reads dominate, at KL 1.3e-2-2.6e-2 and ~1-in-30 next-token drift **[measured]**. `cold=1` variant (skip only non-resident experts): +4-6% on 8/12 GB cards at KL 2e-3-4e-3. Port as an *opt-in* knob in pesti-expert-cache admission; changes outputs, so gate behind a flag and conformance test.
- **Disjoint dual-GPU expert ownership** — `docs/DISJOINT_EXPERT_CACHE.md`: helper-GPU-owned experts excluded from primary promotion candidates; measured gen +15.5% on 2x RTX 3080 20GB (historical build) **[measured, historical]**. Relevant to jambo's dual mismatched GPUs *if* pesti implements strata-style main/helper expert tiers; the mechanism (live `holds` query, not a stale mask) is the portable idea.
- **Layer-split stage-weight trimming** — `docs/MULTI_GPU.md:170` (`STRATA_STAGE_TRIM=0` to disable): each card loads only its own layers' dense weights, freeing VRAM for expert cache. Cheap win for dual-GPU layer split; bit-exact. Maps to pesti's multi-GPU plan if/when it exists.
- **Batched DMA submission** — `docs/BATCHED_DMA.md`: `cudaMemcpyBatchAsync` cuts host submission latency 82.7% but total transfer ~1.3% and **no demonstrated end-to-end tok/s gain** **[measured, negative-leaning]**. Not worth porting now.
- **QSA rows-in-registers kernel** — `docs/QSAROWS.md`: +3.2% decode on a 3060+2080Ti split at 131k context **[measured]**; only matters for Qwen3.8-Flash-Next's QSA attention, not the Qwen4 hybrid trunk pesti targets. Skip.
- **Fused gated-residual kernels** — `engine/src/kernels/cuda/fused_gr.cu` (12.5k lines): fuses GR/dense epilogues; deep per-arch tuning (sm75/sm120/RDNA tables). Valuable eventually but a large port; pesti's `fused_decode_attention*.rs` already covers the attention side.

## NOT worth porting / already covered

- **Multi-GPU pipeline windows** (`--pipeline-windows 2`, `docs/MULTI_GPU.md:182-200`): overlaps verify windows across a layer split on *same-make* cards; jambo's mismatched consumer GPUs make the sync cost asymmetry worse, and strata itself keeps it opt-in. Skip until pesti has a real layer-split executor.
- **3x V100 / DGX Spark / UMA zero-copy paths** (`nemochonk_tier_store.cu:513-527` UmaZeroCopy): datacenter/unified-memory specific.
- **Peer VRAM expert pools over PCIe without P2P** (`forward.cu:2270-2290` PeerExpertPool): helps only with ≥3 cards and spare VRAM; jambo has 2 mismatched cards.
- **Vision pipeline** (`vision_cpu.cpp`, `ink_vision.h`): out of scope for decode-speed survey.
- **Already in pesti (don't rebuild):** fused decode attention kernels exist (`kernel/fused_decode_attention*.rs`); a sampler exists (`llama/sampler.rs`, `transformer/sampling.rs`) — extend rather than replace; plan.rs capture abstraction exists — finish it, don't redesign; expert-cache three-tier skeleton + doorbell protocol exist — wire and deepen them.
- **MTP sidecar for Qwen4 specifically:** strata's own runtime doesn't support Qwen4's `nextn.hc_*` MTP layout yet (`docs/QWEN4_35B.md` §5 "Not yet") — no reference implementation to port; lookup drafting is the portable piece.

## Key answers (condensed)

1. **inkling2 expert streaming/cold-store:** bounded LRU ring of sector-aligned slots over an O_DIRECT/NO_BUFFERING file (or pinned DMA ring via custom allocator); demand reads preempt 512 KiB-chunked speculative prefetches at chunk boundaries; each expert read is split gate/up vs down so compute starts before the last plane lands; prefetch→demand promotion avoids duplicate I/O; speculative in-flight capped at slots/4; idle preloader fills hot experts during quiet time; VRAM evictions copy back into the ring (D2H full-duplex). Batch formation: M=1 uses the doorbell path, M≥2 uses ping-pong DMA streaming of expert weights (`ink_runner.cuh:1320`).
2. **hybrid_doorbell.cu** coordinates in-graph GPU→CPU expert offload: a device kernel inside the captured decode graph stamps resident experts, writes misses + input vector `x` to mapped per-NUMA host mailboxes; spinning AVX-512/AVX2 CPU pools compute cold experts node-locally and ack; a second device kernel collects outputs with uncached loads; token-end kernels decay usage counts and promote hot cold-experts to VRAM on a background stream. Zero `cudaStreamSynchronize` per layer.
3. **hy4flash_gguf execution model vs llama.cpp:** whole-forward CUDA graph capture per decode shape (token graph, per-window attention graphs, per-verify-width graphs) with address/shape-keyed invalidation and pointer-stable arenas (VMM expert pool); async expert supply thread + pinned mailboxes overlapping H2D copies with compute; native GGUF quant handling (Q4_K/Q6_K/IQ*/MXFP4 decoded in-kernel, no pre-convert to f16); GPU-resident fused sampler; EXPDEC/MMVQ-IL small-window kernels. llama.cpp: per-op launches, CPU sampling after D2H logits, static offload split.
4. **expert_heat:** three online learners — hy4flash `ExpertHeat` (exact counts, lazy halve per 100 tokens, sampled-CLOCK admission), inkling2 `InkExpertHeatTracker` (32-token-half-life EMA blended with a static prior, confidence-ramped over 128 tokens), and the persisted STRP profile (`rank_learned_profile` → file → reload at startup to rebalance tiers). Serve-time use: VRAM slot admission/eviction decisions and startup tier layout; `terminal/serve/expert_heat.py` is only a UI viewer of the saved ranks.
5. **Decode-path specifics:** adaptive speculative controller with learned per-session acceptance (lookup + MTP sources, GPU prefix verify); KV quantization int8/fp8/K8V4/K8V4 with paged 64-token pages and int8 the measured best default; fused GPU sampler with parallel double-scan top-p (no CPU logits round-trip); optional tail-skip for +18-23% on VRAM-starved cards at measurable quality cost.
