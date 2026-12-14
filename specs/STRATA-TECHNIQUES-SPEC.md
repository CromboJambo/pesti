# Strata Performance Techniques — PESTI Implementation Spec

**Status:** Draft — SPEC ONLY, NOT IMPLEMENTED (2026-12-14 audit): none of the techniques below exist in pesti; do not read this as a description of current behavior.  
**Date:** 2026-12-08  
**Source analysis:** Niko1221/Strata (MIT), Basalt fork lineage  
**PESTI target crates:** `pesti-runner`, `pesti-server`, `pesti-gguf`

---

## 1. Executive Summary

Strata reports a 4–6x token generation speedup over llama.cpp on identical hardware (vendor claim from the Strata project; not independently verified here) through five core techniques:

| Technique | Strata Result | PESTI Relevance |
|-----------|--------------|-----------------|
| Captured per-layer graphs | 94% fewer kernel launches | **High** — abstract as `ExecutionPlan` trait |
| Three-tier expert memory (VRAM→RAM→SSD) | 125B MoE on 12GB GPU | **Critical** when PESTI hits MoE models |
| KV cache streaming + elastic allocation | 13.7 KB/token RAM cost, frees VRAM | **High** — complements DeltaKvCache research |
| Cost-model-driven speculative decoding | 1.6–1.8x on 12GB card | **Medium** — needs MoE first |
| Doorbell protocol (CPU/GPU overlap) | Zero-sync expert computation | **Critical** for tiered execution |

This spec extracts the *architectural patterns* from Strata's C++ implementation and specifies how to implement them in PESTI's Rust stack within its constraints: `unsafe_code = "forbid"` lint, AGPL license, sm_86 hardware (RTX 3070 Ti), CPU-first philosophy.

---

## 2. What Makes Strata Fast — Technical Analysis

### 2.1 Captured Per-Layer Graphs

**Mechanism:** Each transformer layer is captured once as a CUDA graph with placeholder pointers. During generation, the graph replays with new pointer values (KV cache addresses, expert weights) — no recompilation on context growth.

**Why it's fast:**
- 94% fewer kernel launches than llama.cpp for same model size
- Context growth is O(1) per token: just update pointers in the captured graph
- No host-device synchronization between layers during replay

**Strata implementation details:**
- `src/core/session.cpp` — captures one graph per layer at model load
- Graphs are stored in a session object with pointer indirection tables
- Context window growth triggers pointer table updates, not graph recapture
- Doorbell protocol between host and device coordinates expert loading during replay

**PESTI constraint analysis:**
- `unsafe_code = "forbid"`: CUDA graph capture via cudarc is safe Rust (cudarc wraps CUDA driver API in safe abstractions)
- Hardware: sm_86 fully supports CUDA graphs
- Current gap: PESTI's `InferenceEngine` executes layers sequentially with no graph abstraction

### 2.2 Three-Tier Expert Memory

**Mechanism:** MoE experts are distributed across three memory tiers based on routing frequency:

| Tier | What lives there | Access pattern |
|------|-----------------|----------------|
| VRAM (~700 experts) | Attention layers, routers, shared experts, top-frequency routed experts | Direct CUDA kernel execution |
| System RAM (pinned) | Remaining routed experts | CPU AVX-512 kernels compute misses in parallel with GPU work |
| SSD | 28.8 GB n-gram table (IQ4_NL, 51.2B elements) | Hash last 3 token IDs → read 16 rows via OS page cache |

**Why it's fast:**
- VRAM holds the *right* experts within microseconds of routing decisions
- CPU expert computation overlaps with GPU work (doorbell protocol) — no idle time
- SSD tier makes 50B+ parameter models runnable on consumer hardware
- Adaptive caching: routing heat map updates which experts stay in VRAM

**Strata implementation details:**
- `include/strata/core/expert_cache.hpp` — `ExpertCache` manages VRAM slots, partitioned per layer
- `include/strata/core/expert_source.hpp` — `ExpertSource` trait with documented handoff contract
- `src/core/pinned.cu` — `PinnedArena` with large pages (2MB), NUMA-aware placement
- `expert-profile.bin` — precomputed static residency profiles (STRP magic header)
- Low-VRAM rules: 480 MiB reserve on ≤8.5GB cards, 550 MiB on ≤12.5GB cards

**PESTI constraint analysis:**
- Current gap: PESTI has no MoE support at all (dense models only)
- This is the *enabler* for running 9B+ models that currently crash
- `unsafe_code = "forbid"`: pinned memory allocation via `mlock`/`VirtualLock` requires FFI — acceptable as isolated unsafe block in a dedicated crate
- Hardware: ftw3 (RTX 3070 Ti, 8GB) + sovnode (arm64) — the tiering pattern works on both

### 2.3 KV Cache Streaming + Elastic Allocation

**Mechanism:** Two complementary strategies:

1. **`--kv-streaming`**: Keep context KV in system RAM. Only the portion attention *actually reads* for the current token is in VRAM. Cost: ~13.7 KB/token in RAM, but frees VRAM for experts/graphs.

2. **`--kv-grow`**: KV cache only allocates VRAM for cells requests actually reach. Expert cache holds the rest and gives slots back as context grows. Elastic — no pre-allocation of full context window.

**Why it's fast:**
- Eliminates VRAM pressure from long contexts
- Attention only touches what it needs (sparse access pattern)
- No OOM on long documents — RAM is 8–32x larger than VRAM

**Strata implementation details:**
- KV cache stored as paged segments in host RAM
- Attention kernel reads only the pages for tokens in its attention window
- Per-component precision: keys at 8-bit, values at rotated 4-bit (`k8v4`) — 23% less memory than int8, *more precise* than q4_0 on long documents

**PESTI constraint analysis:**
- Direct complement to existing DeltaKvCache research (75% savings via closed-loop feedback)
- PESTI's `Kvcache` struct in `pesti-runner/src/kernel/` is the integration point
- No hardware constraints — works on CPU and GPU

### 2.4 Cost-Model-Driven Speculative Decoding

**Mechanism:** A controller (`src/spec/controller.cpp`) decides *when* to draft based on a cost model:
- Carries measured costs of dense work, CPU expert misses, and synchronization
- Starts from acceptance priors (measured per model)
- **Learns per session**: only drafts when expected gain > measured cost
- Verifies bit-for-bit against greedy decoding (no quality loss)

**Why it's fast:**
- 2.4–3.2 tokens/pass average = 1.6–1.8x speedup on 12GB card
- No wasted drafting when acceptance rate is low
- Adapts to workload shifts within a session

**Strata implementation details:**
- Drafter selection: `auto`, `mtp` (Multi-Token Prediction), `dflash2` (block drafter), `off`
- Only one drafter runs per session (frees memory for expert cache)
- MTP drafter uses dedicated CUDA streams to overlap with main engine
- 512 routed experts (708 MB) lent to prompt prefill via `experts_lend`/`experts_reclaim`

**PESTI constraint analysis:**
- Requires MoE support first (speculative decoding on dense models has lower ROI)
- Cost model is pure Rust logic — no hardware constraints
- Integration point: `pesti-server` request handling loop

### 2.5 Doorbell Protocol (CPU/GPU Overlap)

**Mechanism:** When a routed expert is not in VRAM, the CPU computes it from pinned RAM while the GPU continues processing other layers/work. A doorbell signal notifies the GPU when the result is ready.

**Why it's fast:**
- Zero idle time: GPU never waits for CPU expert computation
- CPU and GPU work on different parts of the same forward pass simultaneously
- Eliminates the synchronization stall that kills tiered memory performance in naive implementations

**Strata implementation details:**
- Doorbell is a mapped memory flag + event pair
- CPU writes result to pinned buffer, rings doorbell
- GPU polls doorbell (or waits on CUDA event) before reading result
- `ExpertSource` contract specifies: "CPU pool must not apply router weight (moe_combine does that on device)"

**PESTI constraint analysis:**
- This is the *critical enabler* for tiered expert memory to actually be fast
- Without it, CPU expert computation just adds latency
- Implementation requires careful synchronization design in Rust

### 2.6 Supporting Techniques

| Technique | What it does | PESTI relevance |
|-----------|-------------|-----------------|
| CUDA spill checking | Every kernel must register STACK:0 LOCAL:0 or be in ALLOWED dict | **Adopt** — build-time check for PTX kernels |
| Pinned arenas with NUMA | 2MB large pages, per-node memory bounding on multi-socket | **Adopt** when implementing tiered memory |
| Direct file I/O + DMA batching | Bypass OS page cache for expert streaming | **Defer** — only needed at scale |
| Low-VRAM rules | Auto-adjust reserves for consumer GPUs | **Adopt** — ftw3 has 8GB, needs this |
| Verified contracts in headers | Expert handoff contract documented clause-by-clause | **Adopt** — apply to FFI boundaries |

---

## 3. PESTI Implementation Plan

### 3.1 Phase 1: ExecutionPlan Abstraction (Graph Capture Pattern)

**Goal:** Abstract the "capture once, replay with new pointers" pattern without requiring CUDA graphs initially.

**New trait in `pesti-runner`:**

```rust
/// An execution plan that can be captured once and replayed with updated pointers.
/// 
/// Inspired by Strata's per-layer CUDA graph capture. The key insight:
/// the *structure* of computation is fixed for a given model; only the
/// *data addresses* change between tokens/layers.
pub trait ExecutionPlan: Send + Sync {
    /// Capture this plan from a reference execution.
    fn capture(&mut self, ctx: &CaptureContext) -> Result<CapturedPlan>;
    
    /// Replay the captured plan with updated pointer bindings.
    fn replay(&self, plan: &CapturedPlan, bindings: &PointerBindings) -> Result<ExecutionOutput>;
    
    /// Update pointer bindings without recapture (context growth).
    fn update_bindings(&self, plan: &mut CapturedPlan, updates: &BindingUpdates) -> Result<()>;
}

/// Pointer bindings that change between replays.
pub struct PointerBindings {
    pub kv_cache_base: *const u8,       // Changes as context grows
    pub expert_weights: Vec<*const u8>, // Changes with expert cache state
    pub input_buffer: *const u8,        // Current token embeddings
}
```

**Implementation strategy:**
- **Tier 0 (CPU):** `ExecutionPlan` is a closure over precomputed layer operations. "Capture" = record the operation sequence. "Replay" = execute with new buffer pointers. This gives us the abstraction without GPU dependency.
- **Tier 1 (CUDA via cudarc):** `CapturedPlan` wraps a `cudarc::driver::CudaGraphExec`. `update_bindings` uses CUDA graph's parameter update API (supported on sm_86).
- **Tier 2 (llama.cpp FFI):** `ExecutionPlan` is a no-op wrapper — llama.cpp handles its own optimization. This preserves the current path while enabling the abstraction for future pure-Rust work.

**Files to modify:**
- `crates/pesti-runner/src/inference_engine.rs` — add `ExecutionPlan` field
- `crates/pesti-runner/src/plan.rs` (new) — trait definitions + CPU implementation
- `crates/pesti-runner/src/plan/cuda.rs` (new, feature-gated) — CUDA graph implementation

**Acceptance criteria:**
- Dense model inference produces identical output through `ExecutionPlan::replay()` as direct execution
- Context growth triggers `update_bindings`, not recapture (measurable: <1ms overhead per token)
- CPU path works without any CUDA dependency

### 3.2 Phase 2: Tiered Expert Memory for MoE

**Goal:** Enable PESTI to run MoE models on hardware where total expert weights exceed VRAM.

**New crate: `pesti-expert-cache`**

```rust
/// Three-tier expert memory management.
/// 
/// Tiers:
/// 1. VRAM: Adaptive cache of top-frequency routed experts (default ~700)
/// 2. RAM: Pinned arena holding remaining experts (CPU computes misses)
/// 3. SSD: Model file itself (mmap'd, OS page cache handles eviction)
pub struct ExpertCache {
    vram_slots: VramSlotManager,      // Partitioned per layer
    ram_arena: PinnedArena,           // Large pages, NUMA-aware
    ssd_source: SsdExpertSource,      // Direct file reads for cold experts
    routing_heat: RoutingHeatMap,     // Adaptive cache decisions
    doorbell: DoorbellProtocol,       // CPU/GPU overlap coordination
}

/// The expert source contract (adapted from Strata's expert_source.hpp).
/// 
/// Contract rules (verified in tests):
/// 1. Activation buffer must be the same pinned memory every layer
/// 2. CPU pool must NOT apply router weight (moe_combine does that on device)
/// 3. Wrong expert geometry must be REFUSED, not mis-indexed
pub trait ExpertSource: Send + Sync {
    /// Compute one expert's output for the given activations.
    /// 
    /// `activations` points to pinned host memory (same buffer every call).
    /// `output` is written to a pre-allocated device or host buffer.
    fn compute_expert(
        &self,
        layer: usize,
        expert_id: usize,
        activations: &PinnedBuffer,
        output: &mut DeviceBuffer<f16>,
    ) -> Result<ExpertResult>;
    
    /// Is this expert currently in VRAM?
    fn is_resident(&self, layer: usize, expert_id: usize) -> bool;
    
    /// Prefetch an expert from RAM/SSD into VRAM (async).
    fn prefetch(&self, layer: usize, expert_id: usize) -> Result<PrefetchHandle>;
}
```

**Doorbell protocol implementation:**

```rust
/// CPU/GPU overlap coordination for tiered expert computation.
/// 
/// Protocol:
/// 1. GPU finishes layer N-1, routes tokens for layer N
/// 2. For experts not in VRAM: GPU writes miss list to shared buffer, rings doorbell_out
/// 3. CPU wakes, computes misses from pinned RAM using AVX-512 kernels
/// 4. CPU writes results to pre-allocated device buffers (DMA), rings doorbell_in
/// 5. GPU polls doorbell_in (or waits on CUDA event), continues with layer N
pub struct DoorbellProtocol {
    miss_list: Arc<MappedMemory>,      // GPU writes, CPU reads
    result_ready: Arc<AtomicU64>,      // CPU increments when results ready
    gpu_event: Option<CudaEvent>,      // For event-based waiting (preferred)
}
```

**Adaptive VRAM caching:**

```rust
/// Routing heat map that updates which experts stay in VRAM.
/// 
/// Strategy (from Strata):
/// - Start with precomputed static profile (expert-profile.bin equivalent)
/// - During inference, track actual routing frequencies per layer
/// - Every N tokens, re-rank and swap out cold experts for hot ones
/// - Partition slots evenly per layer: [l * q, (l + 1) * q) where q = slots / n_layers
pub struct RoutingHeatMap {
    layer_expert_counts: Vec<Vec<usize>>,  // Per-layer expert counts
    slot_partition: Vec<(usize, usize)>,   // VRAM slot range per layer
    heat_scores: HashMap<(usize, usize), f32>,  // (layer, expert) -> heat score
    swap_interval: usize,                  // Tokens between cache updates
}
```

**Low-VRAM rules for consumer GPUs:**

```rust
/// Automatic VRAM reserve adjustments to prevent starvation.
/// 
/// Based on Strata's low_vram_rules.hpp:
/// - <= 8.5 GiB cards: 480 MiB reserve (ftw3 RTX 3070 Ti = 8GB)
/// - <= 12.5 GiB cards: 550 MiB reserve
/// Reserve is for verify graphs, DFlash2, and KV cache headroom
pub fn low_vram_auto_reserve_mib(total_vram_gib: f64) -> u32 {
    if total_vram_gib <= 8.5 { 480 }
    else if total_vram_gib <= 12.5 { 550 }
    else { 768 }  // Default for larger cards
}
```

**Files to create:**
- `crates/pesti-expert-cache/src/lib.rs` — main crate
- `crates/pesti-expert-cache/src/cache.rs` — `ExpertCache` implementation
- `crates/pesti-expert-cache/src/source.rs` — `ExpertSource` trait + implementations
- `crates/pesti-expert-cache/src/pinned.rs` — `PinnedArena` with large pages
- `crates/pesti-expert-cache/src/doorbell.rs` — CPU/GPU overlap protocol
- `crates/pesti-expert-cache/src/heat_map.rs` — Adaptive routing heat tracking

**Acceptance criteria:**
- Qwen3-30B-A3B (MoE) runs on ftw3 without OOM
- Expert cache hit rate > 90% after warmup period (measurable)
- CPU expert computation overlaps with GPU work (verified via timing: total time < GPU-only + CPU-only sum)
- No `unsafe` code outside isolated FFI blocks for `mlock`/memory mapping

### 3.3 Phase 3: KV Cache Streaming

**Goal:** Keep context KV in RAM, stream to GPU only when attention reads it.

**Modification to `pesti-runner/src/kernel/kvcache.rs`:**

```rust
/// Streaming KV cache that keeps data in RAM and streams to GPU on demand.
/// 
/// Based on Strata's --kv-streaming:
/// - Full context KV lives in pinned host RAM (~13.7 KB/token for 8B model)
/// - Only the portion attention actually reads is in VRAM at any time
/// - Attention kernel takes a "read window" parameter specifying which tokens to fetch
pub struct StreamingKvCache {
    ram_storage: PinnedArena,           // Full context in RAM
    vram_window: VramWindowManager,     // Sliding window of hot tokens in VRAM
    access_pattern: AccessPatternTracker, // Tracks which tokens attention reads
    page_size: usize,                   // KV pages (e.g., 64 tokens per page)
}

impl StreamingKvCache {
    /// Stream the KV pages needed for attention over a specific token range.
    /// 
    /// This is called by the attention kernel before computing attention.
    /// Only fetches pages that contain tokens in [start, end).
    pub fn stream_for_attention(
        &self,
        start_token: usize,
        end_token: usize,
        stream: &CudaStream,
    ) -> Result<StreamingView> {
        // 1. Determine which pages overlap [start, end)
        // 2. DMA those pages from RAM to VRAM (async on stream)
        // 3. Return a view with VRAM pointers for the attention kernel
        // 4. Old pages are evicted when new ones arrive (LRU within window)
    }
}

/// Elastic KV cache that grows only for cells requests actually reach.
/// 
/// Based on Strata's --kv-grow:
/// - No pre-allocation of full context window in VRAM
/// - KV allocates as tokens are generated
/// - Expert cache gives back slots as context grows (elastic memory tiers)
pub struct ElasticKvCache {
    allocated_cells: Vec<KvCell>,       // Only cells actually reached
    free_pool: FreeCellPool,            // Reclaimed cells for reuse
    expert_cache_link: Option<Weak<ExpertCache>>, // For slot negotiation
}
```

**Integration with DeltaKvCache:**
- DeltaKvCache (existing research) handles *what* to keep (75% savings via closed-loop feedback)
- StreamingKvCache handles *where* to keep it (RAM vs VRAM placement)
- These are orthogonal and compose: DeltaKvCache decides which tokens matter, StreamingKvCache decides where they live

**Acceptance criteria:**
- 32K context fits in 8GB VRAM with expert cache active (currently OOMs)
- Attention latency increase from streaming < 5% vs full-VRAM KV (measurable)
- RAM usage: ~13.7 KB/token for 8B model KV (matches Strata measurement)

### 3.4 Phase 4: Adaptive Speculative Decoding

**Goal:** Cost-model-driven speculative decoding that learns when drafting is worth it.

**New module in `pesti-server`:**

```rust
/// Cost-model-driven speculative decoding controller.
/// 
/// Based on Strata's src/spec/controller.cpp:
/// - Carries a cost model of dense work, CPU misses, and sync overhead
/// - Starts from measured acceptance priors per model
/// - Learns per session: only drafts when expected gain > measured cost
pub struct SpeculativeController {
    cost_model: CostModel,              // Measured costs of operations
    acceptance_priors: HashMap<String, f32>,  // Per-model acceptance rates
    session_stats: SessionStats,        // Learned per-session
    current_policy: DraftPolicy,        // Current drafting decision
}

impl SpeculativeController {
    /// Decide whether to draft for the next token.
    /// 
    /// Returns the draft depth (0 = no drafting).
    pub fn decide(&mut self, ctx: &DecisionContext) -> usize {
        let expected_gain = self.acceptance_rate(ctx) * ctx.draft_depth as f32;
        let cost = self.cost_model.drafting_cost(ctx);
        
        // Only draft when expected gain exceeds measured cost
        if expected_gain > cost * 1.2 {  // 20% safety margin
            ctx.draft_depth
        } else {
            0
        }
    }
    
    /// Update the cost model with actual measurements.
    pub fn record_measurement(&mut self, measurement: DraftMeasurement) {
        self.cost_model.update(measurement);
        self.session_stats.update(measurement.accepted_tokens as f32 / measurement.drafted_tokens as f32);
    }
}

/// Cost model that tracks actual operation costs.
pub struct CostModel {
    dense_step_cost_ms: ExponentialMovingAverage,   // Cost of one dense forward pass
    cpu_expert_miss_cost_ms: ExponentialMovingAverage,  // Cost of CPU expert computation
    sync_overhead_ms: ExponentialMovingAverage,     // Doorbell/sync overhead
    draft_verification_cost_ms: ExponentialMovingAverage,  // Cost of verifying drafts
}
```

**Acceptance criteria:**
- 1.5x+ speedup on MoE models with high acceptance patterns (measured)
- No quality degradation (bit-for-bit identical to greedy decoding when verified)
- Controller learns within 100 tokens and adapts policy accordingly

### 3.5 Phase 5: Build-Time Kernel Quality Checks

**Goal:** Prevent performance regressions from kernel bloat.

**Adaptation of Strata's CUDA spill checking:**

```rust
/// Build-time check for PTX kernel quality.
/// 
/// Rules (from Strata's tools/check_cuda_spills.py):
/// 1. Every Strata-written kernel must register STACK: 0 and LOCAL: 0
/// 2. Exceptions tracked in cuda_spill_baseline.json with strict maximums
/// 3. Regressions above baseline cause build check to fail
/// 
/// PESTI adaptation for Rust/cudarc:
/// - Check PTX output of cudarc kernels for stack/local register usage
/// - Baseline file tracks known-good values per kernel
/// - CI gate fails on regression
```

**Implementation:**
- `tools/check_ptx_spills.py` — parses PTX from `cudarc` compilation
- `tools/ptx_spill_baseline.json` — known-good baselines
- CI job runs after any kernel change

**Acceptance criteria:**
- Build fails if any new kernel exceeds baseline stack/local usage
- Baseline file is version-controlled and reviewed in PRs

---

## 4. Priority Order and Dependencies

```
Phase 1: ExecutionPlan Abstraction
    ↓ (enables)
Phase 2: Tiered Expert Memory (MoE) ← CRITICAL PATH for 9B+ models
    ↓ (requires MoE)
Phase 3: KV Cache Streaming       ← Complements DeltaKvCache
    ↓ (benefits from Phases 2+3)
Phase 4: Adaptive Speculative Decoding
    ∥ (independent)
Phase 5: Build-Time Kernel Checks  ← Can start immediately
```

**Recommended order:**
1. **Phase 5** (immediate, low effort, prevents future regressions)
2. **Phase 1** (foundation for everything else)
3. **Phase 2** (unblocks MoE models — the 9B crash limitation)
4. **Phase 3** (extends context length without OOM)
5. **Phase 4** (speedup on top of working MoE inference)

---

## 5. What We're NOT Copying from Strata

| Strata Feature | Why PESTI Skips It |
|----------------|-------------------|
| Proprietary `.basalt` format | Stick with GGUF — ecosystem standard, keeps model options open |
| Hand-written C++/CUDA kernels for everything | Rust + cudarc gets 80% there with type safety; write custom PTX only where measured bottleneck |
| One-click desktop installer | Target is agent-driven deployment via crabjar, not end-user desktop |
| Multi-GPU ring collectives (sFNX) | Not needed until fleet has 2+ GPUs on same machine |
| 28.8 GB n-gram SSD table | Overkill for current model sizes; revisit at 50B+ parameters |

---

## 6. Verification Strategy

Following Strata's "Make no claim without a measurement" principle:

**Every phase must include:**
1. Baseline measurement before changes (tokens/sec, VRAM usage, latency)
2. Post-change measurement on same hardware (ftw3 RTX 3070 Ti)
3. Regression check against previous phase results
4. Results recorded in `pesti-bench` output format

**Hardware for measurements:**
- ftw3: RTX 3070 Ti (sm_86, 8GB VRAM) — primary test target
- sovnode: arm64 CPU-only — verify CPU path works
- jambo: reference for larger models when available

**Models for testing:**
- Dense: Qwen2.5-7B-Instruct (GGUF) — baseline performance
- MoE: Qwen3-30B-A3B (when available in GGUF) — tiered memory validation
- Small MoE: Qwen3-4B (if MoE variant exists) — quick iteration

---

## 7. Open Questions

1. **`unsafe_code = "forbid"` vs pinned memory:** `mlock()` for pinned arenas requires FFI. Options: (a) isolated `unsafe` block in `pesti-expert-cache` only, (b) use `libc` crate's safe wrapper if available. Decision needed before Phase 2.

2. **cudarc CUDA graph support:** Need to verify cudarc 0.19.10 exposes CUDA graph capture/replay API with parameter updates. If not, Phase 1 stays CPU-only until cudarc updates or we write a thin FFI wrapper.

3. **MoE GGUF availability:** Are Qwen3-30B-A3B and similar MoE models available in GGUF format with expert metadata preserved? This gates Phase 2 testing.

4. **Doorbell on CPU-only (sovnode):** How does the protocol degrade when there's no GPU? Answer: it doesn't apply — sovnode runs dense models only for now.

---

## 8. Source References

- Strata repo: https://github.com/Niko1221/Strata (MIT)
- DeepWiki analysis: https://deepwiki.com/Niko1221/Strata
- Key files analyzed:
  - `docs/HOW_IT_WORKS.md` — architecture overview
  - `include/strata/core/expert_cache.hpp` — expert cache API
  - `include/strata/core/expert_source.hpp` — expert source contract
  - `src/core/pinned.cu` — pinned arena implementation
  - `src/spec/controller.cpp` — speculative decoding controller
  - `tools/check_cuda_spills.py` — kernel quality checks
  - `engine/include/strata/core/low_vram_rules.hpp` — consumer GPU rules
