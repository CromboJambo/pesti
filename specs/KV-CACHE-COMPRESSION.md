# KV Cache Compression Spec

## Goal
Reduce KV cache memory footprint during decode by exploiting temporal redundancy in key vectors, with formally bounded error impact on attention outputs. Target: ≥30% VRAM savings for KV cache portion with ≤5% tok/s degradation.

## Current State
- Q4_K KV cache module exists (`kernel/q4k_kvcache.rs`) but is NOT integrated into inference path
- KV cache stored as FP16 by default: `K[L, H, T, D]` where L=layers, H=heads, T=tokens, D=head_dim
- For Qwen2.5-Coder-0.5B (28 layers, 14 heads, head_dim=64): ~7MB KV cache per 1K tokens
- Lean formalization exists at `experiments/shor-grover-exploration/lean/KvCacheCompress.lean` with periodic-anchor proofs
- No empirical validation of compression strategies on real KV caches yet

## Problem Framing
KV cache growth is the primary memory bottleneck for long-context inference. Two orthogonal compression axes:

1. **Spatial** (per-vector): Quantize each key/value vector (Q4_K, Q8_0) — already implemented
2. **Temporal** (across tokens): Exploit the fact that K[t+1] is highly correlated with K[t] during coherent generation

This spec addresses temporal compression ON TOP of spatial quantization.

## Strategies Evaluated

### 1. Periodic Anchors (baseline, currently formalized in Lean)
- Store full vectors every N positions; store deltas between
- Error grows linearly from anchor: E(t) ≤ dist_to_anchor · δ/2
- Simple decode path (cumulative sum)
- **Weakness**: Error bound is loose for long sequences between anchors

### 2. Closed-Loop Feedback (recommended)
- Encoder quantizes `x[t] - x̂[t-1]` where x̂ is the RECONSTRUCTED previous value
- Error does NOT accumulate: |x̂[t] - x[t]| ≤ δ/2 for all t
- Decode path requires maintaining reconstructed state (cheap on GPU)
- **Strength**: Constant error bound regardless of sequence length

### 3. Low-Rank + Residuals (Phase 2 candidate)
- Represent keys as `K[t] ≈ U · z[t]` where U is shared basis, z[t] is low-dim coefficient
- Effective for heads with low effective rank (< head_dim/2)
- **Weakness**: Requires per-head analysis; higher decode latency (matrix multiply)

**Decision**: Implement Strategy 2 (closed-loop feedback) as primary. Keep Strategy 1 (periodic anchors) as safety-net full-precision refresh points every N positions to prevent any long-term drift and provide exact reference points.

## Recommended Architecture: Feedback + Periodic Anchors

```
Position:    0     32    64    97   128   160   192   224
             │      │     │     │     │     │     │     │
Type:       ANCHOR ΔΔ...ΔΔ ANCHOR ΔΔ...ΔΔ ANCHOR ΔΔ...ΔΔ ...
Storage:    FP16   int8         FP16   int8         FP16   int8
```

- **Anchors**: Full FP16 vectors every N positions (N configurable, default 64)
- **Between anchors**: int8 quantized deltas via closed-loop feedback
- **Hybrid benefit**: Feedback prevents accumulation between anchors; anchors prevent any long-term drift and provide exact reference points for the encoder

## Error Budget

### Per-Component Key Error
Under closed-loop feedback with step size δ:
```
|K̂[t][d] - K[t][d]| ≤ δ/2   (non-accumulating)
```

### Attention Score Perturbation
For query q bounded by B, head_dim D, scale s:
```
|score(q, K̂) - score(q, K)| ≤ s · D · B · δ/2
```

### End-to-End Quality Target
- Perplexity increase on validation set: ≤ 0.1
- Top-1 token agreement vs uncompressed: ≥ 95% over 1000-token generations
- No qualitative degradation in code generation (no broken syntax, no lost context)

## Parameter Selection (to be validated empirically)

| Parameter | Default | Range to Test | Notes |
|-----------|---------|---------------|-------|
| δ (step size) | 0.25 | 0.1, 0.25, 0.5, 1.0 | Smaller = better quality, less compression |
| N (anchor interval) | 64 | 32, 64, 128, 256 | Larger = more compression, slightly higher risk |
| Per-head δ | Phase 2 | - | Heads with high variance may need smaller δ |
| Adaptive anchors | Phase 2 | - | Place anchor when |Δ| exceeds threshold |

## Memory Layout (per attention head)

```
struct CompressedKVHead {
    // Full-precision anchor vectors
    anchors: Vec<[f16; HEAD_DIM]>,        // every N positions
    anchor_positions: Vec<u32>,           // token indices of anchors
    
    // Quantized deltas between anchors
    deltas: Vec<i8>,                      // flat: [anchor_idx][token_offset][dim]
    delta_scale: f16,                     // δ for this head
    
    // Metadata
    num_tokens: u32,
    anchor_interval: u32,
}
```

**Size calculation** (head_dim=64, N=64):
- Anchor overhead: 1 full vector per 64 tokens = 1.5% of total
- Deltas: 1 byte/component vs 2 bytes/component (FP16) = 50% savings
- Net compression ratio: ~2x for KV cache portion

## Decode Path

```
function reconstruct_keys(head, start_pos, end_pos):
    # Find most recent anchor before start_pos
    anchor_idx = find_anchor_leq(start_pos)
    base_key = head.anchors[anchor_idx]
    
    keys = []
    current_recon = base_key
    for t in range(anchor_pos + 1, end_pos):
        delta = dequantize(head.deltas[t - anchor_pos], head.delta_scale)
        current_recon = current_recon + delta  # element-wise addition
        keys.append(current_recon)
    return keys
```

**GPU consideration**: This is a sequential dependency chain. For attention (which needs all keys), we can parallelize by starting reconstruction from multiple anchors simultaneously and merging. Alternatively, pre-compute reconstructed keys into a buffer during decode (amortized cost).

## Implementation Phases

### Phase 0: Empirical Validation (1 week)
**Goal**: Determine which strategy/parameters work on real KV caches before proving anything.

1. Add KV cache export hook to PESTI inference path
2. Extract K vectors from 5-10 real generations (code, chat, math prompts)
3. Measure:
   - Temporal correlation: corr(K[t], K[t+1]) per head/dimension
   - Delta distribution: histogram of |K[t+1] - K[t]| per component
   - Effective rank of key matrices per head
4. Test compression strategies on extracted data:
   - Closed-loop feedback with δ ∈ {0.1, 0.25, 0.5, 1.0}
   - Periodic anchors at N ∈ {32, 64, 128}
   - Hybrid (feedback + anchors)
5. For each config compute:
   - Bytes per token
   - Reconstruction MSE per head
   - Attention output error (using actual queries from the generation)
   - Generation quality (perplexity, top-1 agreement)
6. **Output**: Data-driven parameter selection for Phase 1

### Phase 1: Core Implementation (2 weeks)
**Goal**: Working compressed KV cache in PESTI inference path.

1. Implement `CompressedKVHead` struct and encode/decode functions
2. Wire into attention forward pass (reconstruct keys on-the-fly)
3. Add config flags: `kv_compression = {enabled, delta_scale, anchor_interval}`
4. Unit tests with synthetic data (known error bounds)
5. Integration test: generate with compression enabled, compare to baseline

**Files**:
- New: `src/kernel/compressed_kv.rs` — core compression logic
- Modify: `src/transformer/kv_cache.rs` — add compressed mode
- Modify: `src/transformer/attention.rs` — use reconstructed keys
- Modify: `src/config.rs` — compression settings

### Phase 2: Lean Formalization (1 week, parallel with Phase 1)
**Goal**: Prove the error bounds for the implemented strategy.

Update `KvCacheCompress.lean`:
1. Replace `feedback_reconstruct` with true closed-loop encoding
2. Prove non-accumulation: `|x̂[n] - x[n]| ≤ δ/2` for all n
3. Add int8 saturation with range proofs (no clipping under boundedness assumptions)
4. Add softmax perturbation bound to close attention loop
5. Keep periodic-anchor theorems as alternative/fallback

**Key theorems to prove**:
- `feedback_error_bounded`: Closed-loop error ≤ δ/2 (non-accumulating)
- `int8_no_overflow`: Under |delta| ≤ 127·δ, quantization fits in int8 without clipping
- `softmax_lipschitz`: Bounded score perturbation → bounded attention output change
- `end_to_end_bound`: Compose the above for full attention layer error bound

### Phase 3: Optimization (ongoing)
1. Per-head δ selection based on measured variance
2. Adaptive anchor placement (insert anchor when |Δ| exceeds threshold)
3. Low-rank representation for heads with effective rank < head_dim/2
4. GPU-parallel reconstruction from multiple anchors
5. Integration with Q4_K spatial quantization (compress the deltas further)

## Acceptance Criteria for Integration

All must pass before enabling compression by default:

1. **Performance**: tok/s degradation ≤ 5% vs uncompressed FP16
2. **Memory**: VRAM savings ≥ 30% for KV cache portion at 4K context
3. **Quality**: Perplexity increase ≤ 0.1 on validation set
4. **Correctness**: No regressions in existing test suite
5. **Stability**: No OOM or crashes on 8K+ token generations
6. **Formal**: Key error bounds proven in Lean (Phase 2 complete)

## What This Spec Does NOT Decide Yet

- Per-head vs per-layer δ (probably per-head, decided in Phase 3)
- Adaptive anchor placement strategy (Phase 3)
- Low-rank for specific heads (Phase 3, only if data shows benefit)
- Whether to compress V cache the same way as K (likely yes, validate in Phase 0)
- Interaction with speculative decoding (if/when implemented)

## Risks & Mitigations

| Risk | Likelihood | Mitigation |
|------|------------|------------|
| Temporal correlation lower than expected for some heads | Medium | Per-head δ; fallback to FP16 for high-variance heads |
| Sequential reconstruction bottleneck on GPU | Low | Parallel reconstruction from multiple anchors; pre-compute buffer |
| Error bounds too loose to be useful | Low | Empirical validation in Phase 0 before committing to strategy |
| Compression adds latency that negates memory savings | Medium | Profile decode path carefully; target ≤5% overhead |

## References
- Lean formalization: `experiments/shor-grover-exploration/lean/KvCacheCompress.lean`
- Q4_K KV cache module: `src/kernel/q4k_kvcache.rs`
- Attention implementation: `src/transformer/attention.rs`
