# pesti-runner - Native Transformer Inference Engine (Experimental)

Portable Execution Substrate for Transformer Inference. Pure Rust with CUDA dispatch via cudarc. Supports standard dense transformers (Qwen2, LLaMA) and experimental hybrid linear-attention architectures (Qwen3.5 Gated DeltaNet + MoE FFN).

> **Status:** Experimental. The native GPU path runs ~7x slower than llama.cpp on the reference model (see Known Limitations). Nothing here is production-ready; expect to fix things yourself.

## Performance Characteristics

**Measured on Qwen2.5-0.5B-Instruct-Q4_K_M (RTX 3070 Ti):**

| Runner | Speed (tok/s) | Notes |
|--------|---------------|-------|
| pesti-runner (current, F16 cuBLAS Hgemm) | **~73** | After Weeks 27-29 simplification + persistent weight caching; point-in-time measurement, no artifact committed |
| llama.cpp (baseline) | 504.04 | Reference implementation |
| pesti-runner (Week 25, pre-simplification) | 307.68 | Historical peak; the architecture that produced it was removed as technical debt |

The Week-25 figure is retained for history only: the simplification dropped the native baseline to ~16 tok/s before weight-caching + GQA optimizations brought it back to ~73. Re-run the benchmarks below before quoting any number.

## Technical Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    pesti-runner                              │
├─────────────────────────────────────────────────────────────┤
│  Rust Application Layer                                     │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ GGUF v3 Parser + K-family Dequantization            │   │
│  │ - Q2_K through Q8_0 (pure Rust, byte-exact)         │   │
│  │ - Self-contained tokenizer from GGUF-embedded data   │   │
│  └─────────────────────────────────────────────────────┘   │
│                            ↓                                │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ Transformer Forward Pass (hybrid-aware)             │   │
│  │ Standard: RMSNorm → GQA Attention → RoPE → SwiGLU   │   │
│  │ Hybrid:   RMSNorm → DeltaNet/MoE FFN → full attn    │   │
│  │ - KV cache with autoregressive generation           │   │
│  └─────────────────────────────────────────────────────┘   │
│                            ↓                                │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ CUDA Dispatch Layer (cudarc)                        │   │
│  │ - GEMM via cuBLAS Hgemm (F16 compute)              │   │
│  │ - Fused attention kernel (QKV+attn+output)          │   │
│  │ - Non-matmul kernels: SwiGLU, RMSNorm, RoPE, Softmax│   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

## How It Works

### The Problem: FFI Overhead and Precision Loss

Naive GPU inference wraps C libraries with per-token FFI calls:
```rust
for token in tokens {
    // ❌ One FFI crossing per token, F32→F16 conversion overhead
    llama_decode(&mut ctx, 1);
}
```

### The Solution: Trait-Based Dispatch with F16 Compute

PESTI Runner builds dispatch state once — trait-based linear layers over uploaded weights (`kernel::linear::new_linear_layer`) — and reuses it across decode steps with F16 compute on device. **Result:** half-precision GPU compute with CPU fallback for environments without CUDA. The programmatic API is in flux (loaders are async and live in `model_manager`/`runtime`; `generate()` takes a sampling config + RNG — see `src/transformer/model.rs`); snippets pasted into docs drift, so use the CLI or examples as the stable surface.

## Benchmark Configuration

- **Model**: Qwen2.5-0.5B-Instruct-Q4_K_M
- **Hardware**: RTX 3070 Ti (sm_86)
- **Backend**: cudarc with cuBLAS Hgemm
- **Compute Precision**: F16 on device, F32 accumulation

## Usage

End-user entry points:

```bash
# CLI (llama.cpp-compatible arguments, --gpu-layers control)
cargo run -p pesti-cli -- --help

# OpenAI-compatible server — note: SSE "streaming" buffers the full response
# before replaying it; it is not incremental token streaming
cargo run -p pesti-server -- --help
```

Dev harnesses live in `examples/` — several carry hardcoded model paths from the dev machine and need editing before they run. Examples broken by the Weeks 27-29 simplification were quarantined to `examples-disabled/` (git-tracked, not built by default).

## Performance Insights

### Why F16 Compute Matters

1. **Memory bandwidth**: F16 tensors are half the size of F32, reducing H2D/D2H transfer costs
2. **Tensor core utilization**: cuBLAS Hgemm uses FP16 tensor cores for ~2x throughput vs SGEMM
3. **Numerical equivalence**: Attention scores and logits match F32 reference to within f32 accumulation order

### Phase 1 Results (Week 25) — historical, superseded by the simplification

| Metric | Before F16 | After F16 | Improvement |
|--------|------------|-----------|-------------|
| Decode tok/s | 81.78 | 307.68 | **3.76x** |
| vs llama.cpp baseline | 6x slower | 1.6x slower | Gap reduced 73% |

These numbers describe an architecture that no longer exists; the current native path is ~73 tok/s (~7x gap). Kept for the optimization record.

## Running Benchmarks

```bash
# Build with CUDA support
cargo build -p pesti-runner --features cuda --release

# Real tok/s benchmark on the conformance model
# (hardcoded dev-machine model path — edit before running)
cargo run -p pesti-runner --features cuda --release --example week20_real_benchmark

# GPU vs CPU comparison via llama.cpp FFI (hardcoded paths — edit first)
cargo run -p pesti-runner --features cuda --release --example llama_gpu_vs_cpu
```

The former `gpu_e2e_generate` / `cpu_e2e_generate` examples were quarantined to `examples-disabled/` during the Weeks 27-29 simplification (`gpu_e2e_generate` was deleted outright); restore from there if needed.

## Comparison with Alternatives

| Runner | Speed (tok/s) | Notes |
|--------|---------------|-------|
| pesti-runner (GPU, F16) | ~73 | Current native path; point-in-time measurement |
| llama.cpp (GPU baseline) | 504.04 | Same model/hardware |

Earlier revisions of this table quoted unsourced figures (~218 pesti CPU "chunked batching", ~70 llama.cpp CPU naive, ~50-60 Python bindings); they were removed in the 2026-12-14 claims audit — no committed artifacts backed them.

## Hybrid Architecture Support (Gated DeltaNet + MoE FFN)

PESTI-runner supports hybrid linear-attention architectures like Qwen3.5, which combine Gated DeltaNet layers with full attention and MoE FFN blocks:

**Gated DeltaNet:** Linear attention with gated recurrent state — O(1) per-token compute after initialization (vs O(n) for standard attention). **Correction (2026-09-12):** pesti's native DeltaNet reference is missing conv1d+SiLU, L2 q/k norms, the delta correction term (`d = β(v−Sᵀk)`), per-head gated RMSNorm, and the output gate relative to llama.cpp; the earlier "conformant (max Δ ~1e-4)" claim was wrong. Stage 1 (config + loader fixes) landed and is verified via `examples/probe_qwen35_native_load.rs`; reference semantics are incomplete — see the root ROADMAP.md correction note and `docs/spec-qwen35-native-reference.md`.

**MoE FFN:** Mixture-of-Experts feed-forward network with router scoring, top-K expert selection, and shared expert gating. Each token is routed to a subset of experts, reducing compute per token while maintaining model capacity. (All experts are materialized; tiered expert streaming exists only as the unintegrated `pesti-expert-cache` crate.)

**HybridBlock dispatch:** Runtime layer routing between attention blocks (with KV cache) and linear-attention blocks (DeltaNet). The model config determines which layers use which mechanism.

**Qwen3.5-4B:** Loads natively (32 layers, head_dim=256, ffn=9216, MTP excluded — verified via the probe example above). The ~12.5 tok/s figure quoted in earlier revisions is the llama.cpp-FFI baseline, not evidence of native-path correctness. GPU acceleration for hybrid models is a future target.

## Known Limitations

1. **Phase 3 complete**: Non-matmul GPU kernels (SwiGLU, RMSNorm, RoPE, Softmax) implemented and integrated
2. **RoPTX version compatibility**: RoPE computed in pure Rust to avoid PTX version issues across drivers
3. **Remaining gap**: ~7x slower than llama.cpp GPU baseline after architecture simplification; optimization path under evaluation
4. **Hybrid model performance**: Qwen3.5-4B native DeltaNet reference incomplete (correction above); the ~12.5 tok/s figure is the FFI baseline, not a native-path measurement

## Resources

- **Source**: [`pesti-runner/src/`](./src/)
- **CUDA Kernels**: [`pesti-runner/src/kernel/`](./src/kernel/)
- **Transformer Implementation**: [`pesti-runner/src/transformer/`](./src/transformer/)
- **Hybrid Blocks**: [`pesti-runner/src/transformer/hybrid_block.rs`](./src/transformer/hybrid_block.rs)
- **MoE FFN**: [`pesti-runner/src/transformer/moe_ffn.rs`](./src/transformer/moe_ffn.rs)
- **Conformance Corpus**: [`conformance-corpus/`](../conformance-corpus/)

## License

AGPL-3.0-or-later (see root `LICENSE`)

---

*Last Updated: December 14, 2026 — claims audit: removed unsourced benchmarks, dead example commands, and stale "verified" claims; historical Week-25 results labeled as superseded*