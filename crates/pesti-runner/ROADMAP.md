# pesti-runner: Inference Engine Roadmap

*Module: `pesti-runner/` — Main inference engine, GPU dispatch, transformer layers*

[← Back to main roadmap](../ROADMAP.md)

## Current State (Week 49)

Working GPU inference path for Qwen2.5-0.5B-Instruct with fused attention kernel and F16 compute. **Hybrid architecture support (Gated DeltaNet + MoE FFN) implemented and verified on Qwen3.5-4B.**
Numerical conformance validated vs llama.cpp reference outputs at all sequence lengths tested.

**Throughput:** pesti-runner: ~73 tok/s (Qwen2.5-0.5B-Instruct-Q4_K_M, RTX 3070 Ti) after architecture simplification. Hybrid DeltaNet/MoE: ~12.5 tok/s on Qwen3.5-4B (CPU path, RTX 3070 Ti).

### Working Features
- ✅ Transformer layer forward pass (attention + FFN)
- ✅ KV cache with autoregressive generation
- ✅ GQA attention (grouped query, per-head computation)
- ✅ RoPE positional embeddings (pure Rust, no PTX dependency)
- ✅ RMSNorm, SwiGLU activation
- ✅ GPU dispatch layer with CPU fallback counter
- ✅ Per-layer capture for debugging/verification
- ✅ F16 GPU inference via cuBLAS Hgemm
- ✅ Trait-based linear layer integration (`new_linear_layer()` factory)
- ✅ Non-matmul GPU kernels: SwiGLU, RMSNorm, RoPE, Softmax
- ✅ GPU weight caching via lazy upload
- ✅ **Gated DeltaNet linear attention layers** — conformant vs llama.cpp reference (max Δ ~1e-4)
- ✅ **MoE FFN implementation** — router scoring, top-K expert selection, shared expert gating
- ✅ **HybridBlock dispatch** — runtime layer routing between attention and linear-attention blocks
- ✅ **Qwen3.5 hybrid model support** — GGUF tensor mapping + inference verified

### Known Issues
| Issue | Status | Impact |
|-------|--------|--------|
| pesti-safetensors: 4 failing tests (Q4_K/Q5_K/Q6_K dequant + config) | Open | Can't fully validate quantized model loading via safetensors path |
| Hybrid model GPU acceleration | Planned | Qwen3.5-4B runs at ~12.5 tok/s on CPU path; GPU acceleration for DeltaNet/MoE blocks is next priority |

## Upcoming Work

### Optimization Path Decision (Week 49)
GEMM compute at practical optimum via plain cuBLAS. Evaluating optimization targets:
- [ ] Profile GEMM vs attention kernel time split at production sequence lengths
- [ ] KV cache quantization (Q4_K) to reduce memory bandwidth bottleneck
- [ ] Spike: TMA descriptors for async prefetching
- [ ] **GPU acceleration for hybrid models** — DeltaNet and MoE FFN CUDA kernels

## Architecture Notes

### GPU Dispatch Path
```rust
forward_with_dispatch() 
  → dispatch_gemm()        // CUTLASS GEMM via cudarc
  → attention_forward()    // Fused QKV+attention+output kernel
  → rmsnorm_gpu()          // CUDA kernel
  → swiglu_forward()       // CUDA kernel
```

### Hybrid Block Dispatch
```rust
forward_hybrid_layer(layer_idx) 
  → if is_recurrent_layer(layer_idx):
      delta_net_forward()  // Gated DeltaNet linear attention
    else:
      attention_forward()  // Standard GQA attention with KV cache
  → moe_ffn_forward()      // MoE FFN with router + top-K experts
```

### Known Failure Modes (Module-Specific)
- **CUDA synchronization:** `cuStreamSynchronize` is a no-op under `CU_CTX_SCHED_AUTO`. Use `cuda_shim::stream_synchronize` (event-based).
- **Kernel stack arrays:** Bounds, not dynamic allocation. Indexing past MAX_SEQ causes silent corruption.
- **Numerical stability at scale:** Softmax overflow manifests at seq=4096+. Always test long sequences.

## References
- [Main roadmap](../ROADMAP.md) — Project-level goals and completed work
- [Detailed phase work](../docs/ROADMAP.md) — Week-by-week optimization analysis
- [Architecture refactor spec](../docs/REFACTOR_SPEC.md) — Phase deliverables and conformance requirements
- [EDR-007: Fused Attention Kernel Correctness Fix](../docs/FUSED-ATTENTION-FIX.md)
- [Week 17 GPU e2e correctness results](../docs/history/WEEK_17_GPU_E2E_CORRECTNESS.md)
- [CUDA synchronization root cause analysis](../docs/CUDA_SYNC_ROOT_CAUSE.md)

---
*Updated: December 9, 2026 — Hybrid architecture support (Gated DeltaNet + MoE FFN); Qwen3.5-4B inference verified*