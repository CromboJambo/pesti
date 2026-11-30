# GPU Correctness Fix — Spec

**Status**: In Progress  
**Priority**: P0 (blocks all GPU inference)  
**Created**: 2026-11-30  
**Model under test**: `conformance-corpus/qwen2.5-0.5b-instruct-q4_k_m.gguf`

## Problem

GPU inference produces garbage tokens while CPU produces coherent text. The "GPU" path is a hybrid: linear layers use CUDA GEMM via cuBLAS, but RoPE and attention are computed on CPU in Rust (`forward_gpu_manual`).

## Root Cause (Partially Fixed)

### Bug 1: cuBLAS Layout/Transpose Mismatch — FIXED

**Location**: `crates/pesti-runner/src/kernel/cuda_bridge.rs` — `gemm_f16_with_device_weights()` and `gemm_f16()`

**Issue**: The cuBLAS call was using wrong transpose/major-order parameters. cuBLAS is column-major but our data is row-major.

Original (wrong):
```rust
transa: CUBLAS_OP_N, transb: CUBLAS_OP_T,
m: n_out, n: m_batch, k: k_in,
lda: n_out, ldb: m_batch, ldc: n_out
```

Fixed:
```rust
transa: CUBLAS_OP_T, transb: CUBLAS_OP_N,
m: n_out, n: m_batch, k: k_in,
lda: k_in, ldb: k_in, ldc: n_out
```

**Verification**: Unit test `test_gemm_layout.rs` passes with max_diff=0.0. Linear precision test shows GPU GEMM now matches CPU within f16 precision (max_diff=2.7e-5 vs previous 0.116).

### Bug 2: Remaining Divergence — UNRESOLVED

Despite the GEMM fix, full model inference still produces garbage tokens with large divergence:
- Logits max_diff ~17 at step 0 (was ~19 before fix)
- Generated tokens are **identical before and after** the GEMM fix
- GPU text: `"（iaeraisψmoireardin..."` (garbage)
- CPU text: coherent English

**Key observation**: The tokens being identical before/after the GEMM fix suggests either:
1. The `generate_with_hook` → `forward_with_dispatch` path uses a different GEMM function than what was fixed
2. There's a caching issue (old binary not rebuilt)
3. Additional divergence sources dominate

## Architecture Context

### Model Config (Qwen2.5-0.5B)
- embed_dim: 896, num_layers: 24, num_heads: 14, num_kv_heads: 2 (GQA ratio 7:1)
- head_dim: 64, intermediate_dim: 4864, vocab_size: 151936
- GQA: each KV head serves 7 query heads

### GPU Path Data Flow
```
generate_with_hook()
  → forward_with_dispatch() [model.rs:3378]
    → forward_layers() or dispatch-based path
      → Linear::forward() [linear.rs]
        → GpuLinearLayer::forward()
          → cuda_bridge::gemm_f16_with_persistent_weights()
      → RoPE (computed on CPU)
      → Attention (computed on CPU via forward_gpu_manual)
```

### Key Files
| File | Role |
|------|------|
| `crates/pesti-runner/src/kernel/cuda_bridge.rs` | cuBLAS GEMM wrappers, weight upload |
| `crates/pesti-runner/src/kernel/linear.rs` | `GpuLinearLayer`, forward pass |
| `crates/pesti-runner/src/kernel/dispatch.rs` | Layer dispatch, attention routing |
| `crates/pesti-runner/src/transformer/model.rs` | `generate_with_hook`, `forward_with_dispatch` |
| `crates/pesti-runner/examples/test_gemm_layout.rs` | GEMM layout unit test (NEW) |
| `crates/pesti-runner/examples/diagnose_linear_precision.rs` | 3-way precision comparison |
| `crates/pesti-runner/examples/diagnose_gpu_cpu_divergence.rs` | Full model divergence test |

## Diagnostic Tools Available

All build with `--features cuda`:

```bash
# GEMM layout correctness (fast, no model load)
cargo run --release -p pesti-runner --example test_gemm_layout --features cuda

# Linear layer precision comparison (loads model)
cargo run --release -p pesti-runner --example diagnose_linear_precision --features cuda

# Full model divergence (loads model twice, slow)
timeout 120 cargo run --release -p pesti-runner --example diagnose_gpu_cpu_divergence --features cuda
```

## Investigation Checklist

### Step 1: Verify the Fix is Actually Being Used
- [ ] Force clean rebuild: `cargo clean -p pesti-runner && cargo build --release -p pesti-runner --features cuda`
- [ ] Trace which GEMM function `forward_with_dispatch` actually calls for each linear layer
- [ ] Check if there are other cuBLAS call sites with the same bug pattern (e.g., `gemm_f16_cublaslt`, output head projection)
- [ ] Add debug prints in `GpuLinearLayer::forward()` to confirm it's being called

### Step 2: Isolate Remaining Divergence Source
- [ ] Compare per-layer hidden states between CPU and GPU paths (not just final logits)
- [ ] Check if RoPE computation on CPU matches what the model expects
- [ ] Verify attention scores/masks are computed identically
- [ ] Check residual connections and layer norms for differences
- [ ] Verify KV cache write/read layout matches between CPU and GPU paths

### Step 3: Check Other GEMM Call Sites
- [ ] `gemm_f16_cublaslt` in cuda_bridge.rs — same layout bug?
- [ ] Output head projection (`apply_output_head`) — uses which GEMM?
- [ ] Any other cuBLAS calls in the codebase: `grep -rn 'blas.gemm\|cublas' crates/pesti-runner/src/`

### Step 4: Validate Fix
- [ ] `test_gemm_layout.rs` passes (already does)
- [ ] `diagnose_linear_precision.rs`: GPU vs CPU max_diff < 1e-3 for all layers
- [ ] `diagnose_gpu_cpu_divergence.rs`: matching prefix > 50% of tokens, coherent GPU text
- [ ] Full generation test: GPU produces same first 8 tokens as CPU

## Known Working Facts

✅ Token embeddings identical between CPU/GPU models (max_diff=0)  
✅ GEMM layout fix verified with unit test (max_diff=0.0)  
✅ Linear precision: GPU matches CPU within f16 tolerance after fix  
✅ CPU path produces coherent text  
✅ Model loads correctly on both paths  

## Known Issues / Gotchas

⚠️ The `generate_with_hook` hook receives `&logits`, not hidden states — the "hidden state comparison" in the diagnostic is actually comparing logits  
⚠️ For batch_size > 1, the cuBLAS output is column-major [n_out, m_batch] which needs transposing to row-major [m_batch, n_out]. Currently only batch_size=1 is tested.  
⚠️ The `upload_weights_to_gpu` function uploads f16 weights directly without transpose — this is correct given the fixed cuBLAS parameters  
⚠️ PTX architecture mismatch (sm_89 vs sm_120) causes `CUDA_ERROR_INVALID_PTX` for some kernels — deferred until correctness is resolved  

## Performance Context

This correctness fix is prerequisite for all GPU performance work:
- Flash Attention GEMM (committed `d94e514`) needs correct baseline to validate
- Chunked parallel prefill needs correct per-chunk results
- Delta-KV cache (validated on CPU) needs GPU validation
- 4K+ context optimization is the end goal but requires working GPU path first
