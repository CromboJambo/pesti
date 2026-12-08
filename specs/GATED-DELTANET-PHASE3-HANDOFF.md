# Gated DeltaNet Phase 3 Handoff Prompt

## Context

You are continuing work on PESTI's Gated DeltaNet integration for Qwen3.8-27B (hybrid attention model). Phases 1 and 2 are complete and validated. Your task is **Phase 3: Hybrid Model Integration** — wiring the Gated DeltaNet layers into the actual model pipeline so Qwen3.8-27B can load from GGUF and generate text.

## Current State (as of 2026-12-08)

**Working directory**: `/home/crombo/projects/active/pesti`
**Remote GPU target**: `crombo@192.168.50.163:~/projects/active/pesti/` (ftw3, RTX 3070 Ti, sm_86)
**Sync method**: `rsync -az --exclude='target/' --exclude='.git/' ./ crombo@192.168.50.163:~/projects/active/pesti/`

**Latest commit**: `cb41c06` (spec update)
**Phase 2 complete at**: `72eab86` (VRAM state management)

**Validation status** — all passing on ftw3:
```
CUDA_CACHE_DISABLE=1 cargo test -p pesti-runner --features cuda --test gated_deltanet_validation
# 4/4 tests pass, max diff < 1e-5 vs CPU reference
```

## What's Already Built (Phases 1-2)

### Phase 1: CPU Reference (`ba071da`)
- `crates/pesti-runner/src/transformer/gated_deltanet.rs` — full GatedDeltaNetLayer
  - Projections: q, k, v, o, alpha (decay gate), beta (write gate)
  - Recurrent state: `Vec<f32>` [n_qk_heads × d_state × d_head], updated in-place
  - L2 normalization for k, q vectors
  - 12/12 unit tests passing

### Phase 2: CUDA Kernel (`f11856e` → `72eab86`)
- `crates/pesti-runner/src/kernel/gated_deltanet_cuda.rs`:
  - `GatedDeltaNetKernel` — loads PTX/CUBIN, launches multi-head delta rule update
  - `GatedDeltaNetCudaState` — persistent VRAM state manager:
    - `new(stream, n_heads, d_state, d_head)` — allocates state + temp buffers once
    - `decode_step(&alpha, &beta, &k, &v)` — upload params, launch kernel in-place
    - `reset_state()` — zero out recurrent state
    - `read_state()` — D2H copy for validation
    - `vram_usage_bytes()` — memory footprint reporting
- `crates/pesti-runner/src/kernel/ptx/gated_deltanet_update.ptx` — multi-head PTX kernel
  - Grid(n_heads,1,1), Block(d_head,d_state) per head
  - Thread(tx=j, ty=i) in block(bx=h) computes S[h][i][j]
  - Math: `S[h][i][j] = alpha[h][i]*S[h][i][j] + beta[h][i]*k[h][i]*v[h][j]`
- `crates/pesti-runner/src/kernel/ptx/gated_deltanet_update.cubin` — pre-compiled for sm_86
- Zero-spill verified (stack=0, local=0), 49 kernels in baseline

## Phase 3 Objectives (from spec)

**Goal**: Full Qwen3.8-27B model loading and inference through PESTI.

### Deliverables

1. **`crates/pesti-runner/src/transformer/hybrid_block.rs`** — hybrid layer scheduling
   - `HybridBlock` struct representing one group of [3×DeltaNet + 1×Attention]
   - Forward pass routing between DeltaNet and Attention layers
   - Shared residual stream management

2. **GGUF weight loading for Gated DeltaNet tensors**
   - Update `crates/pesti-gguf/src/format_inference.rs` to recognize `qwen3_5` architecture tag
   - Tensor name mapping for Gated DeltaNet projections (see expected names below)

3. **Model config parsing for hybrid architectures**
   - New `AttentionType` enum: `Standard`, `GatedDeltaNet`, `Hybrid`
   - Layer type specification in model config

### Expected GGUF Tensor Names (from llama.cpp GATED_DELTA_NET PR)

```
blk.{layer}.dt_proj.weight       → Time step projection
blk.{layer}.in_proj_qkvz.weight  → Fused QKVZ projection
blk.{layer}.out_proj.weight      → Output projection
blk.{layer}.conv1d.weight        → Convolution (if present)
```

**IMPORTANT**: Verify actual tensor names by inspecting the real GGUF file when available. The names above are from llama.cpp PR #19504 and may differ in unsloth's export.

### Qwen3.8-27B Architecture Reference

```
64 layers = 16 groups × [DeltaNet → FFN]×3 + [Gated Attention → FFN]

Per group (4 layers):
  Layer 0: Gated DeltaNet
  Layer 1: SwiGLU FFN
  Layer 2: Gated DeltaNet
  Layer 3: SwiGLU FFN
  Layer 4: Gated DeltaNet
  Layer 5: SwiGLU FFN
  Layer 6: Gated Attention (standard + σ-gate)
  Layer 7: SwiGLU FFN

Gated DeltaNet params:
  n_qk_heads = 16, n_v_heads = 48, d_head = 128, d_state = 128
  State per layer: 16 × 128 × 128 = 262,144 floats (~1 MB bf16)
  Total recurrent state (48 layers): ~48 MB bf16

Gated Attention params:
  n_q_heads = 24, n_kv_heads = 4 (6:1 GQA), d_head = 256, σ-gate = yes
```

## Validation Plan for Phase 3

1. Load unsloth/Qwen3.8-27B-GGUF and verify all tensors mapped correctly
2. Forward pass on a short prompt (e.g., "Hello") — compare logits against llama.cpp output
3. Verify recurrent state persists correctly across tokens (autoregressive mode)
4. Test with both CPU reference path and CUDA kernel path

## Known Pitfalls & Gotchas

### CUDA/PTX
- **Stale CUBIN is a real risk**: Always recompile CUBIN after PTX changes. Size check is a reliable indicator (multi-head = 3880 bytes, single-head = 3752 bytes).
- **CUDA_CACHE_DISABLE=1**: Required for tests to pick up new CUBIN/PTX. Without it, cached JIT can mask changes.
- **DevicePtr trait**: Must import from `cudarc::driver` to call `.device_ptr(stream)` on CudaSlice. Returns `(CuDevicePtr, usize)` tuple.
- **DriverError**: Newtype over `sys::CUresult`, NOT an enum. Construct as `DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE)`.
- **Default stream**: Use `std::ptr::null_mut()` (legacy default), not `sys::CUstream(0)` (invalid syntax).
- **CUBIN-first loading**: Kernel wrapper tries `.cubin` first via `Path::with_extension("cubin")`, falls back to PTX JIT.

### Testing
- **Deterministic data**: Use XorShift PRNG for reproducible test data (see existing validation tests).
- **Tolerance scaling**: For multi-step autoregressive tests, scale tolerance with step count: `1e-5 * (step + 1)`.
- **Non-CUDA builds**: Test files need `#[cfg(not(feature = "cuda"))]` fallback modules.

### Build
- **Feature gating**: CUDA-specific code must be behind `#[cfg(feature = "cuda")]` for non-CUDA builds to work.
- **Pre-existing failure**: `candle_bridge::tests::test_gemm_identity` fails with PTX version error — unrelated to GatedDeltaNet, was failing before Phase 2.

## Environment Details

- **GPU**: NVIDIA GeForce RTX 3070 Ti, compute capability 8.6 (sm_86), driver 580.196.07
- **CUDA toolkit**: CUDA 13.5 (V13.5.37) at `/opt/cuda/` on ftw3
- **PTX constraints**: `.version 8.7` max supported by driver, `.target sm_86` must match GPU
- **Build command**: `cargo build -p pesti-runner --features cuda`
- **Test command**: `CUDA_CACHE_DISABLE=1 cargo test -p pesti-runner --features cuda --test gated_deltanet_validation`
- **PTX compile**: `ptxas -arch=sm_86 kernel.ptx -o kernel.cubin`
- **Spill check**: `python3 tools/check_ptx_spills.py` (check), `--update-baseline` (add new kernels)

## Key Files to Reference

| File | Purpose |
|------|---------|
| `specs/GATED-DELTANET-INTEGRATION-SPEC.md` | Full spec with Phase 3 details |
| `crates/pesti-runner/src/transformer/gated_deltanet.rs` | CPU reference layer (Phase 1) |
| `crates/pesti-runner/src/kernel/gated_deltanet_cuda.rs` | CUDA kernel + state manager (Phase 2) |
| `crates/pesti-runner/tests/gated_deltanet_validation.rs` | Validation tests (4 passing) |
| `crates/pesti-runner/src/cuda_shim.rs` | CUDA module/function loading, launch_kernel helper |
| `crates/pesti-runner/src/kernel/cuda_bridge.rs` | get_bridge(), context(), stream() accessors |
| `tools/check_ptx_spills.py` | Zero-spill verification tool |

## Success Criteria for Phase 3

1. Qwen3.8-27B GGUF loads with all tensors mapped (no missing/unknown tensors)
2. Forward pass produces logits matching llama.cpp within acceptable tolerance
3. Recurrent state persists correctly across autoregressive tokens
4. Both CPU and CUDA paths produce consistent results

## Next Steps After Phase 3

- **Phase 4**: Wire DeltaKvCache to the 16 Gated Attention layers (hybrid-aware tuning)
- **Phase 5**: Performance validation on ftw3 (≥ 3 tok/s at 2048 ctx, ≤ 7.5 GB VRAM)
