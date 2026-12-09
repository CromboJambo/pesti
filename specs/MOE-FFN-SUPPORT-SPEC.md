# MoE FFN Support Spec (Qwen4exp)

**Date**: 2026-12-09
**Status**: Implemented ✅
**Target Model**: Qwen3.8-Flash-Next (qwen4exp architecture)
**Related Specs**: GATED-DELTANET-INTEGRATION-SPEC.md

## 1. Executive Summary

The Qwen4exp model (Qwen3.8-Flash-Next) uses a **Mixture of Experts (MoE) FFN with shared experts** instead of the standard dense SwiGLU FFN that our current code expects. Every layer in the model — both Gated DeltaNet and Full Attention layers — uses MoE FFN.

**Key difference from Qwen3.5**:
- Qwen3.5: Standard dense FFN (`ffn_gate.weight`, `ffn_down.weight`, `ffn_up.weight`)
- Qwen4exp: MoE FFN with 512 routed experts + 1 shared expert per layer

**Impact on PESTI**: The current `load_delta_net_layer` function expects dense FFN tensors and will fail to load Qwen4exp models. We need to add MoE FFN tensor loading and forward pass support.

## 2. Architecture Reference

### 2.1 MoE FFN Tensor Layout (Qwen4exp)

Verified from actual GGUF file (`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S`):

**Routed experts (512 experts per layer):**
```
blk.{n}.ffn_gate_exps.weight   [n_ff_exp=2560, n_embd=640, n_expert=512]  — Gate projection per expert
blk.{n}.ffn_up_exps.weight     [n_ff_exp=2560, n_embd=640, n_expert=512]  — Up projection per expert
blk.{n}.ffn_down_exps.weight   [n_embd=640, n_ff_exp=2560, n_expert=512]  — Down projection per expert
```

**Shared expert (always active):**
```
blk.{n}.ffn_gate_shexp.weight  [n_ff_exp=2560, n_embd=640]  — Gate projection for shared expert
blk.{n}.ffn_up_shexp.weight    [n_ff_exp=2560, n_embd=640]  — Up projection for shared expert
blk.{n}.ffn_down_shexp.weight  [n_embd=640, n_ff_exp=2560]  — Down projection for shared expert
```

**Expert gating (router):**
```
blk.{n}.ffn_gate_inp.weight          [n_embd=640, n_expert=512]  — Router: maps input to expert scores
blk.{n}.ffn_gate_inp_shexp.weight    [n_embd=640]                — Shared expert gate (sigmoid)
```

**Note**: The GGUF dimension order is `[out, in, expert]` for the expert tensors. Our `Linear` struct expects `[out, in]`, so we need to handle the 3D layout during loading.

### 2.2 Forward Pass (from llama.cpp qwen4exp.cpp)

```
1. x_norm = attn_norm(x)  (or post_attention_norm for DeltaNet layers)
2. cur = x_norm

3. # Routed MoE FFN
   scores = ffn_gate_inp(cur)              → [batch, n_expert=512]
   top_k_indices = topk(scores, k=n_expert_used)
   expert_weights = softmax(scores[top_k])  (or gating mechanism)
   
   For each selected expert e:
     h_e = silu(ffn_gate_exps[e](cur)) * ffn_up_exps[e](cur)  → [batch, n_ff_exp]
     out_e = ffn_down_exps[e](h_e)                           → [batch, n_embd]
   
   moe_out = sum(expert_weights[i] * out_e[i])

4. # Shared expert (always active)
   shared_gate = sigmoid(ffn_gate_inp_shexp(cur))             → [batch, 1]
   h_shared = silu(ffn_gate_shexp(cur)) * ffn_up_shexp(cur)   → [batch, n_ff_exp]
   shared_out = ffn_down_shexp(h_shared)                      → [batch, n_embd]
   shared_out = shared_gate * shared_out

5. # Combine
   ffn_out = moe_out + shared_out
6. residual = x + ffn_out
```

### 2.3 Configuration Parameters (from GGUF header)

| Parameter | Value | Description |
|-----------|-------|-------------|
| n_expert | 512 | Total number of routed experts |
| n_expert_used | TBD | Number of experts selected per token (typically 8-64) |
| n_ff_exp | 2560 | FFN intermediate dimension per expert |
| n_embd | 640 | Model embedding dimension |

These need to be read from the GGUF header during model loading.

## 3. Implementation Plan

### Phase 1: MoE FFN Tensor Loading (Current)

**Goal**: Load all MoE FFN tensors from GGUF into memory structures.

**Deliverables**:
- Extend `LlamaConfig` with MoE parameters (`n_expert`, `n_expert_used`, `n_ff_exp`)
- Add MoE FFN tensor loading to `load_delta_net_layer` and `load_layer`:
  - Detect MoE vs dense FFN based on tensor presence
  - Load routed expert tensors (3D → handle in Linear or new MoELinear struct)
  - Load shared expert tensors
  - Load router weights (`ffn_gate_inp`)
  - Load shared expert gate (`ffn_gate_inp_shexp`)
- Update `HybridBlock` enum to support MoE FFN layers

**Tensor loading strategy**:
- Routed experts are stored as 3D tensors `[out, in, n_expert]`
- Option A: Store as `Vec<Linear>` (one Linear per expert) — simple but high overhead
- Option B: Store as contiguous buffer with expert index offset — memory efficient
- **Decision**: Start with Option A for correctness, optimize to Option B later

### Phase 2: MoE FFN Forward Pass

**Goal**: Implement the MoE FFN forward computation.

**Deliverables**:
- Router scoring and top-k expert selection
- Per-expert SwiGLU computation
- Expert output aggregation (weighted sum)
- Shared expert computation with sigmoid gate
- Combined output (moe_out + shared_out)

**Performance considerations**:
- 512 experts × 2560 intermediate dim = significant compute per token
- Only `n_expert_used` experts are active per token (sparse activation)
- CPU implementation first, CUDA optimization later

### Phase 3: Integration and Validation

**Goal**: Full Qwen4exp model loads and generates coherent text.

**Deliverables**:
- Load Qwen3.8-Flash-Next GGUF successfully
- Forward pass through all layers (DeltaNet + Attention + MoE FFN)
- Compare output logits against llama.cpp reference

## 4. Code Changes Required

### 4.1 `LlamaConfig` Extensions

```rust
// Add to LlamaConfig struct:
pub n_expert: Option<usize>,        // Total routed experts (None = dense FFN)
pub n_expert_used: Option<usize>,   // Experts selected per token
pub n_ff_exp: Option<usize>,        // FFN intermediate dim per expert
```

### 4.2 New `MoeFFNLayer` Struct

```rust
pub struct MoeFFNLayer {
    // Routed experts
    pub gate_exps: Vec<Linear>,     // [n_expert] Linear(n_embd → n_ff_exp)
    pub up_exps: Vec<Linear>,       // [n_expert] Linear(n_embd → n_ff_exp)
    pub down_exps: Vec<Linear>,     // [n_expert] Linear(n_ff_exp → n_embd)
    
    // Shared expert
    pub gate_shexp: Linear,         // Linear(n_embd → n_ff_exp)
    pub up_shexp: Linear,           // Linear(n_embd → n_ff_exp)
    pub down_shexp: Linear,         // Linear(n_ff_exp → n_embd)
    
    // Router
    pub gate_inp: Linear,           // Linear(n_embd → n_expert)
    pub gate_inp_shexp: Vec<f32>,   // [n_embd] shared expert gate
    
    // Config
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
}

impl MoeFFNLayer {
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        // 1. Router: scores = gate_inp(x) → top-k selection
        // 2. For each selected expert: SwiGLU computation
        // 3. Weighted sum of expert outputs
        // 4. Shared expert: sigmoid(gate_inp_shexp(x)) * SwiGLU(shared_expert(x))
        // 5. Return moe_out + shared_out
    }
}
```

### 4.3 `HybridBlock` Enum Update

```rust
pub enum HybridBlock {
    Attention(AttentionLayer),
    DeltaNet(DeltaNetLayer),
    Qwen35DeltaNet(Qwen35DeltaNetLayer),
    // New: MoE FFN can be attached to any block type
}
```

**Decision**: MoE FFN is not a separate block type — it replaces the FFN component within existing blocks. So `DeltaNetLayer` and `AttentionLayer` need an optional `moe_ffn` field instead of dense FFN weights.

### 4.4 Loading Path Changes

In `load_delta_net_layer`:
```rust
// Detect MoE vs dense FFN
let is_moe = weights.tensors.contains_key(&format!("{prefix}ffn_gate_exps.weight"));

if is_moe {
    // Load MoE FFN tensors
    let moe_ffn = load_moe_ffn(prefix, weights, config)?;
    // Build DeltaNetLayer with MoE FFN instead of dense FFN
} else {
    // Existing dense FFN loading path
}
```

## 5. Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| 3D tensor layout handling | Incorrect weight loading | Validate dimensions against GGUF header during load |
| Memory usage (512 experts × 3 tensors) | High VRAM/CPU memory | Use quantized storage (IQ4_NL, IQ3_XXS already in GGUF) |
| Forward pass performance | Slow inference | Sparse activation (only n_expert_used active), CUDA later |
| Router top-k selection correctness | Wrong experts selected | Validate against llama.cpp output |

## 6. Success Criteria

1. Qwen3.8-Flash-Next GGUF loads without errors
2. All MoE FFN tensors mapped correctly (dimensions verified)
3. Forward pass produces finite outputs (no NaN/Inf)
4. Output logits comparable to llama.cpp reference (Phase 3)

## 7. References

- llama.cpp qwen4exp.cpp: `src/models/qwen4exp.cpp` (MoE FFN implementation)
- Actual GGUF file: `/home/crombo/.local/share/strata/Strata-data/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-*`
- GATED-DELTANET-INTEGRATION-SPEC.md (related hybrid architecture spec)
