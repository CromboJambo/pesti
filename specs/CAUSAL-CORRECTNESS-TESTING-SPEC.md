# Causal Correctness Testing Spec

**Date**: 2026-12-09
**Status**: Proposed
**Inspiration**: Water Flow Path Dependency conversation — "Don't confuse causal consistency with causal correctness"
**Related Specs**: MOE-FFN-SPEC.md, GATED-DELTANET-INTEGRATION-SPEC.md

## 1. Executive Summary

pesti currently has 177 passing tests that verify **causal consistency**: the system behaves predictably, state transitions are well-defined, and the compiler enforces memory safety. But consistency is not correctness. A model can produce finite, non-NaN outputs through every layer while computing mathematically wrong attention weights or FFN activations.

This spec defines a testing strategy that moves from "does it run without crashing" to "is it actually computing what we think it's computing?" The core mechanism: **known-input/known-output comparison against reference implementations** (llama.cpp, mistral.rs) on identical GGUF files with fixed seeds.

### Consistency vs Correctness

| Dimension | Causal Consistency (have) | Causal Correctness (need) |
|-----------|--------------------------|---------------------------|
| Question answered | Does the system behave predictably? | Is it computing the RIGHT thing? |
| Failure mode caught | Crashes, panics, undefined behavior | Silently wrong numerical results |
| Test type | Unit tests, integration tests, property tests | Reference comparison tests |
| Current state | 177 passing tests | Not yet implemented |

## 2. Testing Strategy: Three Tiers

### Tier 1: Layer-Level Logit Comparison

**Goal**: Verify that each layer type (DeltaNet, Full Attention, MoE FFN) produces numerically correct outputs for known inputs.

**Method**:
1. Select a reference GGUF file with known-good behavior (Qwen3.5-4B or Qwen3.8-Flash-Next)
2. Generate reference layer outputs using llama.cpp's `llama_eval` with token-level logging enabled
3. Feed identical token IDs into pesti at the same layer boundary
4. Compare output tensors with tolerance thresholds

**Tolerance thresholds** (quantization-aware):
| Quantization | Max absolute diff | Max relative diff | Cosine similarity floor |
|--------------|-------------------|-------------------|-------------------------|
| F16/BF16 | 1e-4 | 1e-3 | 0.9999 |
| Q8_0 | 5e-3 | 5e-2 | 0.999 |
| IQ4_NL | 2e-2 | 2e-1 | 0.995 |
| IQ3_S | 5e-2 | 5e-1 | 0.990 |

**Implementation**:
```rust
// tests/causal_correctness/layer_comparison.rs
use pesti::model::{LlamaModel, LayerType};
use reference_impl::ReferenceEvaluator;

#[test]
fn test_deltanet_layer_logit_parity() {
    let gguf_path = "tests/fixtures/qwen3.5-4b-q8_0.gguf";
    let pesti_model = LlamaModel::load(gguf_path).unwrap();
    let reference = ReferenceEvaluator::new(gguf_path, "llama.cpp").unwrap();
    
    // Fixed input: token IDs [151644, 279, 824] ("<s> hello world")
    let input_tokens = &[151644u32, 279, 824];
    
    for layer_idx in 0..pesti_model.num_layers() {
        let pesti_out = pesti_model.eval_layer(layer_idx, input_tokens);
        let ref_out = reference.eval_layer(layer_idx, input_tokens);
        
        assert_tensor_close(&pesti_out, &ref_out, Tolerance::Q8_0);
    }
}
```

**Deliverables**:
- `tests/causal_correctness/` module with layer comparison tests
- Reference output generation script (wraps llama.cpp CLI)
- Tensor comparison utilities with quantization-aware tolerances
- Fixtures: 3 GGUF files at different quantization levels with pre-computed reference outputs

### Tier 2: Full-Sequence Logit Distribution Comparison

**Goal**: Verify that the complete forward pass through all layers produces a logit distribution that matches the reference implementation.

**Method**:
1. Load the same GGUF file in both pesti and llama.cpp
2. Run a fixed prompt through both (e.g., "The capital of France is")
3. Compare the full vocabulary logit vector at the final position
4. Compute: top-k overlap, KL divergence, cosine similarity of softmax distributions

**Acceptance criteria**:
- Top-10 token overlap ≥ 90% (same tokens in same relative order)
- KL divergence < 0.05 nats for Q8_0 and above
- Cosine similarity of softmax distributions > 0.999

**Why this matters**: Layer-level tests can pass while inter-layer interactions produce wrong results. Residual connections, layer normalization, and attention masking all interact in ways that only full-sequence comparison catches.

### Tier 3: Generation Quality Regression Testing

**Goal**: Detect regressions in generation quality that numerical tests might miss due to tolerance thresholds.

**Method**:
1. Maintain a suite of 50-100 fixed prompts with known "good" outputs
2. Generate completions with pesti using fixed seeds (temperature=0, deterministic)
3. Compare against reference completions using:
   - Exact token match rate (for temperature=0)
   - Perplexity on the reference completion
   - Semantic similarity (embedding-based) for non-deterministic comparisons

**Implementation**:
```rust
// tests/causal_correctness/generation_regression.rs
#[test]
fn test_generation_parity_temperature_zero() {
    let prompts = load_regression_prompts("tests/fixtures/regression_prompts.json");
    
    for prompt in &prompts {
        let pesti_gen = generate_deterministic(&model, &prompt.input, 64);
        let ref_gen = &prompt.reference_output;
        
        // At temperature=0, outputs should be identical or near-identical
        let match_rate = token_match_rate(&pesti_gen, ref_gen);
        assert!(match_rate >= prompt.min_match_rate, 
            "Prompt '{}' match rate {} < {}", 
            prompt.id, match_rate, prompt.min_match_rate);
    }
}
```

**Deliverables**:
- `tests/fixtures/regression_prompts.json` — 50+ prompts with reference outputs
- Generation comparison utilities
- CI integration: run Tier 1 on every PR, Tier 2 on merge to main, Tier 3 nightly

## 3. Reference Implementation Integration

### 3.1 llama.cpp as Primary Reference

llama.cpp is the de facto standard for GGUF inference and has the most mature implementations of all model architectures pesti targets.

**Integration approach**:
```bash
# Generate reference layer outputs
llama-cli -m model.gguf -p "test prompt" --log-format jsonl \
  --verbose-prompt --output-token-count 16 \
  2> reference_layer_outputs.jsonl

# Generate reference full-sequence logits
llama-perplexity -m model.gguf -f test_prompt.txt \
  --output-json reference_logits.json
```

**Wrapping for tests**:
```rust
// tests/causal_correctness/reference.rs
pub struct LlamaCppReference {
    binary_path: PathBuf,
    model_path: PathBuf,
}

impl LlamaCppReference {
    pub fn eval_layer(&self, layer_idx: usize, tokens: &[u32]) -> Result<Tensor> {
        // Spawn llama.cpp with layer logging enabled
        // Parse JSONL output to extract layer activations
        todo!()
    }
    
    pub fn full_sequence_logits(&self, prompt: &str) -> Result<Vec<f32>> {
        // Run full forward pass, extract final position logits
        todo!()
    }
}
```

### 3.2 mistral.rs as Secondary Reference

mistral.rs provides an independent Rust implementation for cross-validation. If pesti and llama.cpp agree but mistral.rs disagrees (or vice versa), that's a signal to investigate which interpretation of the model architecture is correct.

**Use case**: Architecture ambiguity resolution. When a GGUF file has unusual tensor layouts or naming conventions, comparing against two independent implementations helps determine the intended computation.

## 4. Test Fixture Management

### 4.1 Required Fixtures

| Fixture | Purpose | Size estimate | Source |
|---------|---------|---------------|--------|
| qwen3.5-4b-q8_0.gguf | Primary test model (DeltaNet + Attention) | ~2.5GB | HuggingFace |
| qwen3.8-flash-next-iq3_s.gguf | MoE FFN test model | ~1.5GB | Strata models |
| tinyllama-1.1b-q4_k_m.gguf | Fast CI model (dense FFN baseline) | ~700MB | HuggingFace |
| reference_outputs/ | Pre-computed reference tensors | ~500MB | Generated via llama.cpp |
| regression_prompts.json | 50+ prompts with reference outputs | ~100KB | Curated |

### 4.2 CI Strategy

- **PR checks**: Tier 1 on tinyllama only (fast, < 5 min)
- **Merge to main**: Tier 1 + Tier 2 on qwen3.5-4b-q8_0
- **Nightly**: Full suite including Tier 3 generation regression
- **Model architecture changes**: Manual trigger for full comparison against all reference models

## 5. Failure Diagnosis Protocol

When a causal correctness test fails, the diagnosis protocol is:

1. **Isolate the layer**: Binary search through layers to find where divergence first exceeds tolerance
2. **Check tensor loading**: Verify dimensions and values of loaded weights match GGUF header
3. **Compare intermediate activations**: Dump activations at each sub-layer (norm → attention/FFN → residual)
4. **Cross-reference with llama.cpp source**: Read the reference implementation for that layer type
5. **Document the finding**: Add to `docs/causal-correctness-findings.md` with root cause and fix

This protocol turns test failures into architectural learning — each failure is an opportunity to verify our understanding of the model computation.

## 6. Success Criteria

1. Tier 1 tests pass for all three layer types (DeltaNet, Full Attention, MoE FFN) on Qwen3.5-4B
2. Tier 2 full-sequence comparison shows top-10 overlap ≥ 90% and KL divergence < 0.05
3. Tier 3 generation regression suite has 50+ prompts with documented reference outputs
4. CI integration: automated reference comparison on PRs and merges
5. At least one architectural misunderstanding discovered and corrected through this process (the real test of whether the testing strategy works)

## 7. Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Reference outputs are slow to generate | Development friction | Pre-compute and cache; regenerate only when model/architecture changes |
| Tolerance thresholds too strict for quantization | False failures | Quantization-aware tolerances (Table in §2); start loose, tighten as confidence grows |
| llama.cpp behavior is itself wrong for edge cases | Chasing ghosts | Cross-validate with mistral.rs; document ambiguities |
| Test fixtures become stale as models evolve | Wasted effort | Focus on architecture-level correctness, not model-specific quirks |

## 8. Relationship to Existing Tests

The 177 existing tests are **not replaced** — they're the consistency foundation. Causal correctness testing sits on top:

```
Existing tests (consistency):
├── Unit tests: individual functions produce expected outputs for simple inputs
├── Integration tests: model loads, forward pass runs, no NaN/Inf
└── Property tests: output shape invariants, monotonicity properties

Causal correctness tests (new):
├── Tier 1: Layer-level logit parity with reference implementation
├── Tier 2: Full-sequence logit distribution comparison
└── Tier 3: Generation quality regression testing
```

The consistency tests answer "is the machine behaving within defined structural constraints?" The correctness tests answer "do those constraints represent the right problem?"

## 9. References

- Water Flow Path Dependency conversation (ChatGPT, 2026-12-09): "Don't confuse causal consistency with causal correctness"
- llama.cpp source: `src/models/qwen3.cpp`, `src/models/qwen4exp.cpp` (reference implementations)
- mistral.rs: Independent Rust reference for cross-validation
- Existing pesti tests: 177 passing (consistency foundation)
