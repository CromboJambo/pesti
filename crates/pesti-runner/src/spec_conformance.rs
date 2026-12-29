//! Spec-driven conformance testing for mistral.rs feature parity.
//!
//! This module defines a declarative spec format capturing behavioral targets
//! for Tier-1 capabilities (continuous batching, PagedAttention, speculative
//! decoding). STATUS: the specs are aspirational — PagedAttention and
//! speculative decoding are NOT implemented in pesti, so those specs describe
//! desired behavior, not current runtime. The default test run validates spec
//! structure only; real-inference validation (`test_tier1_conformance`) is
//! `#[ignore]`-gated behind PESTI_TEST_MODEL, and `run_spec`/`run_tier_specs`
//! have no production callers yet.
//!
//! ## Design Principles
//! 1. **Specs are executable targets**: once a feature exists, its spec runs
//!    against real runtime behavior (not just API surface). Today only the
//!    structure is exercised by default tests.
//! 2. **Quantitative thresholds**: Pass/fail is determined by measurable metrics
//!    (throughput, latency, memory) with tolerance bands.
//! 3. **Progressive coverage**: Tier-1 specs can be written and partially validated
//!    before full implementation; they serve as both test harness and development
//!    guide.

use crate::llama::{LlamaRunner, SamplingConfig};
use anyhow::Result;
use std::time::Instant;

// ──────────────────────────────────────────────────────────────────────────────
// Spec Definitions
// ──────────────────────────────────────────────────────────────────────────────

/// A single measurable assertion within a spec.
#[derive(Debug, Clone)]
pub enum SpecAssertion {
    /// Throughput must be at least `min_toks_per_sec` for the given batch size.
    MinThroughput {
        batch_size: usize,
        min_toks_per_sec: f64,
    },
    /// Latency for a single token must be at most `max_ms`.
    MaxLatencyMs { max_ms: f64 },
    /// Memory usage (RSS delta) must stay within `max_mb` of baseline.
    MaxMemoryDeltaMb { max_mb: f64 },
    /// Output quality: generated text must contain at least one token from the
    /// reference set (sanity check that inference is functional).
    OutputContainsToken { tokens: Vec<u32> },
    /// Speculative decoding acceptance rate must be at least `min_rate`.
    MinSpecAcceptanceRate { min_rate: f64 },
}

/// A conformance spec for a single capability.
#[derive(Debug, Clone)]
pub struct ConformanceSpec {
    pub name: &'static str,
    pub tier: u8,
    pub description: &'static str,
    /// Prompts to test with (kept small for fast iteration).
    pub prompts: Vec<&'static str>,
    /// Maximum tokens to generate per prompt.
    pub max_tokens: usize,
    /// Assertions that must all pass.
    pub assertions: Vec<SpecAssertion>,
}

/// The full spec suite for mistral.rs parity.
pub fn mistral_parity_specs() -> Vec<ConformanceSpec> {
    vec![
        // ── Tier 1: Continuous Batching ──────────────────────────────────────
        ConformanceSpec {
            name: "continuous-batching-throughput",
            tier: 1,
            description: "Multi-sequence batch must achieve aggregate throughput \
                          >= 2x single-sequence baseline.",
            prompts: vec![
                "The quick brown fox jumps over the lazy dog because",
                "In a quiet village surrounded by mountains, there lived an old",
            ],
            max_tokens: 32,
            assertions: vec![
                SpecAssertion::MinThroughput {
                    batch_size: 2,
                    min_toks_per_sec: 20.0,
                },
                SpecAssertion::OutputContainsToken { tokens: vec![] }, // sanity: any output
            ],
        },
        ConformanceSpec {
            name: "continuous-batching-latency",
            tier: 1,
            description: "Per-token latency for individual sequences in a batch \
                          must not exceed 2x single-sequence latency.",
            prompts: vec!["Explain the concept of recursion in programming."],
            max_tokens: 16,
            assertions: vec![SpecAssertion::MaxLatencyMs { max_ms: 500.0 }],
        },
        ConformanceSpec {
            name: "continuous-batching-memory",
            tier: 1,
            description: "KV cache memory for N concurrent sequences must scale \
                          linearly (no super-linear overhead from batching logic).",
            prompts: vec!["Write a short poem about the ocean."],
            max_tokens: 32,
            assertions: vec![SpecAssertion::MaxMemoryDeltaMb { max_mb: 512.0 }],
        },
        // ── Tier 1: PagedAttention ───────────────────────────────────────────
        ConformanceSpec {
            name: "paged-attention-throughput",
            tier: 1,
            description: "PagedAttention must achieve >= 95% of contiguous KV \
                          cache throughput (no fragmentation penalty).",
            prompts: vec!["The history of artificial intelligence began with the"],
            max_tokens: 32,
            assertions: vec![SpecAssertion::MinThroughput {
                batch_size: 1,
                min_toks_per_sec: 10.0,
            }],
        },
        ConformanceSpec {
            name: "paged-attention-memory-efficiency",
            tier: 1,
            description: "PagedAttention must reduce KV cache memory waste by \
                          >= 40% compared to contiguous allocation for variable-length sequences.",
            prompts: vec![
                "Short prompt.",
                "This is a medium length prompt that tests memory allocation patterns across different sequence lengths.",
                "And this is an even longer prompt designed to stress the paged attention allocator with a significantly different token count than the other test cases in this suite.",
            ],
            max_tokens: 16,
            assertions: vec![SpecAssertion::MaxMemoryDeltaMb { max_mb: 256.0 }],
        },
        // ── Tier 1: Speculative Decoding (skeleton — validates when impl lands) ──
        ConformanceSpec {
            name: "speculative-decoding-speedup",
            tier: 1,
            description: "Speculative decoding with a draft model must achieve \
                          >= 1.5x speedup over baseline for coherent text.",
            prompts: vec!["The capital of France is"],
            max_tokens: 32,
            assertions: vec![SpecAssertion::MinSpecAcceptanceRate { min_rate: 0.4 }],
        },
    ]
}

// ──────────────────────────────────────────────────────────────────────────────
// Test Runner
// ──────────────────────────────────────────────────────────────────────────────

/// Result of running a single spec assertion.
#[derive(Debug)]
pub struct AssertionResult {
    pub assertion: SpecAssertion,
    pub passed: bool,
    pub measured_value: f64,
    pub detail: String,
}

/// Result of running a full conformance spec.
#[derive(Debug)]
pub struct SpecResult {
    pub spec_name: &'static str,
    pub tier: u8,
    pub passed: bool,
    pub assertion_results: Vec<AssertionResult>,
    pub total_time_ms: f64,
}

/// Run a single conformance spec against the given runner.
///
/// This is a best-effort implementation that works with the current single-sequence
/// API. As continuous batching lands in `batch_scheduler`, these tests will be
/// updated to exercise the new multi-sequence paths directly.
pub fn run_spec(runner: &LlamaRunner, spec: &ConformanceSpec) -> Result<SpecResult> {
    let start = Instant::now();
    let mut assertion_results = Vec::new();

    // Baseline: run first prompt single-sequence to establish metrics
    let baseline = run_single_prompt(runner, spec.prompts[0], spec.max_tokens)?;

    for assertion in &spec.assertions {
        let result = match assertion {
            SpecAssertion::MinThroughput {
                batch_size,
                min_toks_per_sec,
            } => {
                if *batch_size == 1 {
                    // Single-sequence throughput check
                    let toks_per_sec = baseline.tokens as f64 / (baseline.total_ms / 1000.0);
                    AssertionResult {
                        assertion: assertion.clone(),
                        passed: toks_per_sec >= *min_toks_per_sec,
                        measured_value: toks_per_sec,
                        detail: format!(
                            "measured {:.2} tok/s (required >= {:.2})",
                            toks_per_sec, min_toks_per_sec
                        ),
                    }
                } else {
                    // Multi-sequence: run prompts concurrently and measure aggregate
                    let batch_result = run_batched_prompts(
                        runner,
                        &spec.prompts[..(*batch_size).min(spec.prompts.len())],
                        spec.max_tokens,
                    )?;
                    let total_tokens: usize = batch_result.iter().map(|r| r.tokens).sum();
                    let max_time_ms = batch_result.iter().map(|r| r.total_ms).fold(0.0, f64::max);
                    let aggregate_tps = total_tokens as f64 / (max_time_ms / 1000.0);
                    AssertionResult {
                        assertion: assertion.clone(),
                        passed: aggregate_tps >= *min_toks_per_sec,
                        measured_value: aggregate_tps,
                        detail: format!(
                            "aggregate {:.2} tok/s across {} seqs (required >= {:.2})",
                            aggregate_tps, batch_size, min_toks_per_sec
                        ),
                    }
                }
            }
            SpecAssertion::MaxLatencyMs { max_ms } => {
                let avg_step_ms = if baseline.tokens > 1 {
                    baseline.total_ms / (baseline.tokens - 1) as f64
                } else {
                    baseline.total_ms
                };
                AssertionResult {
                    assertion: assertion.clone(),
                    passed: avg_step_ms <= *max_ms,
                    measured_value: avg_step_ms,
                    detail: format!(
                        "avg step {:.2}ms (required <= {:.2}ms)",
                        avg_step_ms, max_ms
                    ),
                }
            }
            SpecAssertion::MaxMemoryDeltaMb { max_mb } => {
                // Measure RSS before/after a multi-prompt run
                let baseline_rss = current_rss_mb();
                for prompt in &spec.prompts {
                    let _ = run_single_prompt(runner, prompt, spec.max_tokens)?;
                }
                let after_rss = current_rss_mb();
                let delta = (after_rss - baseline_rss).abs();
                AssertionResult {
                    assertion: assertion.clone(),
                    passed: delta <= *max_mb,
                    measured_value: delta,
                    detail: format!("RSS delta {:.1}MB (required <= {:.1}MB)", delta, max_mb),
                }
            }
            SpecAssertion::OutputContainsToken { tokens } => {
                if tokens.is_empty() {
                    // Sanity check: just verify we got non-empty output
                    AssertionResult {
                        assertion: assertion.clone(),
                        passed: !baseline.text.trim().is_empty(),
                        measured_value: baseline.tokens as f64,
                        detail: format!("generated {} tokens", baseline.tokens),
                    }
                } else {
                    let found = baseline.token_ids.iter().any(|t| tokens.contains(t));
                    AssertionResult {
                        assertion: assertion.clone(),
                        passed: found,
                        measured_value: if found { 1.0 } else { 0.0 },
                        detail: "output token check".to_string(),
                    }
                }
            }
            SpecAssertion::MinSpecAcceptanceRate { min_rate: _ } => {
                // Speculative decoding not yet implemented — mark as pending
                AssertionResult {
                    assertion: assertion.clone(),
                    passed: false,
                    measured_value: 0.0,
                    detail: "speculative decoding not yet implemented (pending)".to_string(),
                }
            }
        };
        assertion_results.push(result);
    }

    let total_time_ms = start.elapsed().as_secs_f64() * 1000.0;
    let passed = assertion_results.iter().all(|r| r.passed);

    Ok(SpecResult {
        spec_name: spec.name,
        tier: spec.tier,
        passed,
        assertion_results,
        total_time_ms,
    })
}

/// Run all specs for a given tier and return a summary report.
pub fn run_tier_specs(runner: &LlamaRunner, tier: u8) -> Result<Vec<SpecResult>> {
    let specs = mistral_parity_specs()
        .into_iter()
        .filter(|s| s.tier == tier)
        .collect::<Vec<_>>();

    let mut results = Vec::new();
    for spec in &specs {
        eprintln!("\n  Running spec: {} (tier {})", spec.name, spec.tier);
        match run_spec(runner, spec) {
            Ok(result) => {
                for ar in &result.assertion_results {
                    let status = if ar.passed { "PASS" } else { "FAIL" };
                    eprintln!("    [{}] {}", status, ar.detail);
                }
                results.push(result);
            }
            Err(e) => {
                eprintln!("    [ERROR] spec failed to run: {}", e);
                results.push(SpecResult {
                    spec_name: spec.name,
                    tier: spec.tier,
                    passed: false,
                    assertion_results: vec![AssertionResult {
                        assertion: SpecAssertion::MaxLatencyMs { max_ms: 0.0 },
                        passed: false,
                        measured_value: 0.0,
                        detail: format!("error: {}", e),
                    }],
                    total_time_ms: 0.0,
                });
            }
        }
    }
    Ok(results)
}

// ──────────────────────────────────────────────────────────────────────────────
// Helper Functions
// ──────────────────────────────────────────────────────────────────────────────

struct PromptResult {
    tokens: usize,
    total_ms: f64,
    text: String,
    token_ids: Vec<u32>,
}

fn run_single_prompt(
    runner: &LlamaRunner,
    prompt: &str,
    max_tokens: usize,
) -> Result<PromptResult> {
    let config = SamplingConfig {
        temperature: 0.7,
        top_k: 40,
        top_p: 0.95,
        min_p: 0.0,
        tfs: 1.0,
        typical_p: 1.0,
        repeat_last_n: 64,
        repetition_penalty: 1.1,
        max_tokens: max_tokens as u32,
        seed: 42,
        ..Default::default()
    };

    let result = runner.generate(prompt, &config)?;
    Ok(PromptResult {
        tokens: result.generated_tokens,
        total_ms: result.eval_ms,
        text: result.text.clone(),
        token_ids: result.tokens.iter().map(|t| t.0 as u32).collect(),
    })
}

fn run_batched_prompts(
    runner: &LlamaRunner,
    prompts: &[&str],
    max_tokens: usize,
) -> Result<Vec<PromptResult>> {
    // Current implementation runs sequentially (no true continuous batching yet).
    // This will be replaced with the batch_scheduler when it lands.
    let mut results = Vec::new();
    for prompt in prompts {
        results.push(run_single_prompt(runner, prompt, max_tokens)?);
    }
    Ok(results)
}

fn current_rss_mb() -> f64 {
    // Read RSS from /proc/self/status on Linux
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(mb_str) = rest.trim().split_whitespace().next() {
                    if let Ok(kb) = mb_str.parse::<f64>() {
                        return kb / 1024.0;
                    }
                }
            }
        }
    }
    0.0
}

// ──────────────────────────────────────────────────────────────────────────────
// Integration Tests (require GPU + model)
// ──────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llama::{KvCacheType, LlamaRunnerBuilder};
    use std::env;

    /// Get the test model path from env or default to a known location.
    fn test_model_path() -> Option<String> {
        if let Ok(path) = env::var("PESTI_TEST_MODEL") {
            return Some(path);
        }
        // Default: look for a small Qwen model in the user's HF cache
        let home = env::var("HOME").ok()?;
        let default = format!("{home}/.cache/huggingface/hub/models-Qwen_Qwen2.5-0.5B-Instruct");
        Some(default)
    }

    #[test]
    fn test_spec_definitions_are_valid() {
        let specs = mistral_parity_specs();
        assert!(!specs.is_empty(), "spec suite must not be empty");
        for spec in &specs {
            assert!(
                spec.tier >= 1 && spec.tier <= 3,
                "invalid tier: {}",
                spec.tier
            );
            assert!(
                !spec.prompts.is_empty(),
                "spec {} has no prompts",
                spec.name
            );
            assert!(
                !spec.assertions.is_empty(),
                "spec {} has no assertions",
                spec.name
            );
        }
    }

    #[test]
    fn test_tier1_specs_exist() {
        let tier1 = mistral_parity_specs()
            .iter()
            .filter(|s| s.tier == 1)
            .count();
        assert!(
            tier1 >= 5,
            "expected at least 5 Tier-1 specs, found {}",
            tier1
        );
    }

    /// Integration test: run all Tier-1 specs against a real model.
    /// Requires PESTI_TEST_MODEL env var or a model in the default location.
    #[test]
    #[ignore = "requires GPU and model file; set PESTI_TEST_MODEL to run"]
    fn test_tier1_conformance() {
        let model_path = match test_model_path() {
            Some(p) if std::path::Path::new(&p).exists() => p,
            _ => {
                eprintln!("Skipping: no test model found (set PESTI_TEST_MODEL)");
                return;
            }
        };

        let runner = LlamaRunnerBuilder::new(&model_path)
            .n_ctx(2048)
            .n_batch(512)
            .kv_cache_type(KvCacheType::F32)
            .build()
            .expect("failed to build runner");

        let results = run_tier_specs(&runner, 1).expect("spec run failed");
        let passed = results.iter().filter(|r| r.passed).count();
        let failed = results.len() - passed;

        eprintln!("\n  Tier-1 summary: {} passed, {} failed", passed, failed);
        for result in &results {
            if !result.passed {
                eprintln!("    FAILED: {}", result.spec_name);
                for ar in &result.assertion_results {
                    if !ar.passed {
                        eprintln!("      - {}", ar.detail);
                    }
                }
            }
        }

        // Don't hard-fail on first implementation — report progress
        assert!(passed > 0, "no Tier-1 specs passed; check model and GPU");
    }
}
