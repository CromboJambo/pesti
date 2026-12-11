//! Decay-trace capture — Phase A of `specs/LEARNED-RETENTION-FROM-DECAY.md`.
//!
//! The FF tier (`MetricEstimator` in `delta_kvcache`) estimates the diagonal
//! second moment M_ii as a single EMA. That throws away *when* each dimension's
//! geometry changed — exactly the signal the TAF (temporally anchored friend)
//! tier needs: decay/compression observations that anchor corrections to the
//! fast estimator.
//!
//! `DecayTracer` snapshots the metric diagonals at fixed update intervals,
//! then derives per-dimension statistics from the snapshot history:
//!
//! - **decay rate λ_i** — log-linear least-squares slope of M_ii(t) over the
//!   snapshot window. Negative = geometry shrinking (stiff dimension);
//!   near-zero = stationary; positive = growing.
//! - **moment CV_i** — coefficient of variation of M_ii across snapshots.
//!   High CV = drifting geometry = a TAF anchor candidate (compression there
//!   is risky because the FF estimate lags reality).
//!
//! Records are emitted in the `GymTrainingRecord` shape from
//! `experiments/shor-grover-exploration/src/ml_export.rs` (station / timestamp /
//! instruction / parameters / output / ground_truth / tags) so traces drop into
//! the `/home/crombo/training-data-dump/` pipeline unchanged.

use serde::{Deserialize, Serialize};
use std::io::Write;
use std::time::{SystemTime, UNIX_EPOCH};

/// One moment snapshot: the diagonal metric M_ii at a given update count.
#[derive(Debug, Clone)]
pub struct MomentSnapshot {
    /// MetricEstimator update count when this snapshot was taken.
    pub update_count: u64,
    /// Diagonal second moments (length = channels).
    pub moments: Vec<f32>,
}

/// Summary record mirroring the gym `GymTrainingRecord` shape so decay traces
/// are compatible with the QLoRA SFT pipeline at /home/crombo/training-data-dump/.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct DecayTraceRecord {
    /// Always "pesti_decay_trace".
    pub station: String,
    /// Epoch-seconds timestamp, same format as gym (`epoch:<secs>`).
    pub timestamp: String,
    /// Human-readable description of what was captured.
    pub instruction: String,
    /// Capture configuration (tensor, alpha, sample_interval, channels, ...).
    pub parameters: serde_json::Value,
    /// Derived statistics: decay_rates, moment_cv, final_moments.
    pub output: serde_json::Value,
    /// Reserved for Phase B utility labels (perplexity delta, attention mass).
    pub ground_truth: Option<serde_json::Value>,
    /// Filter tags, e.g. ["kv-cache", "decay", "gtd", "phase-a"].
    pub tags: Vec<String>,
}

/// Per-tensor snapshot history with derived decay statistics.
#[derive(Debug)]
pub struct DecayTracer {
    sample_interval: u64,
    max_snapshots: usize,
    snapshots_k: Vec<MomentSnapshot>,
    snapshots_v: Vec<MomentSnapshot>,
}

impl DecayTracer {
    /// `sample_interval`: snapshot every N metric updates (N >= 1).
    /// `max_snapshots`: ring-buffer cap; oldest snapshots are dropped.
    pub fn new(sample_interval: usize, max_snapshots: usize) -> Self {
        assert!(sample_interval >= 1, "sample_interval must be >= 1");
        assert!(max_snapshots >= 2, "max_snapshots must be >= 2");
        Self {
            sample_interval: sample_interval as u64,
            max_snapshots,
            snapshots_k: Vec::new(),
            snapshots_v: Vec::new(),
        }
    }

    pub fn sample_interval(&self) -> u64 {
        self.sample_interval
    }

    /// Record a snapshot if `update_count` lands on the sampling grid.
    /// Non-multiple counts are ignored (cheap to call every update).
    pub fn record(&mut self, tensor: &str, update_count: u64, moments: &[f32]) {
        if update_count == 0 || update_count % self.sample_interval != 0 {
            return;
        }
        let slot = match tensor {
            "k" => &mut self.snapshots_k,
            "v" => &mut self.snapshots_v,
            other => panic!("unknown tensor '{}': expected 'k' or 'v'", other),
        };
        slot.push(MomentSnapshot {
            update_count,
            moments: moments.to_vec(),
        });
        if slot.len() > self.max_snapshots {
            let excess = slot.len() - self.max_snapshots;
            slot.drain(..excess);
        }
    }

    /// Snapshot history for one tensor ("k" or "v").
    pub fn snapshots(&self, tensor: &str) -> &[MomentSnapshot] {
        match tensor {
            "k" => &self.snapshots_k,
            "v" => &self.snapshots_v,
            other => panic!("unknown tensor '{}': expected 'k' or 'v'", other),
        }
    }

    /// Per-dimension decay rate λ_i: least-squares slope of ln(M_ii) vs
    /// update_count over the snapshot window (units: per metric update).
    /// `f32::NAN` for dimensions that cannot be fit (< 2 snapshots, or any
    /// non-positive moment in the window). serde_json renders NaN as null.
    pub fn decay_rates(&self, tensor: &str) -> Vec<f32> {
        let snaps = self.snapshots(tensor);
        if snaps.len() < 2 {
            return Vec::new();
        }
        let channels = snaps[0].moments.len();
        let mut rates = vec![f32::NAN; channels];

        // Least-squares slope over (x_j, y_j) = (count, ln M).
        let n = snaps.len() as f64;
        let x_mean: f64 = snaps.iter().map(|s| s.update_count as f64).sum::<f64>() / n;

        for i in 0..channels {
            let mut ok = true;
            let mut y_vals = Vec::with_capacity(snaps.len());
            for s in snaps {
                let m = s.moments.get(i).copied().unwrap_or(0.0);
                if !(m > 0.0) || !m.is_finite() {
                    ok = false;
                    break;
                }
                y_vals.push((m as f64).ln());
            }
            if !ok {
                continue;
            }
            let y_mean: f64 = y_vals.iter().sum::<f64>() / n;
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for (j, s) in snaps.iter().enumerate() {
                let dx = s.update_count as f64 - x_mean;
                num += dx * (y_vals[j] - y_mean);
                den += dx * dx;
            }
            if den > 0.0 {
                rates[i] = (num / den) as f32;
            }
        }
        rates
    }

    /// Per-dimension coefficient of variation of M_ii across snapshots
    /// (std/mean, population std). High CV = drifting geometry.
    /// `f32::NAN` when the mean is non-positive or fewer than 2 snapshots.
    pub fn moment_cv(&self, tensor: &str) -> Vec<f32> {
        let snaps = self.snapshots(tensor);
        if snaps.len() < 2 {
            return Vec::new();
        }
        let channels = snaps[0].moments.len();
        let n = snaps.len() as f64;
        let mut cvs = vec![f32::NAN; channels];

        for i in 0..channels {
            let vals: Vec<f64> = snaps.iter().map(|s| s.moments[i] as f64).collect();
            let mean: f64 = vals.iter().sum::<f64>() / n;
            if !(mean > 0.0) {
                continue;
            }
            let var: f64 = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
            cvs[i] = (var.sqrt() / mean) as f32;
        }
        cvs
    }

    /// Build one summary record per tensor that has snapshots.
    pub fn to_records(&self, alpha: f32) -> Vec<DecayTraceRecord> {
        let mut records = Vec::new();
        for (tensor, snaps) in [("k", &self.snapshots_k), ("v", &self.snapshots_v)] {
            if snaps.is_empty() {
                continue;
            }
            let channels = snaps[0].moments.len();
            let rates = self.decay_rates(tensor);
            let cvs = self.moment_cv(tensor);
            records.push(DecayTraceRecord {
                station: "pesti_decay_trace".to_string(),
                timestamp: current_timestamp(),
                instruction: format!(
                    "Temporal evolution of the KV delta metric diagonal for tensor '{}' \
                     over {} snapshots (decay rates lambda_i and moment CV_i per dimension).",
                    tensor,
                    snaps.len()
                ),
                parameters: serde_json::json!({
                    "tensor": tensor,
                    "alpha": alpha,
                    "sample_interval": self.sample_interval,
                    "num_snapshots": snaps.len(),
                    "channels": channels,
                    "first_update_count": snaps[0].update_count,
                    "last_update_count": snaps[snaps.len() - 1].update_count,
                }),
                output: serde_json::json!({
                    "decay_rates": rates,
                    "moment_cv": cvs,
                    "final_moments": snaps[snaps.len() - 1].moments,
                }),
                ground_truth: None,
                tags: vec![
                    "kv-cache".to_string(),
                    "decay".to_string(),
                    "gtd".to_string(),
                    "phase-a".to_string(),
                    tensor.to_string(),
                ],
            });
        }
        records
    }
}

/// Append records as JSONL (one object per line) to `path`, creating it if needed.
pub fn append_jsonl(records: &[DecayTraceRecord], path: &str) -> std::io::Result<()> {
    use std::fs::OpenOptions;
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    for record in records {
        writeln!(file, "{}", serde_json::to_string(record)?)?;
    }
    Ok(())
}

/// Default trace destination: `~/training-data-dump/gym_data/pesti_decay_traces.jsonl`.
/// Returns None when HOME is unset. Creates the directory if missing.
pub fn default_trace_path() -> Option<std::path::PathBuf> {
    let home = std::env::var("HOME").ok()?;
    let dir = std::path::PathBuf::from(home).join("training-data-dump/gym_data");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir.join("pesti_decay_traces.jsonl"))
}

/// Epoch-seconds timestamp, same format as gym ml_export (`epoch:<secs>`).
fn current_timestamp() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format!("epoch:{}", now.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper: build a tracer and feed synthetic moment trajectories.
    fn tracer_with_decay(lambda: f32, channels: usize) -> DecayTracer {
        let mut tracer = DecayTracer::new(10, 64);
        for t in (10..=500u64).step_by(10) {
            // M_i(t) = M0_i * exp(-lambda * t), distinct per dimension.
            let moments: Vec<f32> = (0..channels)
                .map(|i| 1.0f32 + i as f32 * 0.5)
                .map(|m0| m0 * (-lambda * t as f32).exp())
                .collect();
            tracer.record("k", t, &moments);
        }
        tracer
    }

    #[test]
    fn recovers_synthetic_decay_rate() {
        let lambda = 0.02f32;
        let tracer = tracer_with_decay(lambda, 4);
        let rates = tracer.decay_rates("k");
        assert_eq!(rates.len(), 4);
        for r in &rates {
            assert!(
                (r - &(-lambda)).abs() < 1e-4,
                "expected lambda ~{}, got {}",
                -lambda,
                r
            );
        }
    }

    #[test]
    fn constant_moments_give_zero_rate_and_cv() {
        let mut tracer = DecayTracer::new(5, 32);
        for t in (5..=100u64).step_by(5) {
            tracer.record("k", t, &[2.0, 3.0, 4.0]);
        }
        let rates = tracer.decay_rates("k");
        let cvs = tracer.moment_cv("k");
        for i in 0..3 {
            assert!(rates[i].abs() < 1e-6, "rate[{}] = {}", i, rates[i]);
            assert!(cvs[i].abs() < 1e-6, "cv[{}] = {}", i, cvs[i]);
        }
    }

    #[test]
    fn drifting_dimension_has_high_cv() {
        let mut tracer = DecayTracer::new(5, 32);
        for t in (5..=100u64).step_by(5) {
            // dim 0 stable, dim 1 swings 10x
            let m1 = if (t / 5) % 2 == 0 { 1.0 } else { 10.0 };
            tracer.record("k", t, &[2.0, m1]);
        }
        let cvs = tracer.moment_cv("k");
        assert!(cvs[0] < 1e-6);
        assert!(
            cvs[1] > 0.5,
            "expected high CV for swinging dim, got {}",
            cvs[1]
        );
    }

    #[test]
    fn ring_buffer_trims_to_max_snapshots() {
        let mut tracer = DecayTracer::new(1, 8);
        for t in 1..=20u64 {
            tracer.record("k", t, &[1.0]);
        }
        assert_eq!(tracer.snapshots("k").len(), 8);
        // Oldest kept is the most recent window: counts 13..=20.
        assert_eq!(tracer.snapshots("k")[0].update_count, 13);
        assert_eq!(tracer.snapshots("k")[7].update_count, 20);
    }

    #[test]
    fn off_grid_counts_are_ignored() {
        let mut tracer = DecayTracer::new(10, 32);
        tracer.record("k", 3, &[1.0]); // not a multiple of 10
        tracer.record("k", 10, &[1.0]);
        tracer.record("k", 0, &[1.0]); // zero is never sampled
        assert_eq!(tracer.snapshots("k").len(), 1);
    }

    #[test]
    fn records_serialize_to_valid_jsonl() {
        let tracer = tracer_with_decay(0.01, 3);
        let records = tracer.to_records(0.95);
        assert_eq!(records.len(), 1); // only "k" has snapshots

        let dir = std::env::temp_dir().join(format!("pesti_decay_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("traces.jsonl");
        append_jsonl(&records, path.to_str().unwrap()).unwrap();

        let content = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 1);
        let parsed: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(parsed["station"], "pesti_decay_trace");
        assert!(parsed["timestamp"].as_str().unwrap().starts_with("epoch:"));
        assert_eq!(parsed["parameters"]["tensor"], "k");
        assert!(parsed["output"]["decay_rates"].is_array());
        assert!(
            parsed["tags"]
                .as_array()
                .unwrap()
                .contains(&serde_json::json!("phase-a"))
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn empty_tracer_produces_no_records() {
        let tracer = DecayTracer::new(10, 32);
        assert!(tracer.to_records(0.95).is_empty());
        assert!(tracer.decay_rates("k").is_empty());
    }
}
