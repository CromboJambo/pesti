//! Doorbell protocol for zero-sync CPU/GPU expert computation overlap.
//!
//! Enables the GPU to continue processing while the CPU computes experts
//! from slower tiers (RAM/SSD), eliminating the synchronization bottleneck
//! that would otherwise serialize tier-2/3 expert computation with GPU work.
//!
//! Protocol overview:
//! 1. GPU finishes layer N and signals completion via doorbell write.
//! 2. CPU reads routing decisions for layer N+1 from shared memory.
//! 3. CPU computes any non-VRAM experts while GPU processes layer N's combine.
//! 4. CPU writes results to pre-allocated output buffers and rings its own doorbell.
//! 5. GPU checks doorbells before starting the next layer's MoE combine.

#[cfg(test)]
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use thiserror::Error;
use tracing::debug;

/// Error type for doorbell protocol operations.
#[derive(Debug, Error)]
pub enum DoorbellError {
    /// Timeout waiting for a doorbell signal.
    #[error("doorbell timeout after {0:?}")]
    Timeout(std::time::Duration),

    /// Invalid layer index.
    #[error("invalid layer: {layer}, expected 0..{max}")]
    InvalidLayer { layer: usize, max: usize },

    /// Protocol state machine violation.
    #[error("protocol violation: {0}")]
    ProtocolViolation(String),
}

/// State of a single doorbell slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DoorbellState {
    /// Waiting for GPU to signal completion of this layer.
    AwaitingGpuSignal,
    /// GPU has signaled; CPU is computing experts.
    CpuComputing,
    /// CPU has finished; waiting for GPU to consume results.
    AwaitingGpuConsume,
    /// GPU has consumed results; slot is free.
    Free,
}

/// Configuration for the doorbell protocol.
#[derive(Debug, Clone)]
pub struct DoorbellConfig {
    /// Number of layers in the model (determines number of doorbell slots).
    pub num_layers: usize,
    /// Timeout for waiting on a doorbell signal.
    pub timeout: std::time::Duration,
    /// Poll interval when waiting for signals (busy-wait backoff).
    pub poll_interval: std::time::Duration,
}

impl Default for DoorbellConfig {
    fn default() -> Self {
        Self {
            num_layers: 48,
            timeout: std::time::Duration::from_secs(5),
            poll_interval: std::time::Duration::from_micros(100),
        }
    }
}

/// A single doorbell slot for one layer.
#[derive(Debug)]
pub struct DoorbellSlot {
    /// Current state of this slot.
    state: AtomicUsize,
    /// Sequence number (monotonically increasing per use).
    sequence: AtomicUsize,
    /// Timestamp when the last signal was received (for diagnostics).
    last_signal_ns: AtomicU64,
}

impl DoorbellSlot {
    fn new() -> Self {
        Self {
            state: AtomicUsize::new(DoorbellState::Free as usize),
            sequence: AtomicUsize::new(0),
            last_signal_ns: AtomicU64::new(0),
        }
    }

    /// Get the current state.
    #[must_use]
    fn state(&self) -> DoorbellState {
        let val = self.state.load(Ordering::Acquire);
        match val {
            0 => DoorbellState::AwaitingGpuSignal,
            1 => DoorbellState::CpuComputing,
            2 => DoorbellState::AwaitingGpuConsume,
            _ => DoorbellState::Free,
        }
    }

    /// Set the state.
    fn set_state(&self, new_state: DoorbellState) {
        self.state.store(new_state as usize, Ordering::Release);
        self.last_signal_ns.store(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos() as u64,
            Ordering::Relaxed,
        );
    }

    /// Increment and return the sequence number.
    fn next_sequence(&self) -> usize {
        self.sequence.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Get the last signal timestamp in nanoseconds since epoch.
    #[must_use]
    #[allow(dead_code)]
    fn last_signal_ns(&self) -> u64 {
        self.last_signal_ns.load(Ordering::Relaxed)
    }
}

/// Doorbell protocol coordinator for CPU/GPU expert computation overlap.
///
/// Manages a ring of doorbell slots (one per layer) that coordinate the
/// handoff between GPU signal, CPU expert computation, and GPU consumption.
pub struct DoorbellProtocol {
    /// Configuration.
    config: DoorbellConfig,
    /// One slot per layer.
    slots: Vec<DoorbellSlot>,
    /// Total number of successful handoffs (for metrics).
    total_handoffs: AtomicU64,
    /// Total time spent waiting on doorbells (for diagnostics).
    total_wait_ns: AtomicU64,
}

impl DoorbellProtocol {
    /// Create a new doorbell protocol with the given configuration.
    pub fn new(config: DoorbellConfig) -> Self {
        let slots = (0..config.num_layers)
            .map(|_| DoorbellSlot::new())
            .collect();

        Self {
            config,
            slots,
            total_handoffs: AtomicU64::new(0),
            total_wait_ns: AtomicU64::new(0),
        }
    }

    /// Signal that the GPU has completed a layer and is ready for CPU to compute.
    ///
    /// This is called by the GPU side (or the code representing GPU completion).
    /// Transitions the slot from Free/AwaitingGpuConsume → AwaitingGpuSignal.
    pub fn gpu_signal_layer_complete(&self, layer: usize) -> Result<usize, DoorbellError> {
        if layer >= self.config.num_layers {
            return Err(DoorbellError::InvalidLayer {
                layer,
                max: self.config.num_layers,
            });
        }

        let slot = &self.slots[layer];
        let current = slot.state();

        // Validate state transition.
        if !matches!(
            current,
            DoorbellState::Free | DoorbellState::AwaitingGpuConsume
        ) {
            return Err(DoorbellError::ProtocolViolation(format!(
                "layer {layer}: cannot signal from state {:?}",
                current
            )));
        }

        slot.set_state(DoorbellState::AwaitingGpuSignal);
        let seq = slot.next_sequence();

        debug!(layer, seq, "GPU signaled layer complete");
        Ok(seq)
    }

    /// Signal that the CPU has finished computing experts for a layer.
    ///
    /// This is called after the CPU has written expert results to the output buffers.
    /// Transitions the slot from CpuComputing → AwaitingGpuConsume.
    pub fn cpu_signal_ready(&self, layer: usize) -> Result<(), DoorbellError> {
        if layer >= self.config.num_layers {
            return Err(DoorbellError::InvalidLayer {
                layer,
                max: self.config.num_layers,
            });
        }

        let slot = &self.slots[layer];
        let current = slot.state();

        if current != DoorbellState::CpuComputing {
            return Err(DoorbellError::ProtocolViolation(format!(
                "layer {layer}: cannot signal ready from state {:?} (expected CpuComputing)",
                current
            )));
        }

        slot.set_state(DoorbellState::AwaitingGpuConsume);
        debug!(layer, "CPU signaled experts ready");
        Ok(())
    }

    /// Signal that the GPU has consumed the expert results for a layer.
    ///
    /// This frees the slot for reuse in the next pass.
    pub fn gpu_signal_consumed(&self, layer: usize) -> Result<(), DoorbellError> {
        if layer >= self.config.num_layers {
            return Err(DoorbellError::InvalidLayer {
                layer,
                max: self.config.num_layers,
            });
        }

        let slot = &self.slots[layer];
        let current = slot.state();

        if current != DoorbellState::AwaitingGpuConsume {
            return Err(DoorbellError::ProtocolViolation(format!(
                "layer {layer}: cannot signal consumed from state {:?} (expected AwaitingGpuConsume)",
                current
            )));
        }

        slot.set_state(DoorbellState::Free);
        self.total_handoffs.fetch_add(1, Ordering::Relaxed);
        debug!(layer, "GPU consumed expert results");
        Ok(())
    }

    /// Begin CPU computation for a layer (transitions to CpuComputing state).
    pub fn cpu_begin_compute(&self, layer: usize) -> Result<(), DoorbellError> {
        if layer >= self.config.num_layers {
            return Err(DoorbellError::InvalidLayer {
                layer,
                max: self.config.num_layers,
            });
        }

        let slot = &self.slots[layer];
        let current = slot.state();

        if current != DoorbellState::AwaitingGpuSignal {
            return Err(DoorbellError::ProtocolViolation(format!(
                "layer {layer}: cannot begin compute from state {:?} (expected AwaitingGpuSignal)",
                current
            )));
        }

        slot.set_state(DoorbellState::CpuComputing);
        debug!(layer, "CPU began expert computation");
        Ok(())
    }

    /// Wait for a layer to reach the AwaitingGpuConsume state (CPU done).
    ///
    /// Used by the GPU side to know when it's safe to read expert results.
    pub fn wait_for_cpu_ready(&self, layer: usize) -> Result<(), DoorbellError> {
        let start = Instant::now();

        while start.elapsed() < self.config.timeout {
            let state = self.slots[layer].state();
            if state == DoorbellState::AwaitingGpuConsume {
                return Ok(());
            }
            std::thread::sleep(self.config.poll_interval);
        }

        let wait_ns = start.elapsed().as_nanos() as u64;
        self.total_wait_ns.fetch_add(wait_ns, Ordering::Relaxed);
        Err(DoorbellError::Timeout(self.config.timeout))
    }

    /// Wait for a layer to be free (GPU consumed results).
    pub fn wait_for_free(&self, layer: usize) -> Result<(), DoorbellError> {
        let start = Instant::now();

        while start.elapsed() < self.config.timeout {
            if self.slots[layer].state() == DoorbellState::Free {
                return Ok(());
            }
            std::thread::sleep(self.config.poll_interval);
        }

        let wait_ns = start.elapsed().as_nanos() as u64;
        self.total_wait_ns.fetch_add(wait_ns, Ordering::Relaxed);
        Err(DoorbellError::Timeout(self.config.timeout))
    }

    /// Get the current state of a layer's doorbell.
    #[must_use]
    pub fn slot_state(&self, layer: usize) -> Option<DoorbellState> {
        self.slots.get(layer).map(|s| s.state())
    }

    /// Get total number of completed handoffs.
    #[must_use]
    pub fn total_handoffs(&self) -> u64 {
        self.total_handoffs.load(Ordering::Relaxed)
    }

    /// Get total time spent waiting on doorbells (nanoseconds).
    #[must_use]
    pub fn total_wait_ns(&self) -> u64 {
        self.total_wait_ns.load(Ordering::Relaxed)
    }

    /// Get a summary of all slot states (for diagnostics).
    #[must_use]
    pub fn slot_states_summary(&self) -> Vec<(usize, DoorbellState)> {
        self.slots
            .iter()
            .enumerate()
            .map(|(i, s)| (i, s.state()))
            .collect()
    }
}

impl Default for DoorbellProtocol {
    fn default() -> Self {
        Self::new(DoorbellConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_doorbell_full_cycle() {
        let protocol = DoorbellProtocol::new(DoorbellConfig {
            num_layers: 4,
            timeout: std::time::Duration::from_millis(100),
            poll_interval: std::time::Duration::from_micros(10),
        });

        // GPU signals layer complete.
        let seq = protocol.gpu_signal_layer_complete(0).unwrap();
        assert_eq!(seq, 1);
        assert_eq!(
            protocol.slot_state(0),
            Some(DoorbellState::AwaitingGpuSignal)
        );

        // CPU begins computation.
        protocol.cpu_begin_compute(0).unwrap();
        assert_eq!(protocol.slot_state(0), Some(DoorbellState::CpuComputing));

        // CPU signals ready.
        protocol.cpu_signal_ready(0).unwrap();
        assert_eq!(
            protocol.slot_state(0),
            Some(DoorbellState::AwaitingGpuConsume)
        );

        // GPU consumes results.
        protocol.gpu_signal_consumed(0).unwrap();
        assert_eq!(protocol.slot_state(0), Some(DoorbellState::Free));

        assert_eq!(protocol.total_handoffs(), 1);
    }

    #[test]
    fn test_doorbell_invalid_layer() {
        let protocol = DoorbellProtocol::new(DoorbellConfig {
            num_layers: 2,
            ..Default::default()
        });

        let result = protocol.gpu_signal_layer_complete(5);
        assert!(matches!(result, Err(DoorbellError::InvalidLayer { .. })));
    }

    #[test]
    fn test_doorbell_protocol_violation() {
        let protocol = DoorbellProtocol::new(DoorbellConfig {
            num_layers: 2,
            ..Default::default()
        });

        // Try to begin compute without GPU signal first.
        let result = protocol.cpu_begin_compute(0);
        assert!(matches!(result, Err(DoorbellError::ProtocolViolation(_))));
    }

    #[test]
    fn test_doorbell_sequence_numbers() {
        let protocol = DoorbellProtocol::new(DoorbellConfig {
            num_layers: 1,
            ..Default::default()
        });

        // First cycle.
        protocol.gpu_signal_layer_complete(0).unwrap();
        protocol.cpu_begin_compute(0).unwrap();
        protocol.cpu_signal_ready(0).unwrap();
        protocol.gpu_signal_consumed(0).unwrap();

        // Second cycle — sequence should increment.
        let seq = protocol.gpu_signal_layer_complete(0).unwrap();
        assert_eq!(seq, 2);
    }

    #[test]
    fn test_wait_for_cpu_ready() {
        let protocol = Arc::new(DoorbellProtocol::new(DoorbellConfig {
            num_layers: 1,
            timeout: std::time::Duration::from_millis(500),
            poll_interval: std::time::Duration::from_micros(100),
        }));

        // Signal and complete the cycle in a background thread.
        let protocol_clone = Arc::clone(&protocol);
        let handle = std::thread::spawn(move || {
            let p = &*protocol_clone;
            p.gpu_signal_layer_complete(0).unwrap();
            p.cpu_begin_compute(0).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
            p.cpu_signal_ready(0).unwrap();
        });

        // Wait for CPU ready (should succeed after ~50ms).
        let result = protocol.wait_for_cpu_ready(0);
        assert!(result.is_ok());

        handle.join().unwrap();
    }
}
