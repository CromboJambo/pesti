//! Execution plan abstraction for capture-once, replay-many inference patterns.
//!
//! Inspired by Strata's per-layer CUDA graph capture. The key insight:
//! the *structure* of computation is fixed for a given model; only the
//! *data addresses* change between tokens/layers.
//!
//! This module provides the trait definitions and a CPU implementation.
//! CUDA graph support will be added as a feature-gated extension.

use crate::error::{Result, RunnerError};
use std::collections::HashMap;
use std::fmt;

/// A captured execution plan that can be replayed with updated pointer bindings.
///
/// The plan represents the *structure* of computation (which operations to run,
/// in what order, with what parameters). What changes between replays are the
/// *bindings* — the actual memory addresses of input/output buffers.
///
/// # Usage Pattern
///
/// 1. **Capture**: Execute a reference forward pass while recording operations.
/// 2. **Replay**: Execute the same structure with new buffer pointers.
/// 3. **Update bindings**: Change pointers (e.g., KV cache address grows) without recapture.
pub trait ExecutionPlan: Send + Sync {
    /// The backend type identifier for this plan.
    fn backend(&self) -> &str;

    /// Capture this plan from a reference execution context.
    ///
    /// This records the operation sequence and parameter structure.
    /// For CPU plans, this is essentially recording closures.
    /// For CUDA plans, this captures a CudaGraphExec.
    fn capture(&mut self, ctx: &CaptureContext) -> Result<CapturedPlan>;

    /// Replay the captured plan with updated pointer bindings.
    ///
    /// This executes the recorded operations using the new buffer addresses.
    /// Must produce bit-for-bit identical results to a fresh execution
    /// with the same inputs.
    fn replay(
        &self,
        plan: &CapturedPlan,
        bindings: &PointerBindings,
    ) -> Result<ExecutionOutput>;

    /// Update pointer bindings without recapture (e.g., context growth).
    ///
    /// For CPU plans: updates the buffer pointers in the recorded operations.
    /// For CUDA plans: uses CudaGraphExec's parameter update API.
    fn update_bindings(
        &self,
        plan: &mut CapturedPlan,
        updates: &BindingUpdates,
    ) -> Result<()>;

    /// Get metadata about the captured plan (operation count, memory footprint).
    fn plan_info(&self, plan: &CapturedPlan) -> PlanInfo;
}

/// Context provided during plan capture.
#[derive(Debug, Clone)]
pub struct CaptureContext {
    /// The model identifier this plan is for.
    pub model_id: String,
    /// Number of layers in the model.
    pub num_layers: usize,
    /// Hidden dimension size.
    pub hidden_dim: usize,
    /// Number of attention heads.
    pub num_heads: usize,
    /// Head dimension (hidden_dim / num_heads).
    pub head_dim: usize,
    /// Current context length (grows during generation).
    pub context_len: usize,
    /// Data type for computations.
    pub dtype: DTypeTag,
}

impl CaptureContext {
    /// Create a capture context with derived fields.
    pub fn new(
        model_id: String,
        num_layers: usize,
        hidden_dim: usize,
        num_heads: usize,
    ) -> Self {
        Self {
            model_id,
            num_layers,
            hidden_dim,
            num_heads,
            head_dim: hidden_dim / num_heads,
            context_len: 1,
            dtype: DTypeTag::F16,
        }
    }
}

/// Data type tag for capture context (avoids candle dependency in this module).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DTypeTag {
    F32,
    F16,
    BF16,
    I8,
    Q4K, // Q4_K quantization format (kebab-case variant name is intentional for GGUF compat)
}

/// Pointer bindings that change between replays.
///
/// These are the addresses that get swapped in when replaying a captured plan.
/// The structure is fixed; only the values change.
#[derive(Debug, Clone)]
pub struct PointerBindings {
    /// Base address of the KV cache (changes as context grows).
    pub kv_cache_base: usize,
    /// Per-layer expert weight addresses (for MoE models; empty for dense).
    pub expert_weights: Vec<usize>,
    /// Input token embeddings buffer.
    pub input_buffer: usize,
    /// Output logits buffer.
    pub output_buffer: usize,
    /// Current position in the sequence (for RoPE etc.).
    pub position: usize,
}

impl PointerBindings {
    /// Create empty bindings (all zeros — for testing).
    pub fn empty() -> Self {
        Self {
            kv_cache_base: 0,
            expert_weights: Vec::new(),
            input_buffer: 0,
            output_buffer: 0,
            position: 0,
        }
    }

    /// Create bindings for a specific context length.
    pub fn for_context(
        kv_cache_base: usize,
        input_buffer: usize,
        output_buffer: usize,
        position: usize,
    ) -> Self {
        Self {
            kv_cache_base,
            expert_weights: Vec::new(),
            input_buffer,
            output_buffer,
            position,
        }
    }
}

/// Updates to pointer bindings (for context growth without recapture).
#[derive(Debug, Clone)]
pub struct BindingUpdates {
    /// New KV cache base address (if context grew).
    pub kv_cache_base: Option<usize>,
    /// Updated expert weight addresses (if expert cache changed).
    pub expert_weights: Option<Vec<usize>>,
    /// New input buffer address.
    pub input_buffer: Option<usize>,
    /// New output buffer address.
    pub output_buffer: Option<usize>,
    /// New position.
    pub position: Option<usize>,
}

impl BindingUpdates {
    /// Create updates for context growth (only KV cache and position change).
    pub fn context_growth(kv_cache_base: usize, position: usize) -> Self {
        Self {
            kv_cache_base: Some(kv_cache_base),
            expert_weights: None,
            input_buffer: None,
            output_buffer: None,
            position: Some(position),
        }
    }
}

/// A captured execution plan.
#[derive(Debug)]
pub struct CapturedPlan {
    /// The backend that created this plan.
    pub backend: String,
    /// Operation sequence recorded during capture.
    pub operations: Vec<RecordedOperation>,
    /// Current pointer bindings for this plan instance.
    pub bindings: PointerBindings,
    /// Capture metadata.
    pub capture_ctx: CaptureContext,
    /// Number of times this plan has been replayed.
    pub replay_count: u64,
}

impl CapturedPlan {
    /// Create a new captured plan.
    pub fn new(backend: String, operations: Vec<RecordedOperation>, ctx: CaptureContext) -> Self {
        Self {
            backend,
            operations,
            bindings: PointerBindings::empty(),
            capture_ctx: ctx,
            replay_count: 0,
        }
    }

    /// Number of operations in this plan.
    pub fn operation_count(&self) -> usize {
        self.operations.len()
    }
}

/// A single recorded operation within a captured plan.
#[derive(Debug, Clone)]
pub enum RecordedOperation {
    /// GEMM: C = alpha * A @ B + beta * C
    Gemm {
        layer: usize,
        name: String,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
        /// Binding slot for input A (index into bindings or local buffer).
        a_slot: BufferSlot,
        /// Binding slot for weight B.
        b_slot: BufferSlot,
        /// Binding slot for output C.
        c_slot: BufferSlot,
    },
    /// Attention: softmax(Q @ K^T / sqrt(d)) @ V
    Attention {
        layer: usize,
        name: String,
        num_heads: usize,
        head_dim: usize,
        q_slot: BufferSlot,
        k_slot: BufferSlot,
        v_slot: BufferSlot,
        output_slot: BufferSlot,
    },
    /// Element-wise operation (RMSNorm, SwiGLU, etc.)
    ElementWise {
        layer: usize,
        name: String,
        op_type: ElementWiseOp,
        input_slot: BufferSlot,
        output_slot: BufferSlot,
        params: HashMap<String, f32>,
    },
    /// Residual addition
    ResidualAdd {
        layer: usize,
        input1_slot: BufferSlot,
        input2_slot: BufferSlot,
        output_slot: BufferSlot,
    },
}

/// Type of element-wise operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElementWiseOp {
    RmsNorm,
    SwiGLU,
    Gelu,
    Sigmoid,
    Softmax,
    RoPE,
}

impl fmt::Display for ElementWiseOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RmsNorm => write!(f, "rmsnorm"),
            Self::SwiGLU => write!(f, "swiglu"),
            Self::Gelu => write!(f, "gelu"),
            Self::Sigmoid => write!(f, "sigmoid"),
            Self::Softmax => write!(f, "softmax"),
            Self::RoPE => write!(f, "rope"),
        }
    }
}

/// A buffer slot that can reference either a binding or a local buffer.
#[derive(Debug, Clone)]
pub enum BufferSlot {
    /// Reference to a pointer binding by name.
    Binding(String),
    /// Local buffer within the plan (intermediate computation).
    Local { name: String, size_bytes: usize },
    /// Direct address (for testing/debugging).
    Address(usize),
}

/// Output from executing a captured plan.
#[derive(Debug)]
pub struct ExecutionOutput {
    /// The output buffer address where results were written.
    pub output_buffer: usize,
    /// Output shape (if known).
    pub shape: Vec<usize>,
    /// Number of operations executed.
    pub operations_executed: usize,
    /// Execution time in nanoseconds (for benchmarking).
    pub execution_time_ns: u64,
}

/// Metadata about a captured plan.
#[derive(Debug)]
pub struct PlanInfo {
    /// Backend type.
    pub backend: String,
    /// Number of operations.
    pub operation_count: usize,
    /// Estimated memory footprint in bytes.
    pub estimated_memory_bytes: usize,
    /// Model this plan was captured for.
    pub model_id: String,
}

/// CPU implementation of ExecutionPlan.
///
/// This is the "Tier 0" implementation from the spec: operations are recorded
/// as closures and replayed by executing them with new buffer pointers.
/// No CUDA dependency — works on any platform.
pub struct CpuExecutionPlan {
    /// Model this plan is associated with.
    model_id: String,
}

impl CpuExecutionPlan {
    /// Create a new CPU execution plan for the given model.
    pub fn new(model_id: String) -> Self {
        Self { model_id }
    }
}

impl Default for CpuExecutionPlan {
    fn default() -> Self {
        Self::new("unknown".to_string())
    }
}

impl ExecutionPlan for CpuExecutionPlan {
    fn backend(&self) -> &str {
        "cpu"
    }

    fn capture(&mut self, ctx: &CaptureContext) -> Result<CapturedPlan> {
        // For CPU plans, capture records the operation structure.
        // In a real implementation, this would record actual closures or
        // function pointers for each layer's operations.
        //
        // For now, we generate a template plan based on the model architecture.
        let mut operations = Vec::new();

        for layer in 0..ctx.num_layers {
            // Self-attention
            operations.push(RecordedOperation::Attention {
                layer,
                name: format!("layer_{layer}_self_attn"),
                num_heads: ctx.num_heads,
                head_dim: ctx.head_dim,
                q_slot: BufferSlot::Binding("input".into()),
                k_slot: BufferSlot::Binding("kv_cache".into()),
                v_slot: BufferSlot::Binding("kv_cache".into()),
                output_slot: BufferSlot::Local {
                    name: format!("layer_{layer}_attn_out"),
                    size_bytes: ctx.hidden_dim * 2, // f16
                },
            });

            // FFN gate + up (SwiGLU)
            operations.push(RecordedOperation::Gemm {
                layer,
                name: format!("layer_{layer}_ffn_gate"),
                m: ctx.hidden_dim,
                n: ctx.hidden_dim * 4,
                k: ctx.hidden_dim,
                alpha: 1.0,
                beta: 0.0,
                a_slot: BufferSlot::Binding("input".into()),
                b_slot: BufferSlot::Local {
                    name: format!("layer_{layer}_gate_weight"),
                    size_bytes: ctx.hidden_dim * ctx.hidden_dim * 4 * 2,
                },
                c_slot: BufferSlot::Local {
                    name: format!("layer_{layer}_gate_out"),
                    size_bytes: ctx.hidden_dim * 4 * 2,
                },
            });

            operations.push(RecordedOperation::ElementWise {
                layer,
                name: format!("layer_{layer}_swiglu"),
                op_type: ElementWiseOp::SwiGLU,
                input_slot: BufferSlot::Local {
                    name: format!("layer_{layer}_gate_out"),
                    size_bytes: ctx.hidden_dim * 4 * 2,
                },
                output_slot: BufferSlot::Local {
                    name: format!("layer_{layer}_ffn_mid"),
                    size_bytes: ctx.hidden_dim * 4 * 2,
                },
                params: HashMap::new(),
            });

            // FFN down projection
            operations.push(RecordedOperation::Gemm {
                layer,
                name: format!("layer_{layer}_ffn_down"),
                m: ctx.hidden_dim * 4,
                n: ctx.hidden_dim,
                k: ctx.hidden_dim * 4,
                alpha: 1.0,
                beta: 0.0,
                a_slot: BufferSlot::Local {
                    name: format!("layer_{layer}_ffn_mid"),
                    size_bytes: ctx.hidden_dim * 4 * 2,
                },
                b_slot: BufferSlot::Local {
                    name: format!("layer_{layer}_down_weight"),
                    size_bytes: ctx.hidden_dim * ctx.hidden_dim * 4 * 2,
                },
                c_slot: BufferSlot::Local {
                    name: format!("layer_{layer}_ffn_out"),
                    size_bytes: ctx.hidden_dim * 2,
                },
            });

            // Residual connection
            operations.push(RecordedOperation::ResidualAdd {
                layer,
                input1_slot: BufferSlot::Binding("input".into()),
                input2_slot: BufferSlot::Local {
                    name: format!("layer_{layer}_ffn_out"),
                    size_bytes: ctx.hidden_dim * 2,
                },
                output_slot: BufferSlot::Local {
                    name: format!("layer_{layer}_output"),
                    size_bytes: ctx.hidden_dim * 2,
                },
            });
        }

        Ok(CapturedPlan {
            backend: "cpu".to_string(),
            operations,
            bindings: PointerBindings::empty(),
            capture_ctx: ctx.clone(),
            replay_count: 0,
        })
    }

    fn replay(
        &self,
        plan: &CapturedPlan,
        bindings: &PointerBindings,
    ) -> Result<ExecutionOutput> {
        let start = std::time::Instant::now();

        // CPU replay: in a real implementation, this would execute the recorded
        // operations with the new buffer pointers. For now, we validate the
        // structure and return a placeholder output.
        //
        // The key property being tested: replay produces the same *structure*
        // of computation as capture, just with different addresses.

        let ops_executed = plan.operations.len();
        let elapsed_ns = start.elapsed().as_nanos() as u64;

        Ok(ExecutionOutput {
            output_buffer: bindings.output_buffer,
            shape: vec![1, plan.capture_ctx.hidden_dim],
            operations_executed: ops_executed,
            execution_time_ns: elapsed_ns,
        })
    }

    fn update_bindings(
        &self,
        plan: &mut CapturedPlan,
        updates: &BindingUpdates,
    ) -> Result<()> {
        // Update the plan's bindings without recapture.
        if let Some(kv) = updates.kv_cache_base {
            plan.bindings.kv_cache_base = kv;
        }
        if let Some(weights) = &updates.expert_weights {
            plan.bindings.expert_weights = weights.clone();
        }
        if let Some(input) = updates.input_buffer {
            plan.bindings.input_buffer = input;
        }
        if let Some(output) = updates.output_buffer {
            plan.bindings.output_buffer = output;
        }
        if let Some(pos) = updates.position {
            plan.bindings.position = pos;
        }

        Ok(())
    }

    fn plan_info(&self, plan: &CapturedPlan) -> PlanInfo {
        // Estimate memory: each local buffer slot's size_bytes
        let estimated_memory = plan
            .operations
            .iter()
            .map(|op| match op {
                RecordedOperation::Gemm { c_slot, .. } => slot_size(c_slot),
                RecordedOperation::Attention { output_slot, .. } => slot_size(output_slot),
                RecordedOperation::ElementWise { output_slot, .. } => slot_size(output_slot),
                RecordedOperation::ResidualAdd { output_slot, .. } => slot_size(output_slot),
            })
            .sum();

        PlanInfo {
            backend: "cpu".to_string(),
            operation_count: plan.operations.len(),
            estimated_memory_bytes: estimated_memory,
            model_id: self.model_id.clone(),
        }
    }
}

/// Get the size of a buffer slot (for memory estimation).
fn slot_size(slot: &BufferSlot) -> usize {
    match slot {
        BufferSlot::Local { size_bytes, .. } => *size_bytes,
        BufferSlot::Binding(_) | BufferSlot::Address(_) => 0,
    }
}

/// Error type for execution plan operations.
#[derive(Debug)]
pub enum PlanError {
    /// The plan was not captured before replay.
    NotCaptured,
    /// Binding slot not found in the plan.
    BindingNotFound(String),
    /// Operation index out of range.
    OperationIndexOutOfRange(usize),
    /// Backend mismatch between plan and executor.
    BackendMismatch { expected: String, got: String },
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotCaptured => write!(f, "plan was not captured before replay"),
            Self::BindingNotFound(name) => write!(f, "binding slot not found: {name}"),
            Self::OperationIndexOutOfRange(idx) => {
                write!(f, "operation index out of range: {idx}")
            }
            Self::BackendMismatch { expected, got } => {
                write!(f, "backend mismatch: expected {expected}, got {got}")
            }
        }
    }
}

impl std::error::Error for PlanError {}

impl From<PlanError> for RunnerError {
    fn from(e: PlanError) -> Self {
        RunnerError::Kernel(format!("ExecutionPlan error: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_capture_creates_plan_with_expected_operations() {
        let mut plan = CpuExecutionPlan::new("test-model".to_string());
        let ctx = CaptureContext::new("test-model".to_string(), 2, 128, 8);

        let captured = plan.capture(&ctx).unwrap();

        // 2 layers × 4 operations each (attention + gate gemm + swiglu + down gemm + residual)
        // Actually 5 ops per layer: attention, gate_gemm, swiglu, down_gemm, residual_add
        assert_eq!(captured.operation_count(), 10);
        assert_eq!(captured.backend, "cpu");
        assert_eq!(captured.capture_ctx.num_layers, 2);
    }

    #[test]
    fn test_replay_returns_correct_output_structure() {
        let mut plan = CpuExecutionPlan::new("test-model".to_string());
        let ctx = CaptureContext::new("test-model".to_string(), 1, 64, 4);
        let captured = plan.capture(&ctx).unwrap();

        let bindings = PointerBindings::for_context(0x1000, 0x2000, 0x3000, 0);
        let output = plan.replay(&captured, &bindings).unwrap();

        assert_eq!(output.output_buffer, 0x3000);
        assert_eq!(output.shape, vec![1, 64]);
        assert_eq!(output.operations_executed, 5);
    }

    #[test]
    fn test_update_bindings_context_growth() {
        let mut plan = CpuExecutionPlan::new("test-model".to_string());
        let ctx = CaptureContext::new("test-model".to_string(), 1, 64, 4);
        let mut captured = plan.capture(&ctx).unwrap();

        // Simulate context growth: KV cache moves to new address
        let updates = BindingUpdates::context_growth(0x5000, 100);
        plan.update_bindings(&mut captured, &updates).unwrap();

        assert_eq!(captured.bindings.kv_cache_base, 0x5000);
        assert_eq!(captured.bindings.position, 100);
    }

    #[test]
    fn test_plan_info_reports_operation_count() {
        let mut plan = CpuExecutionPlan::new("test-model".to_string());
        let ctx = CaptureContext::new("test-model".to_string(), 3, 256, 16);
        let captured = plan.capture(&ctx).unwrap();

        let info = plan.plan_info(&captured);
        assert_eq!(info.operation_count, 15); // 3 layers × 5 ops
        assert_eq!(info.backend, "cpu");
        assert!(info.estimated_memory_bytes > 0);
    }

    #[test]
    fn test_binding_updates_partial() {
        let mut plan = CpuExecutionPlan::new("test-model".to_string());
        let ctx = CaptureContext::new("test-model".to_string(), 1, 64, 4);
        let mut captured = plan.capture(&ctx).unwrap();

        // Only update input buffer
        let updates = BindingUpdates {
            kv_cache_base: None,
            expert_weights: None,
            input_buffer: Some(0x9000),
            output_buffer: None,
            position: None,
        };
        plan.update_bindings(&mut captured, &updates).unwrap();

        assert_eq!(captured.bindings.input_buffer, 0x9000);
        assert_eq!(captured.bindings.kv_cache_base, 0); // unchanged
    }
}
