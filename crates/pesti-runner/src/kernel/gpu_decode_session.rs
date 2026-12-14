//! GPU-resident decode session for PESTI inference.
//!
//! Eliminates H2D/D2H round-trips between layers by keeping all intermediate
//! results in VRAM. Pre-allocates buffers once and reuses them across all
//! decode steps, reducing per-token overhead from ~224 PCIe transfers to 2
//! (one input upload, one output download).

use crate::error::Result;
use crate::kernel::cuda_bridge::{CudaBridge, get_bridge};
use crate::kernel::helper_kernels::HelperKernels;
use cudarc::driver::{DevicePtr, DevicePtrMut};
use half::f16;

/// Pre-allocated GPU buffers for one decode step.
///
/// Sized for a single token (batch_size=1) with the model's embedding dimension.
/// Buffers are reused across all layers and all decode steps — no per-call allocation.
pub struct GpuDecodeBuffers {
    /// Input hidden state buffer [n_embd] f16
    pub hidden_in: cudarc::driver::CudaSlice<f16>,
    /// Output hidden state buffer [n_embd] f16 (accumulates residual)
    pub hidden_out: cudarc::driver::CudaSlice<f16>,
    /// Q projection output [n_heads * head_dim] f16
    pub q_buf: cudarc::driver::CudaSlice<f16>,
    /// K projection output [n_kv_heads * head_dim] f16
    pub k_buf: cudarc::driver::CudaSlice<f16>,
    /// V projection output [n_kv_heads * head_dim] f16
    pub v_buf: cudarc::driver::CudaSlice<f16>,
    /// Attention output [n_embd] f16
    pub attn_out: cudarc::driver::CudaSlice<f16>,
    /// Post-attention hidden state [n_embd] f16
    pub post_attn: cudarc::driver::CudaSlice<f16>,
    /// FFN gate projection output [intermediate_size] f16
    pub gate_buf: cudarc::driver::CudaSlice<f16>,
    /// FFN up projection output [intermediate_size] f16
    pub up_buf: cudarc::driver::CudaSlice<f16>,
    /// FFN down projection output [n_embd] f16
    pub down_buf: cudarc::driver::CudaSlice<f16>,
    /// Logits buffer [vocab_size] f16 (final output, converted to f32 on CPU)
    pub logits: cudarc::driver::CudaSlice<f16>,

    /// Model dimensions for buffer management
    pub n_embd: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
}

impl GpuDecodeBuffers {
    /// Allocate all buffers for a model with the given dimensions.
    /// Called once at session creation; buffers persist for the lifetime of the session.
    pub fn new(
        n_embd: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        intermediate_size: usize,
        vocab_size: usize,
    ) -> Result<Self> {
        let bridge = get_bridge();

        let q_size = n_heads * head_dim;
        let kv_size = n_kv_heads * head_dim;

        Ok(GpuDecodeBuffers {
            hidden_in: bridge.alloc_f16(n_embd)?,
            hidden_out: bridge.alloc_f16(n_embd)?,
            q_buf: bridge.alloc_f16(q_size)?,
            k_buf: bridge.alloc_f16(kv_size)?,
            v_buf: bridge.alloc_f16(kv_size)?,
            attn_out: bridge.alloc_f16(n_embd)?,
            post_attn: bridge.alloc_f16(n_embd)?,
            gate_buf: bridge.alloc_f16(intermediate_size)?,
            up_buf: bridge.alloc_f16(intermediate_size)?,
            down_buf: bridge.alloc_f16(n_embd)?,
            logits: bridge.alloc_f16(vocab_size)?,

            n_embd,
            n_heads,
            n_kv_heads,
            head_dim,
            intermediate_size,
            vocab_size,
        })
    }

    /// Total VRAM used by these buffers in bytes.
    pub fn total_bytes(&self) -> usize {
        let f16_bytes = (2 * self.n_embd
            + self.n_heads * self.head_dim
            + 2 * self.n_kv_heads * self.head_dim
            + 3 * self.n_embd
            + 2 * self.intermediate_size
            + self.vocab_size)
            * std::mem::size_of::<f16>();
        f16_bytes
    }
}

/// A GPU decode session that performs the entire forward pass in VRAM.
///
/// Usage:
/// 1. Create session with model dimensions and layer weight handles
/// 2. For each decode step: call `decode_step(token_id, start_pos)`
/// 3. Read logits from `logits()` after each step
/// 4. Drop session to free all GPU buffers
pub struct GpuDecodeSession {
    pub(crate) buffers: GpuDecodeBuffers,
    pub(crate) n_layers: usize,
    pub(crate) helper_kernels: Option<HelperKernels>,

    /// Per-layer weight handles on GPU (f16). These are the same weights used
    /// by the existing GpuLinearLayer path — we just reference them here.
    pub(crate) layer_weights: Vec<LayerGpuWeights>,

    /// Output head weights [vocab_size, n_embd] f16 on GPU
    pub(crate) output_head_w: Option<cudarc::driver::CudaSlice<f16>>,
}

/// GPU weight handles for one transformer layer.
pub struct LayerGpuWeights {
    /// Q projection weights [n_heads*head_dim, n_embd] f16 (row-major)
    pub wq: cudarc::driver::CudaSlice<f16>,
    /// K projection weights [n_kv_heads*head_dim, n_embd] f16
    pub wk: cudarc::driver::CudaSlice<f16>,
    /// V projection weights [n_kv_heads*head_dim, n_embd] f16
    pub wv: cudarc::driver::CudaSlice<f16>,
    /// Output projection weights [n_embd, n_heads*head_dim] f16
    pub wo: cudarc::driver::CudaSlice<f16>,
    /// FFN gate weights [intermediate_size, n_embd] f16
    pub w_gate: cudarc::driver::CudaSlice<f16>,
    /// FFN up weights [intermediate_size, n_embd] f16
    pub w_up: cudarc::driver::CudaSlice<f16>,
    /// FFN down weights [n_embd, intermediate_size] f16
    pub w_down: cudarc::driver::CudaSlice<f16>,
}

impl GpuDecodeSession {
    /// Create a new GPU decode session.
    ///
    /// `layer_weights` must be pre-uploaded to GPU in the correct layout:
    /// - Projection weights are [out_features, in_features] row-major f16
    ///   (i.e., W[i][j] = weight from input j to output i)
    /// - This matches cuBLAS GEMM with transa=T: C = X @ W^T
    pub fn new(
        n_layers: usize,
        buffers: GpuDecodeBuffers,
        layer_weights: Vec<LayerGpuWeights>,
        output_head_w: Option<cudarc::driver::CudaSlice<f16>>,
        helper_kernels: Option<HelperKernels>,
    ) -> Self {
        assert_eq!(layer_weights.len(), n_layers);
        GpuDecodeSession {
            buffers,
            n_layers,
            layer_weights,
            output_head_w,
            helper_kernels,
        }
    }

    /// Perform one decode step entirely on GPU.
    ///
    /// 1. Uploads input embedding to `hidden_in` buffer (single H2D)
    /// 2. Runs all transformer layers using D2D GEMMs (no host round-trips)
    /// 3. Applies output head to produce logits in `logits` buffer
    /// 4. Synchronizes and returns
    ///
    /// Returns the logits as a CPU f32 vector (single D2H transfer at the end).
    pub fn decode_step(&mut self, input_embedding: &[f32], start_pos: usize) -> Result<Vec<f32>> {
        let bridge = get_bridge();

        // Copy dimensions before mutable borrow
        let vocab_size = self.buffers.vocab_size;
        let n_embd = self.buffers.n_embd;

        // Convert input to f16 and upload (single H2D transfer)
        let input_f16: Vec<f16> = input_embedding.iter().map(|&x| f16::from_f32(x)).collect();
        bridge.h2d_f16(&input_f16, &mut self.buffers.hidden_in)?;

        // Run all layers on GPU (pass buffers mutably to avoid borrow conflict with layer_weights)
        let hk_ref = self.helper_kernels.as_ref();
        for (layer_idx, weights) in self.layer_weights.iter().enumerate() {
            Self::forward_layer_gpu_impl(
                &bridge,
                &mut self.buffers,
                weights,
                hk_ref,
                layer_idx,
                start_pos,
            )?;
        }

        // Apply output head if available: logits = hidden_out @ W_head^T
        if let Some(ref head_w) = self.output_head_w {
            bridge.gemm_f16_d2d(
                &self.buffers.hidden_out, // [1, n_embd] f16
                head_w,                   // [vocab_size, n_embd] f16
                &mut self.buffers.logits, // [1, vocab_size] f16
                1,
                vocab_size,
                n_embd,
            )?;
        }

        // Sync to ensure all operations complete before reading
        bridge.sync()?;

        // Single D2H transfer for final logits (f16 -> f32 conversion on CPU)
        let mut logits_f16 = vec![f16::from_f32(0.0); vocab_size];
        bridge.d2h_f16(&self.buffers.logits, &mut logits_f16)?;
        let logits: Vec<f32> = logits_f16.iter().map(|&x| f32::from(x)).collect();

        Ok(logits)
    }

    /// Run one transformer layer entirely on GPU.
    ///
    /// Residual connection pattern (simplified placeholder — see TODOs):
    ///   hidden_out = attn(norm(hidden_in))  [placeholder: no residual add yet]
    ///   hidden_out = ffn(norm(hidden_out))  [placeholder: no residual add yet]
    fn forward_layer_gpu_impl(
        bridge: &CudaBridge,
        bufs: &mut GpuDecodeBuffers,
        weights: &LayerGpuWeights,
        helper_kernels: Option<&HelperKernels>,
        _layer_idx: usize,
        _start_pos: usize,
    ) -> Result<()> {
        let stream = bridge.stream();

        // Copy dimensions before mutable borrow
        let n_embd = bufs.n_embd;
        let q_size = bufs.n_heads * bufs.head_dim;
        let kv_size = bufs.n_kv_heads * bufs.head_dim;
        let inter_size = bufs.intermediate_size;

        // 2a. Q projection: q_buf = hidden_in @ Wq^T
        bridge.gemm_f16_d2d(
            &bufs.hidden_in,
            &weights.wq,
            &mut bufs.q_buf,
            1,
            q_size,
            n_embd,
        )?;

        // 2b. K projection: k_buf = hidden_in @ Wk^T
        bridge.gemm_f16_d2d(
            &bufs.hidden_in,
            &weights.wk,
            &mut bufs.k_buf,
            1,
            kv_size,
            n_embd,
        )?;

        // 2c. V projection: v_buf = hidden_in @ Wv^T
        bridge.gemm_f16_d2d(
            &bufs.hidden_in,
            &weights.wv,
            &mut bufs.v_buf,
            1,
            kv_size,
            n_embd,
        )?;

        // 3. Attention: attn_out = attention(q_buf, k_buf, v_buf)
        // TODO: Integrate with existing fused_decode_attention kernel using GPU buffers.
        // Placeholder: use q_buf directly as attention output (no separate attn_out buffer).

        // 4. Output projection: post_attn = q_buf @ Wo^T (q_buf acts as attention output)
        bridge.gemm_f16_d2d(
            &bufs.q_buf,
            &weights.wo,
            &mut bufs.post_attn,
            1,
            n_embd,
            q_size,
        )?;

        // 5. Residual: hidden_out = hidden_in + post_attn
        if let Some(hk) = helper_kernels {
            let hidden_in_ptr = bufs.hidden_in.device_ptr(stream).0;
            let post_attn_ptr = bufs.post_attn.device_ptr(stream).0;
            let hidden_out_ptr = bufs.hidden_out.device_ptr_mut(stream).0;
            hk.vec_add_f16(hidden_out_ptr, hidden_in_ptr, post_attn_ptr, n_embd)
                .map_err(|e| crate::error::RunnerError::Kernel(e))?;
        } else {
            // Fallback without helper kernels: use post_attn as hidden_out (no residual).
            std::mem::swap(&mut bufs.hidden_out, &mut bufs.post_attn);
        }

        // 6a. FFN gate projection: gate_buf = hidden_out @ W_gate^T
        bridge.gemm_f16_d2d(
            &bufs.hidden_out,
            &weights.w_gate,
            &mut bufs.gate_buf,
            1,
            inter_size,
            n_embd,
        )?;

        // 6b. FFN up projection: up_buf = hidden_out @ W_up^T
        bridge.gemm_f16_d2d(
            &bufs.hidden_out,
            &weights.w_up,
            &mut bufs.up_buf,
            1,
            inter_size,
            n_embd,
        )?;

        // 6c. SwiGLU: gate_buf = silu(gate_buf) * up_buf (in-place on gate_buf)
        if let Some(hk) = helper_kernels {
            let gate_ptr = bufs.gate_buf.device_ptr_mut(stream).0;
            let up_ptr = bufs.up_buf.device_ptr(stream).0;
            hk.swiglu_f16_n(gate_ptr, gate_ptr, up_ptr, inter_size)
                .map_err(|e| crate::error::RunnerError::Kernel(e))?;
        }

        // 6d. FFN down projection: down_buf = gate_buf @ W_down^T
        bridge.gemm_f16_d2d(
            &bufs.gate_buf,
            &weights.w_down,
            &mut bufs.down_buf,
            1,
            n_embd,
            inter_size,
        )?;

        // 7. Residual: hidden_out = hidden_out + down_buf
        if let Some(hk) = helper_kernels {
            let hidden_out_ptr = bufs.hidden_out.device_ptr(stream).0;
            let down_ptr = bufs.down_buf.device_ptr(stream).0;
            let out_ptr = bufs.hidden_out.device_ptr_mut(stream).0;
            hk.vec_add_f16(out_ptr, hidden_out_ptr, down_ptr, n_embd)
                .map_err(|e| crate::error::RunnerError::Kernel(e))?;
        } else {
            // Fallback without helper kernels: use down_buf as hidden_out (no residual).
            std::mem::swap(&mut bufs.hidden_out, &mut bufs.down_buf);
        }

        Ok(())
    }
}

impl Drop for GpuDecodeSession {
    fn drop(&mut self) {
        // Buffers are freed when CudaSlice drops (cudarc handles cleanup)
    }
}
