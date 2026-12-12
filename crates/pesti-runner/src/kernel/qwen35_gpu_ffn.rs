//! Stage 5a: device-resident f16 FFN + LM head for the native Qwen3.5 engine.
//!
//! The CPU profile (`qwen35_cpu_profile`) shows FFN 50.8% + LM head 12.1% of
//! decode step time — both pure GEMVs over weights, needing no new kernels:
//! cuBLAS `gemm_f16_d2d` (f32 accumulate) plus the existing `swiglu_f16_n`
//! helper. Weights are converted BF16→f16 once at construction (exact in the
//! normal range; weight magnitudes never approach f16 overflow) and stay
//! resident in VRAM, so a decode step touches ~0.8 MB of PCIe traffic instead
//! of streaming ~5.8 GB of f32 weights through RAM.
//!
//! Attention and GDN sublayers remain on CPU for this increment; the per-layer
//! activation handoff (5 KB up / 5 KB down) is negligible against the compute
//! saved. Stage 5b moves GDN state updates + attention to the device.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use half::f16;

use crate::error::{Result, RunnerError};
use crate::kernel::cuda_bridge::CudaBridge;
use crate::kernel::helper_kernels::HelperKernels;

/// Per-layer FFN weights in device layout `[out, in]` row-major f16
/// (cuBLAS transa=T convention: `y = x @ W^T`).
struct FfnGpuWeights {
    gate: CudaSlice<f16>, // [ffn_dim, n_embd]
    up: CudaSlice<f16>,   // [ffn_dim, n_embd]
    down: CudaSlice<f16>, // [n_embd, ffn_dim]
}

/// GGUF `[in, out]` row-major f32 → device `[out, in]` row-major f16.
fn upload_transposed_f16(
    bridge: &CudaBridge,
    w: &[f32],
    n_in: usize,
    n_out: usize,
) -> Result<CudaSlice<f16>> {
    assert_eq!(w.len(), n_in * n_out, "weight length mismatch");
    let mut buf = vec![f16::from_f32(0.0); n_out * n_in];
    for i in 0..n_in {
        let row = &w[i * n_out..(i + 1) * n_out];
        for (o, &v) in row.iter().enumerate() {
            buf[o * n_in + i] = f16::from_f32(v);
        }
    }
    let mut dev = bridge.alloc_f16(n_in * n_out)?;
    bridge.h2d_f16(&buf, &mut dev)?;
    Ok(dev)
}

/// GGUF row-major f32 → device same-layout f16 (no transpose).
fn upload_f16(bridge: &CudaBridge, w: &[f32]) -> Result<CudaSlice<f16>> {
    let buf: Vec<f16> = w.iter().map(|&v| f16::from_f32(v)).collect();
    let mut dev = bridge.alloc_f16(w.len())?;
    bridge.h2d_f16(&buf, &mut dev)?;
    Ok(dev)
}

/// Device-resident FFN + LM head session (stage 5a).
///
/// Build with [`Qwen35GpuFfn::new`], then attach to a
/// `Qwen35NativeModel` via `attach_gpu_ffn`; the model's FFN sublayers and LM
/// head route through this session while attached. All other ops (norms,
/// attention, GDN state) stay on CPU.
pub struct Qwen35GpuFfn {
    bridge: &'static CudaBridge,
    helper_kernels: HelperKernels,
    n_embd: usize,
    ffn_dim: usize,
    vocab_size: usize,
    layers: Vec<FfnGpuWeights>,
    /// LM head, `[vocab_size, n_embd]` row-major f16 (already device layout).
    head: CudaSlice<f16>,
    // Reused scratch buffers (single stream → no aliasing across steps).
    x2: CudaSlice<f16>,      // [n_embd] FFN input
    gate: CudaSlice<f16>,    // [ffn_dim] SwiGLU gate (in-place result)
    up: CudaSlice<f16>,      // [ffn_dim] SwiGLU up
    down: CudaSlice<f16>,    // [n_embd] FFN output
    head_in: CudaSlice<f16>, // [n_embd] LM head input
    logits: CudaSlice<f16>,  // [vocab_size]
}

impl Qwen35GpuFfn {
    /// Upload all FFN + head weights and allocate scratch buffers.
    ///
    /// `layer_ffn(li)` returns `(gate, up, down)` slices in GGUF layout:
    /// gate/up `[n_embd, ffn_dim]`, down `[ffn_dim, n_embd]`. `lm_head` is
    /// `[vocab_size, n_embd]` (tied embeddings or separate output head).
    pub fn new<'a>(
        n_layers: usize,
        n_embd: usize,
        ffn_dim: usize,
        vocab_size: usize,
        layer_ffn: impl Fn(usize) -> (&'a [f32], &'a [f32], &'a [f32]),
        lm_head: &'a [f32],
    ) -> Result<Self> {
        let bridge = crate::kernel::cuda_bridge::get_bridge();
        let helper_kernels = HelperKernels::new(bridge.context().clone(), bridge.stream().clone())
            .map_err(RunnerError::Kernel)?;

        let mut layers = Vec::with_capacity(n_layers);
        for li in 0..n_layers {
            let (gate_w, up_w, down_w) = layer_ffn(li);
            layers.push(FfnGpuWeights {
                gate: upload_transposed_f16(bridge, gate_w, n_embd, ffn_dim)?,
                up: upload_transposed_f16(bridge, up_w, n_embd, ffn_dim)?,
                down: upload_transposed_f16(bridge, down_w, ffn_dim, n_embd)?,
            });
        }
        let head = upload_f16(bridge, lm_head)?;

        Ok(Self {
            bridge,
            helper_kernels,
            n_embd,
            ffn_dim,
            vocab_size,
            layers,
            head,
            x2: bridge.alloc_f16(n_embd)?,
            gate: bridge.alloc_f16(ffn_dim)?,
            up: bridge.alloc_f16(ffn_dim)?,
            down: bridge.alloc_f16(n_embd)?,
            head_in: bridge.alloc_f16(n_embd)?,
            logits: bridge.alloc_f16(vocab_size)?,
        })
    }

    /// FFN sublayer on device: `y2 = down(silu(gate(x2)) * up(x2))`.
    ///
    /// `x2` is the post-norm FFN input (f32, host). Returns the sublayer
    /// output (f32, host) ready for the residual add.
    pub fn ffn_sublayer(&mut self, li: usize, x2: &[f32]) -> Result<Vec<f32>> {
        let bridge = self.bridge;
        let stream = bridge.stream();

        // Upload normed input (f32 → f16 on host; 5 KB per layer).
        let x2_f16: Vec<f16> = x2.iter().map(|&v| f16::from_f32(v)).collect();
        bridge.h2d_f16(&x2_f16, &mut self.x2)?;

        let w = &self.layers[li];
        bridge.gemm_f16_d2d(
            &self.x2,
            &w.gate,
            &mut self.gate,
            1,
            self.ffn_dim,
            self.n_embd,
        )?;
        bridge.gemm_f16_d2d(&self.x2, &w.up, &mut self.up, 1, self.ffn_dim, self.n_embd)?;

        // SwiGLU in place on the gate buffer.
        let gate_ptr = self.gate.device_ptr(stream).0;
        let up_ptr = self.up.device_ptr(stream).0;
        let out_ptr = self.gate.device_ptr_mut(stream).0;
        self.helper_kernels
            .swiglu_f16_n(out_ptr, gate_ptr, up_ptr, self.ffn_dim)
            .map_err(RunnerError::Kernel)?;

        bridge.gemm_f16_d2d(
            &self.gate,
            &w.down,
            &mut self.down,
            1,
            self.n_embd,
            self.ffn_dim,
        )?;

        // Download result (synchronous memcpy on the same stream).
        let mut out_f16 = vec![f16::from_f32(0.0); self.n_embd];
        bridge.d2h_f16(&self.down, &mut out_f16)?;
        Ok(out_f16.iter().map(|v| v.to_f32()).collect())
    }

    /// LM head on device: `logits = head @ h`. Returns the f32 vocab
    /// distribution.
    pub fn lm_head(&mut self, h: &[f32]) -> Result<Vec<f32>> {
        let bridge = self.bridge;
        let h_f16: Vec<f16> = h.iter().map(|&v| f16::from_f32(v)).collect();
        bridge.h2d_f16(&h_f16, &mut self.head_in)?;
        bridge.gemm_f16_d2d(
            &self.head_in,
            &self.head,
            &mut self.logits,
            1,
            self.vocab_size,
            self.n_embd,
        )?;
        let mut out_f16 = vec![f16::from_f32(0.0); self.vocab_size];
        bridge.d2h_f16(&self.logits, &mut out_f16)?;
        Ok(out_f16.iter().map(|v| v.to_f32()).collect())
    }

    /// Total device weight bytes resident (FFN + head), for reporting.
    pub fn resident_weight_bytes(&self) -> usize {
        let per_layer = 3 * self.ffn_dim * self.n_embd * 2;
        self.layers.len() * per_layer + self.vocab_size * self.n_embd * 2
    }
}
