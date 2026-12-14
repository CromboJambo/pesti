//! Candle-core tensor bridge — converts PESTI's DeviceBuffer<f16> to candle-core Tensor.
//!
//! This provides GPU-accelerated tensor operations for PESTI's dispatch layer
//! using candle-core's CUDA backend. When CUDA is available, operations run on GPU;
//! otherwise they fall back to CPU.
//!
//! ## Architecture
//!
//! ```text
//! DeviceBuffer<f16> (PESTI)
//!     │
//!     ├── to_tensor() → Tensor (candle-core)
//!     ├── from_tensor(Tensor) → DeviceBuffer<f16>
//!     ├── rope() → Tensor (RoPE with cos/sin)
//!     ├── sdpa() → Tensor (scaled dot-product attention)
//!     └── gemm() → Tensor (GEMM via matmul)
//! ```
//!
//! ## CUDA Backend
//!
//! candle-core uses `cudarc` under the hood for CUDA. When `Device::Cuda` is used,
//! operations automatically route to GPU. The bridge manages device selection
//! transparently.

use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;
use candle_nn::ops::{sigmoid, softmax};
use half::f16;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Mutex, OnceLock};

/// GPU weight cache: maps (pointer, length) → cached tensor on GPU.
/// Avoids redundant H2D transfers of the same weight buffer across decode steps.
struct WeightCache {
    tensors: HashMap<CacheKey, Tensor>,
}

impl WeightCache {
    fn new() -> Self {
        Self {
            tensors: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone)]
struct CacheKey {
    ptr: usize,
    len: usize,
    rows: usize,
    cols: usize,
}

impl Hash for CacheKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.ptr.hash(state);
        self.len.hash(state);
        self.rows.hash(state);
        self.cols.hash(state);
    }
}

impl PartialEq for CacheKey {
    fn eq(&self, other: &Self) -> bool {
        self.ptr == other.ptr
            && self.len == other.len
            && self.rows == other.rows
            && self.cols == other.cols
    }
}

impl Eq for CacheKey {}

static WEIGHT_CACHE: OnceLock<Mutex<WeightCache>> = OnceLock::new();

fn weight_cache() -> &'static Mutex<WeightCache> {
    WEIGHT_CACHE.get_or_init(|| Mutex::new(WeightCache::new()))
}

/// Get or create cached GPU tensor for a weight buffer.
fn get_or_cache_weight(
    data: &[f16],
    shape_rows: usize,
    shape_cols: usize,
) -> Result<Tensor, candle_core::Error> {
    let key = CacheKey {
        ptr: data.as_ptr() as usize,
        len: data.len(),
        rows: shape_rows,
        cols: shape_cols,
    };

    let cache = weight_cache();
    let mut guard = cache.lock().unwrap();

    if let Some(tensor) = guard.tensors.get(&key).cloned() {
        return Ok(tensor);
    }

    // Not cached — upload to GPU
    let tensor = Tensor::from_vec(data.to_vec(), (shape_rows, shape_cols), bridge_device())?;
    guard.tensors.insert(key, tensor.clone());
    drop(guard);

    Ok(tensor)
}

/// GPU device singleton for the bridge.
///
/// Lazily initializes a CUDA device if available, otherwise falls back to CPU.
static BRIDGE_DEVICE: OnceLock<Device> = OnceLock::new();

/// Get the bridge's GPU device.
///
/// Returns CUDA device if available, otherwise CPU.
pub fn bridge_device() -> &'static Device {
    BRIDGE_DEVICE.get_or_init(|| {
        // Try CUDA first
        if let Ok(device) = Device::new_cuda(0) {
            return device;
        }
        // Fallback to CPU
        Device::Cpu
    })
}

/// Whether the bridge is actually running on a CUDA device.
///
/// `candle-core` is only built with its `cuda` feature when the workspace
/// enables it. When it is NOT, `Device::new_cuda(0)` fails and the bridge
/// silently falls back to CPU — in which case the candle_bridge "GPU" ops are
/// just a slower CPU path (and the attention shapes there are not yet correct
/// for GQA). Callers that want a *real* GPU path must check this before
/// routing through `candle_bridge`; otherwise they should use the native
/// CPU dispatch kernels, which are correct.
pub fn bridge_is_cuda() -> bool {
    bridge_device().is_cuda()
}

/// Convert a `DeviceBuffer<f16>` to a candle-core `Tensor` (F16).
///
/// Uses true f16 tensors on GPU for half the memory footprint.
pub fn f16_to_tensor(
    data: &[f16],
    shape: &[usize],
    device: Option<&Device>,
) -> Result<Tensor, candle_core::Error> {
    let device = match device {
        Some(d) => d.clone(),
        None => bridge_device().clone(),
    };
    // Convert to Vec<f16> for candle-core's F16 tensor support
    Tensor::from_vec(data.to_vec(), shape, &device)
}

/// Convert a candle-core `Tensor` (f32) back to `DeviceBuffer<f16>`.
pub fn tensor_to_f16(tensor: &Tensor) -> Result<Vec<f16>, candle_core::Error> {
    match tensor.dtype() {
        DType::F16 => {
            let f16_data: Vec<f16> = tensor.to_vec1()?;
            Ok(f16_data)
        }
        _ => {
            let f32_data: Vec<f32> = tensor.to_vec1()?;
            Ok(f32_data.iter().map(|&x| f16::from_f32(x)).collect())
        }
    }
}

/// Convert a candle-core `Tensor` (f32) to host f32 Vec.
pub fn tensor_to_f32(tensor: &Tensor) -> Result<Vec<f32>, candle_core::Error> {
    tensor.to_vec1()
}

/// Flatten any-rank tensor to a 1D vec of f32 on the host (auto-detects dtype).
pub fn tensor_to_f32_flat(tensor: &Tensor) -> Result<Vec<f32>, candle_core::Error> {
    let shape = tensor.shape();
    let mut total = 1;
    for dim in shape.dims() {
        total *= dim;
    }
    let flat = tensor.reshape((total,))?;
    match flat.dtype() {
        DType::F32 => flat.to_vec1(),
        DType::F16 => {
            let f16_data: Vec<half::f16> = flat.to_vec1()?;
            Ok(f16_data.iter().map(|&x| x.to_f32()).collect())
        }
        dt => Err(candle_core::Error::Msg(format!(
            "tensor_to_f32_flat: expected F32 or F16, got {:?}",
            dt
        ))),
    }
}

/// Apply Rotary Positional Embedding (RoPE) using candle-core ops.
///
/// Computes RoPE on the last dimension of the input tensor:
/// ```text
/// x_rotated[i, j] = x[i, j] * cos(j) - x[i, j+dim//2] * sin(j)
/// x_rotated[i, j+dim//2] = x[i, j] * sin(j) + x[i, j+dim//2] * cos(j)
/// ```
///
/// # Arguments
/// * `x` — Input tensor [batch, seq_len, heads, head_dim] or similar
/// * `cos` — Cosine embeddings [seq_len, half_dim]
/// * `sin` — Sine embeddings [seq_len, half_dim]
/// * `offset` — Sequence offset for KV cache continuation
pub fn apply_rope(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    offset: usize,
) -> Result<Tensor, candle_core::Error> {
    let dims = x.dims();
    let last_dim = *dims
        .last()
        .ok_or(candle_core::Error::Msg("x has no last dim".into()))?;
    let half_dim = last_dim / 2;

    // Split x into two halves along the last dimension
    let x0 = x.narrow(dims.len() - 1, 0, half_dim)?;
    let x1 = x.narrow(dims.len() - 1, half_dim, half_dim)?;

    // Extract the appropriate row from cos/sin based on offset
    // cos/sin have shape [seq_len, half_dim]; we need the row at `offset`
    let cos_row = cos.narrow(0, offset, 1)?; // [1, half_dim]
    let sin_row = sin.narrow(0, offset, 1)?; // [1, half_dim]

    // Reshape to match x's shape: unsqueeze for each dimension except last
    // Build target shape with 1s in all dims except last which is half_dim
    let mut cos_target_shape = Vec::with_capacity(dims.len());
    for _ in 0..dims.len() - 1 {
        cos_target_shape.push(1);
    }
    cos_target_shape.push(half_dim);

    let cos_expanded = cos_row.reshape(cos_target_shape.clone())?;
    let sin_expanded = sin_row.reshape(cos_target_shape)?;

    // Now broadcast to match x0's shape
    let cos_bcast = cos_expanded.broadcast_as(x0.shape())?;
    let sin_bcast = sin_expanded.broadcast_as(x0.shape())?;

    // Apply rotation: x0 * cos - x1 * sin, x1 * cos + x0 * sin
    let x0_cos = (&x0 * &cos_bcast)?;
    let x1_sin = (&x1 * &sin_bcast)?;
    let part0 = (&x0_cos - &x1_sin)?;

    let x1_cos = (&x1 * &cos_bcast)?;
    let x0_sin = (&x0 * &sin_bcast)?;
    let part1 = (&x1_cos + &x0_sin)?;

    // Concatenate back together along the last dimension
    Tensor::cat(&[part0, part1], dims.len() - 1)
}

/// Compute RoPE embeddings (cos/sin) for a given sequence length, directly in f16.
///
/// Uses the standard RoPE formula, computed in pure Rust on CPU to avoid
/// candle-core's internal CUDA kernel compilation which targets incompatible
/// PTX versions on some drivers. Values are computed in f32 then cast to f16
/// on CPU before transfer, avoiding GPU dtype conversion kernels entirely.
///
/// ```text
/// cos = cos(pos / 10000^(2j/d))
/// sin = sin(pos / 10000^(2j/d))
/// ```
///
/// # Arguments
/// * `seq_len` — Sequence length
/// * `head_dim` — Dimension per attention head
/// * `base` — RoPE base (typically 10000.0)
/// * `start_pos` — Global position of the first row. Decoding at position p
///   needs rows p..p+seq_len, not 0..seq_len — callers that pass a start_pos
///   offset to `apply_rope` must build embeddings for those positions.
pub fn rope_embeddings(
    seq_len: usize,
    head_dim: usize,
    base: f32,
    start_pos: usize,
) -> Result<(Tensor, Tensor), candle_core::Error> {
    let dim = head_dim / 2;

    // Compute inverse frequencies in pure Rust (no tensor ops)
    let inv_freq: Vec<f32> = (0..dim)
        .map(|i| base.powf(-(i as f32 * 2.0) / head_dim as f32))
        .collect();

    // Compute all cos/sin values on CPU in pure Rust, directly as f16
    let mut cos_data = Vec::with_capacity(seq_len * dim);
    let mut sin_data = Vec::with_capacity(seq_len * dim);

    for pos in start_pos..start_pos + seq_len {
        let pos_f = pos as f32;
        for &freq in &inv_freq {
            let angle = pos_f * freq;
            cos_data.push(half::f16::from_f32(angle.cos()));
            sin_data.push(half::f16::from_f32(angle.sin()));
        }
    }

    // Transfer pre-computed f16 data to GPU as tensors (no kernel compilation)
    let device = bridge_device();
    let cos = Tensor::from_vec(cos_data, (seq_len, dim), device)?;
    let sin = Tensor::from_vec(sin_data, (seq_len, dim), device)?;

    Ok((cos, sin))
}

/// Scaled Dot-Product Attention (SDPA) using candle-core ops.
///
/// Computes: `softmax(Q @ K^T / sqrt(head_dim)) @ V`
///
/// # Arguments
/// * `q` — Query tensor [batch, seq_q, n_heads, head_dim]
/// * `k` — Key tensor [batch, seq_k, n_heads, head_dim]
/// * `v` — Value tensor [batch, seq_k, n_heads, head_dim]
/// * `scale` — Attention scale (1/sqrt(head_dim))
pub fn sdpa(q: &Tensor, k: &Tensor, v: &Tensor, scale: f32) -> Result<Tensor, candle_core::Error> {
    let (_, seq_q, _, _) = q.dims4()?;
    let (_, seq_k, _, _) = k.dims4()?;

    // Q @ K^T: [batch, seq_q, n_heads, seq_k]
    let attn_weights = q.matmul(&k.transpose(2, 3)?)?;

    // Scale: attn_weights * scale
    let scale_tensor = Tensor::new(scale, bridge_device())?;
    let attn_weights = (&attn_weights * &scale_tensor)?;

    // Create causal mask: 0 where i >= j, -inf where i < j
    let mask_shape = (seq_q, seq_k);
    let mut mask_data = vec![0.0f32; seq_q * seq_k];
    for i in 0..seq_q {
        for j in 0..seq_k {
            if i < j {
                mask_data[i * seq_k + j] = -1e9;
            }
        }
    }

    let mask = Tensor::from_vec(mask_data, mask_shape, bridge_device())?;
    let attn_weights = (&attn_weights + &mask)?;

    // Softmax along last dimension
    let attn_weights = softmax(&attn_weights, candle_core::D::Minus1)?;

    // attn_weights @ V: [batch, seq_q, n_heads, seq_k] @ [batch, seq_k, n_heads, head_dim]
    // → [batch, seq_q, n_heads, head_dim]
    attn_weights.matmul(v)
}

/// GEMM: matrix multiply on GPU via candle-core.
///
/// Computes: `C = alpha * (A @ B) + beta * C`
///
/// # Arguments
/// * `a` — Input A [m, k]
/// * `b` — Input B [k, n]
/// * `c` — Optional bias/output [n]
/// * `alpha` — Scale for A @ B
/// * `beta` — Scale for C
pub fn gemm(
    a: &[f16],
    b: &[f16],
    c: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    alpha: f32,
    beta: f32,
) -> Result<Vec<f32>, candle_core::Error> {
    // Cache the weight matrix (b) on GPU — it's reused across decode steps.
    // The activation tensor (a) changes every step so upload it fresh.
    let b_t = get_or_cache_weight(b, k, n)?;

    gemm_with_tensor_a_and_cached_b(a, m, k, &b_t, c, n, alpha, beta)
}

/// GEMM with fresh activation upload and cached weight tensor.
fn gemm_with_tensor_a_and_cached_b(
    a: &[f16],
    m: usize,
    k: usize,
    b_t: &Tensor,
    c: Option<&[f32]>,
    n: usize,
    alpha: f32,
    beta: f32,
) -> Result<Vec<f32>, candle_core::Error> {
    let device = bridge_device();

    // Upload fresh activation tensor (changes every step)
    let a_t = Tensor::from_vec(a.to_vec(), (m, k), device)?;

    gemm_with_tensors(&a_t, b_t, c, m, k, n, alpha, beta)
}

/// GEMM from pre-built GPU tensors: `C = alpha * (A @ B) + beta * C`.
///
/// `a` — [m, k] tensor, `b` — [k, n] tensor (typically a cached, transposed
/// weight matrix uploaded once at model construction).
///
/// Callers that run the same weight through many forward passes (decode
/// steps) should build `b` once with [`Tensor::from_vec`] and call this,
/// instead of [`gemm`] which re-converts and re-uploads the full weight
/// matrix to the device on every call.
pub fn gemm_with_tensors(
    a_t: &Tensor,
    b_t: &Tensor,
    c: Option<&[f32]>,
    m: usize,
    _k: usize,
    n: usize,
    alpha: f32,
    beta: f32,
) -> Result<Vec<f32>, candle_core::Error> {
    let device = bridge_device();

    // Normalize dtypes: if either operand is F16, convert both to F32 for matmul.
    // Candle-core's matmul requires matching dtypes; we always want F32 results.
    let a_for_matmul = match a_t.dtype() {
        DType::F16 => a_t.to_dtype(DType::F32)?,
        _ => a_t.clone(),
    };
    let b_for_matmul = match b_t.dtype() {
        DType::F16 => b_t.to_dtype(DType::F32)?,
        _ => b_t.clone(),
    };

    // A @ B
    let mut result = a_for_matmul.matmul(&b_for_matmul)?;

    // alpha * result
    if alpha != 1.0 {
        let alpha_t = Tensor::new(alpha, device)?;
        result = (&result * &alpha_t)?;
    }

    // beta * c + result
    if let Some(c_data) = c {
        let c_t = Tensor::from_vec(c_data.to_vec(), (1, n), device)?;
        let c_broadcast = c_t.broadcast_as((m, n))?;
        if beta != 0.0 {
            let beta_t = Tensor::new(beta, device)?;
            result = (&result + &(&c_broadcast * &beta_t)?)?;
        } else {
            result = (&result + &c_broadcast)?;
        }
    } else if beta != 0.0 {
        // Zero output with beta scale (shouldn't happen, but handle it)
        let zeros = Tensor::zeros((m, n), DType::F32, device)?;
        let beta_t = Tensor::new(beta, device)?;
        result = (&result + &(&zeros * &beta_t)?)?;
    }

    result
        .to_vec2::<f32>()
        .map(|mat| mat.into_iter().flatten().collect())
}

/// Apply RMSNorm (Root Mean Square Layer Normalization).
///
/// ```text
/// rms = sqrt(mean(x^2) + eps)
/// output = x / rms
/// ```
pub fn rms_norm(x: &Tensor, eps: f64) -> Result<Tensor, candle_core::Error> {
    let variance = (x * x)?.mean_keepdim(candle_core::D::Minus1)?;
    let normed = (x / (variance + eps)?.sqrt()?)?;
    Ok(normed)
}

/// CPU-optimized GEMM using candle-core's Tensor operations (f32).
///
/// Uses candle-core's internal `gemm` crate (SIMD-optimized with rayon parallelism)
/// instead of naive triple-loop matmul. Weights are cached as tensors to avoid
/// re-creation on every forward pass.
///
/// # Arguments
/// * `a` — Input activation [m, k] (f32, row-major)
/// * `b_t` — Cached weight tensor [k, n] (f32, must be contiguous)
/// * `bias` — Optional bias [n] added to each output row
///
/// Returns: Output [m, n] flattened row-major f32.
pub fn cpu_gemm_f32(
    a: &[f32],
    m: usize,
    k: usize,
    b_t: &Tensor,
    bias: Option<&[f32]>,
) -> Result<Vec<f32>, candle_core::Error> {
    // Create input tensor on CPU (contiguous f32)
    let a_t = Tensor::from_vec(a.to_vec(), (m, k), &Device::Cpu)?;

    // Ensure weight tensor is F32 and contiguous
    let b_for_matmul = match b_t.dtype() {
        DType::F32 => b_t.clone(),
        _ => b_t.to_dtype(DType::F32)?,
    };
    let b_contig = b_for_matmul.contiguous()?;

    // A @ B using candle-core's optimized GEMM (uses the `gemm` crate internally)
    let mut result = a_t.matmul(&b_contig)?;

    // Add bias if present: broadcast [n] to [m, n] and add
    if let Some(bias_data) = bias {
        let bias_t = Tensor::from_vec(bias_data.to_vec(), (1, bias_data.len()), &Device::Cpu)?;
        let bias_broadcast = bias_t.broadcast_as((m, bias_data.len()))?;
        result = (&result + &bias_broadcast)?;
    }

    // Return flattened row-major f32
    result
        .to_vec2::<f32>()
        .map(|mat| mat.into_iter().flatten().collect())
}

/// Create or retrieve a cached CPU weight tensor from an f32 slice.
///
/// The cache is keyed by (pointer, length) so the same weight buffer
/// reused across forward passes doesn't get re-created as a tensor each time.
pub fn get_or_cache_cpu_weight(
    data: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Tensor, candle_core::Error> {
    let key = CacheKey {
        ptr: data.as_ptr() as usize,
        len: data.len(),
        rows,
        cols,
    };

    let cache = weight_cache();
    let mut guard = cache.lock().unwrap();

    if let Some(tensor) = guard.tensors.get(&key).cloned() {
        return Ok(tensor);
    }

    // Create contiguous F32 tensor on CPU
    let tensor = Tensor::from_vec(data.to_vec(), (rows, cols), &Device::Cpu)?;
    guard.tensors.insert(key, tensor.clone());
    drop(guard);

    Ok(tensor)
}

/// GELU activation.
pub fn gelu(x: &Tensor) -> Result<Tensor, candle_core::Error> {
    x.gelu()
}

/// SwiGLU activation (Swish-Gated Linear Unit).
///
/// ```text
/// x → (x1, x2) split on last dim
/// output = x1 * sigmoid(x2)
/// ```
pub fn swiglu(x: &Tensor) -> Result<Tensor, candle_core::Error> {
    let chunks = x.chunk(2, candle_core::D::Minus1)?;
    let x1 = &chunks[0];
    let x2 = &chunks[1];
    x1 * sigmoid(x2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bridge_device() {
        let device = bridge_device();
        assert!(device.is_cpu() || device.is_cuda());
    }

    #[test]
    fn test_f16_roundtrip() {
        let data: Vec<f16> = vec![f16::from_f32(1.0), f16::from_f32(2.0), f16::from_f32(3.0)];
        let tensor = f16_to_tensor(&data, &[3], None).unwrap();
        let result = tensor_to_f16(&tensor).unwrap();
        for (a, b) in data.iter().zip(result.iter()) {
            assert!((a.to_f32() - b.to_f32()).abs() < 1e-5);
        }
    }

    #[test]
    fn test_rope_embeddings() {
        let (cos, sin) = rope_embeddings(10, 64, 10000.0, 2048).unwrap();
        let cos_shape = cos.dims();
        assert_eq!(cos_shape, &[10usize, 32]);
        let sin_shape = sin.dims();
        assert_eq!(sin_shape, &[10usize, 32]);
    }

    #[test]
    fn test_gemm_identity() {
        let a: Vec<f16> = vec![
            f16::from_f32(1.0),
            f16::from_f32(0.0),
            f16::from_f32(0.0),
            f16::from_f32(1.0),
        ];
        let b: Vec<f16> = vec![
            f16::from_f32(1.0),
            f16::from_f32(2.0),
            f16::from_f32(3.0),
            f16::from_f32(4.0),
        ];

        let result = gemm(&a, &b, None, 2, 2, 2, 1.0, 0.0).unwrap();
        // Identity @ b = b
        assert!((result[0] - 1.0).abs() < 1e-3);
        assert!((result[1] - 2.0).abs() < 1e-3);
        assert!((result[2] - 3.0).abs() < 1e-3);
        assert!((result[3] - 4.0).abs() < 1e-3);
    }
}
