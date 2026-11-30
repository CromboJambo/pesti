// Prefill Attention Kernel — Single Launch for All Positions
// Handles GQA, causal masking, and softmax in one kernel launch.
// Eliminates O(n²) host-side data preparation from forward_gpu_fused.

#include <cuda_fp16.h>
#include <math.h>
#include <float.h>

/**
 * Prefill Attention Kernel
 *
 * Computes attention for all query positions in a single launch:
 *   out[q_pos] = softmax(Q[q_pos] @ K^T / sqrt(d)) @ V
 *
 * Handles GQA by mapping query heads to KV heads internally.
 * Applies causal masking (k_pos <= global_q_pos).
 *
 * Grid:  (seq_len_q, num_heads)
 * Block: (head_dim) threads per block
 *
 * @param scale        1/sqrt(head_dim)
 * @param q_ptr        [seq_q, num_heads, head_dim] f16 query tensor
 * @param k_ptr        [cache_len, num_kv_heads, head_dim] f16 key cache
 * @param v_ptr        [cache_len, num_kv_heads, head_dim] f16 value cache
 * @param out_ptr      [seq_q, num_heads, head_dim] f16 output tensor
 * @param seq_q        Number of query positions
 * @param cache_len    Total KV cache length (start_pos + seq_q)
 * @param num_heads    Number of query heads
 * @param num_kv_heads Number of KV heads (GQA: num_heads % num_kv_heads == 0)
 * @param head_dim     Dimension per head
 * @param start_pos    Starting position in cache for first query
 */
__global__ void prefill_attention_kernel(
    float scale,
    const half* __restrict__ q_ptr,
    const half* __restrict__ k_ptr,
    const half* __restrict__ v_ptr,
    half* __restrict__ out_ptr,
    int seq_q,
    int cache_len,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int start_pos
) {
    int q_pos = blockIdx.x;       // Query position within chunk
    int head = blockIdx.y;        // Query head index
    int tid = threadIdx.x;        // Thread ID (0..head_dim-1)

    if (q_pos >= seq_q || head >= num_heads) return;

    int kv_head = head / (num_heads / num_kv_heads);  // GQA mapping
    int global_q_pos = start_pos + q_pos;             // Global position for causal mask

    // Shared memory for scores (one per KV position)
    extern __shared__ float shared[];
    float* scores = shared;  // [cache_len] floats

    // ========================================================================
    // PHASE 1: Compute attention scores Q @ K^T with causal masking
    // Each thread computes partial dot product for its dimension, then reduce.
    // For simplicity, use single-thread approach (head_dim is small: 64-128)
    // ========================================================================

    float max_score = -FLT_MAX;

    for (int k_pos = 0; k_pos < cache_len; k_pos++) {
        if (k_pos > global_q_pos) {
            scores[k_pos] = -1e9f;  // Causal mask: future positions
            continue;
        }

        // Compute dot product Q[q_pos, head] @ K[k_pos, kv_head]
        float score = 0.0f;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            int idx_q = q_pos * num_heads * head_dim + head * head_dim + d;
            int idx_k = k_pos * num_kv_heads * head_dim + kv_head * head_dim + d;
            float q_val = __half2float(q_ptr[idx_q]);
            float k_val = __half2float(k_ptr[idx_k]);
            score += q_val * k_val;
        }

        // Reduce across threads in block (parallel dot product)
        for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
            score += __shfl_down_sync(0xFFFFFFFF, score, offset);
        }

        if (tid == 0) {
            scores[k_pos] = score * scale;
            if (scores[k_pos] > max_score) {
                max_score = scores[k_pos];
            }
        }
    }

    __syncthreads();

    // Broadcast max_score to all threads
    max_score = scores[0];  // Thread 0 wrote it, but we need broadcast
    for (int k_pos = 1; k_pos < cache_len && tid == 0; k_pos++) {
        if (scores[k_pos] > max_score) {
            max_score = scores[k_pos];
        }
    }
    __syncthreads();

    // ========================================================================
    // PHASE 2: Softmax with max-subtraction trick
    // ========================================================================

    float exp_sum = 0.0f;
    for (int k_pos = tid; k_pos < cache_len; k_pos += blockDim.x) {
        if (scores[k_pos] > -1e8f) {  // Not masked
            float exp_val = expf(scores[k_pos] - max_score);
            scores[k_pos] = exp_val;  // Reuse scores buffer for probabilities
            exp_sum += exp_val;
        } else {
            scores[k_pos] = 0.0f;
        }
    }

    // Reduce exp_sum across threads
    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        exp_sum += __shfl_down_sync(0xFFFFFFFF, exp_sum, offset);
    }

    if (exp_sum > 0.0f && tid == 0) {
        // Normalize in-place
        for (int k_pos = 0; k_pos < cache_len; k_pos++) {
            scores[k_pos] /= exp_sum;
        }
    }

    __syncthreads();

    // ========================================================================
    // PHASE 3: Weighted sum of V values
    // output[d] = sum_k(softmax[q,k] * V[k, kv_head, d])
    // ========================================================================

    float out_val = 0.0f;
    for (int k_pos = 0; k_pos < cache_len; k_pos++) {
        float prob = scores[k_pos];  // Read from shared memory
        if (prob > 0.0f) {
            int idx_v = k_pos * num_kv_heads * head_dim + kv_head * head_dim + tid;
            float v_val = __half2float(v_ptr[idx_v]);
            out_val += prob * v_val;
        }
    }

    // ========================================================================
    // PHASE 4: Store output (FP32 → FP16)
    // ========================================================================

    int out_idx = q_pos * num_heads * head_dim + head * head_dim + tid;
    out_ptr[out_idx] = __float2half(out_val);
}
