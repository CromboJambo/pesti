# Continuous Batching Spec — pesti-runner v0.4.0

**Status:** On-Hold — stalled (zero batch commits in last 30 days as of 2026-12-30, repo-consolidation digest t_6c824a5e); kept open per human decision, not closed  
**Created:** 2026-12-09 (Week 49)  
**Target:** Production-grade serving with concurrent request handling

## Problem Statement

pesti currently handles one inference request at a time per model slot. Each request:
1. Locks the entire model context
2. Clears the KV cache
3. Runs prefill + decode to completion
4. Releases the lock

This means 4 concurrent requests = 4x latency with zero throughput gain. mistral.rs and llama.cpp server both use continuous batching to interleave tokens from multiple sequences, achieving 5-10x higher throughput under load.

## Solution: Sequence-Based Continuous Batching

Leverage llama.cpp's built-in multi-sequence support (`seq_id`) to run multiple inference sequences within a single `LlamaContext`. No architectural rewrite needed — just smarter batch scheduling.

### Key Insight

llama.cpp already supports:
- Multiple sequences per context via `seq_id`
- Independent position tracking per sequence
- KV cache entries tagged by sequence
- Sequence state save/load/copy

We need to build a **scheduler** on top that:
1. Assigns unique `seq_id` to each incoming request
2. Interleaves tokens from multiple sequences in each decode batch
3. Handles variable-length prefills (chunked)
4. Manages sequence lifecycle (start → prefill → decode → complete → cleanup)

## Architecture

```
HTTP Request → RequestQueue → BatchScheduler → LlamaContext (shared)
                              ↓
                    [Seq 0: decode token]
                    [Seq 1: prefill chunk]
                    [Seq 2: decode token]
                    [Seq 3: prefill chunk]
                              ↓
                         One batch decode
                              ↓
                    Per-seq logits → Sample → Next tokens
```

### Components

#### 1. `BatchScheduler` (new module: `llama/batch_scheduler.rs`)

Manages the lifecycle of sequences and builds batches for decoding.

```rust
pub struct BatchScheduler {
    context: Arc<Mutex<LlamaContext<'static>>>,
    model: &'static LlamaModel,
    
    // Sequence management
    next_seq_id: AtomicU32,
    active_seqs: RwLock<HashMap<u32, ActiveSequence>>,
    
    // Configuration
    max_batch_size: usize,      // Max tokens per batch (n_batch)
    max_prefill_tokens: usize,  // Max prefill tokens per sequence per step
    max_concurrent_seqs: usize, // Max simultaneous sequences
    
    // Metrics
    total_requests: AtomicU64,
    completed_requests: AtomicU64,
}

pub struct ActiveSequence {
    seq_id: u32,
    state: SeqState,           // Prefilling | Decoding | Completed
    position: usize,           // Current token position
    prompt_tokens: Vec<LlamaToken>,
    generated_tokens: Vec<LlamaToken>,
    sampling_config: SamplingConfig,
    max_tokens: u32,
    stop_tokens: Vec<LlamaToken>,
    callback: Option<SeqCallback>,  // For streaming responses
}

pub enum SeqState {
    Queued,
    Prefilling { chunk_start: usize },
    Decoding,
    Completed { reason: FinishReason },
    Error(String),
}
```

#### 2. Scheduling Algorithm

Each scheduling tick (every time the scheduler is invoked):

1. **Build batch** — collect tokens from all active sequences:
   - Sequences in `Prefilling` state: next chunk of prompt tokens
   - Sequences in `Decoding` state: 1 token each
   - Respect `max_batch_size` limit (fill with highest-priority sequences first)

2. **Decode batch** — send to LlamaContext in one call

3. **Process results** — for each sequence in the batch:
   - Get logits at that sequence's position
   - Sample next token
   - Update sequence state (advance position, check stop conditions)
   - Invoke callback for streaming tokens

4. **Cleanup** — remove completed sequences, free their KV cache entries

#### 3. Priority & Fairness

- New requests (prefill) get priority over decode steps to reduce time-to-first-token
- Round-robin among decoding sequences to ensure fair throughput
- Configurable: `PESTI_BATCH_POLICY=prefill_first|round_robin`

#### 4. Memory Management

- KV cache is shared across sequences (that's the whole point)
- Each sequence's entries are tagged with its `seq_id`
- On completion, call `llama_kv_cache_seq_rm()` to free that sequence's entries
- Context size (`n_ctx`) must be large enough for all active sequences combined

## API Design

### Public API (pesti-runner crate)

```rust
use pesti_runner::llama::{BatchScheduler, SamplingConfig};

let scheduler = BatchScheduler::builder("/path/to/model.gguf")
    .n_ctx(8192)
    .max_batch_size(512)
    .max_concurrent_seqs(16)
    .build()?;

// Submit a request (non-blocking)
let req_id = scheduler.submit(
    "Explain quantum computing",
    &SamplingConfig::balanced(),
)?;

// Poll for completion or use streaming callback
let result = scheduler.wait(req_id, Duration::from_secs(30))?;

// Or with streaming:
scheduler.submit_streaming(prompt, config, |token_info| {
    println!("{}", token_info.text);
})?;
```

### Server Integration (pesti-server)

Replace the current model-slot locking with scheduler-based handling:

```rust
// Current: lock entire slot per request
let s = slot.lock().await;
runner.generate(&prompt, &sampling);

// New: submit to shared scheduler
let req_id = state.scheduler.submit(prompt, sampling).await?;
let result = state.scheduler.wait(req_id).await?;
```

For streaming responses, the scheduler's callback pushes tokens to a channel that the SSE handler reads from.

## Configuration

| Env Var | Default | Description |
|---------|---------|-------------|
| `PESTI_MAX_BATCH_SIZE` | 512 | Max tokens per decode batch |
| `PESTI_MAX_PREFILL_TOKENS` | 256 | Max prefill tokens per sequence per step |
| `PESTI_MAX_CONCURRENT_SEQS` | 16 | Max simultaneous sequences |
| `PESTI_BATCH_POLICY` | `prefill_first` | Scheduling policy |
| `PESTI_N_CTX` | 8192 | Context size (must fit all active seqs) |

## Testing Strategy

### Unit Tests
- Sequence ID allocation and cleanup
- Batch building with mixed prefill/decode sequences
- Stop condition detection per sequence
- Memory management (KV cache entries freed on completion)

### Integration Tests
- 4 concurrent requests complete with correct outputs
- Throughput improvement: 4 sequential vs 4 concurrent (expect 3-5x speedup)
- Long-context stability: 16 sequences × 2048 tokens
- Mixed workloads: some short prompts, some long

### Benchmark Targets
| Scenario | Current (sequential) | Target (batched) |
|----------|---------------------|------------------|
| 4× 100-token generation | ~4s total | <2s total |
| 8× 50-token generation | ~4s total | <1.5s total |
| Time-to-first-token (concurrent) | ~1s each | <500ms each |

## Implementation Phases

### Phase 1: Core Scheduler (Week 49-50)
- [ ] `BatchScheduler` struct with sequence management
- [ ] Basic scheduling loop (prefill + decode interleaving)
- [ ] Per-sequence sampling and stop detection
- [ ] KV cache cleanup on completion
- [ ] Unit tests for scheduler logic

### Phase 2: Server Integration (Week 50)
- [ ] Update pesti-server to use BatchScheduler
- [ ] Streaming support via callbacks/channels
- [ ] Request queue with backpressure
- [ ] Health metrics endpoint (`/metrics`)

### Phase 3: Optimization (Week 51)
- [ ] PagedAttention integration (if not exposed by llama.cpp)
- [ ] Prefix caching for repeated system prompts
- [ ] Adaptive batch sizing based on GPU utilization
- [ ] Load testing and tuning

## Dependencies

- `llama-cpp-2 >= 0.1.146` (current version, supports sequences)
- No new external dependencies needed

## Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| KV cache exhaustion with many sequences | OOM, context crash | Enforce `max_concurrent_seqs`, monitor usage |
| Prefill starvation of decode steps | High latency for active gens | Configurable policy, prefill chunk limits |
| Sequence ID overflow after long uptime | Crash | Use `AtomicU64`, wrap around with gap check |
| Callback deadlocks in streaming | Hung requests | Timeout on callback invocation |

## Success Criteria

1. 4 concurrent requests complete 3x faster than sequential
2. No correctness regression (same outputs as single-sequence mode)
3. All 177 existing tests still pass
4. 20+ new unit/integration tests for scheduler
5. Server handles 16 concurrent streaming connections without degradation
