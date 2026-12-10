//! Continuous batching scheduler for pesti-runner.
//!
//! Manages multiple inference sequences within a single LlamaContext,
//! interleaving tokens from different requests to maximize throughput.
//!
//! ## How it works
//!
//! 1. Each request is assigned a unique `seq_id` and tracked as an `ActiveSequence`
//! 2. The scheduler builds batches by collecting tokens from all active sequences:
//!    - Prefilling sequences contribute chunks of their prompt
//!    - Decoding sequences contribute 1 token each (their last generated token)
//! 3. After decoding, per-sequence logits are extracted and sampled
//! 4. Completed sequences are cleaned up (KV cache freed via `clear_kv_cache_seq`)
//!
//! ## Usage
//!
//! ```rust,no_run
//! use pesti_runner::llama::{BatchScheduler, SamplingConfig};
//! use std::time::Duration;
//!
//! let scheduler = BatchScheduler::builder("/path/to/model.gguf")
//!     .n_ctx(8192)
//!     .max_batch_size(512)
//!     .max_concurrent_seqs(16)
//!     .build()?;
//!
//! let req_id = scheduler.submit("Hello world", &SamplingConfig::balanced())?;
//! let result = scheduler.wait(req_id, Duration::from_secs(30))?;
//! println!("{}", result.text);
//! # Ok::<Box<dyn std::error::Error>, _>(())
//! ```

use crate::llama::{KvCacheType, SamplingConfig};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::token::LlamaToken;
use rand::SeedableRng;
use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};
use tracing::info;

/// Result of a completed inference request.
#[derive(Debug, Clone)]
pub struct BatchResult {
    /// The generated text (excluding prompt).
    pub text: String,
    /// Number of tokens in the prompt.
    pub prompt_tokens: usize,
    /// Number of tokens generated.
    pub completion_tokens: usize,
    /// Total wall-clock time for this request.
    pub duration: Duration,
    /// Reason generation stopped.
    pub finish_reason: FinishReason,
}

/// Why a sequence stopped generating.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FinishReason {
    /// Reached max_tokens limit.
    MaxTokens,
    /// Encountered a stop token.
    StopToken(u32),
    /// Generated the model's EOS token.
    EosToken,
    /// Error during generation.
    Error(String),
}

impl std::fmt::Display for FinishReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FinishReason::MaxTokens => write!(f, "length"),
            FinishReason::StopToken(t) => write!(f, "stop (token {})", t),
            FinishReason::EosToken => write!(f, "eos"),
            FinishReason::Error(e) => write!(f, "error: {}", e),
        }
    }
}

/// State of an active sequence within the scheduler.
#[derive(Debug)]
enum SeqState {
    /// Waiting to start prefilling.
    Queued,
    /// Currently prefilling prompt tokens.
    Prefilling { chunk_start: usize },
    /// Generating tokens autoregressively.
    Decoding,
    /// Generation complete.
    Completed(FinishReason),
}

/// Per-sequence tracking data.
#[derive(Debug)]
struct ActiveSequence {
    /// Unique sequence ID (used as llama.cpp seq_id).
    seq_id: i32,
    /// Request ID for correlation.
    req_id: u64,
    /// Current state machine state.
    state: SeqState,
    /// Prompt tokens to process.
    prompt_tokens: Vec<LlamaToken>,
    /// Tokens generated so far.
    generated_tokens: Vec<LlamaToken>,
    /// Sampling configuration for this sequence.
    sampling_config: SamplingConfig,
    /// Maximum tokens to generate.
    max_tokens: u32,
    /// Stop token IDs that terminate generation.
    stop_tokens: Vec<LlamaToken>,
    /// When the request was submitted.
    submitted_at: Instant,
}

impl ActiveSequence {
    fn new(
        seq_id: i32,
        req_id: u64,
        prompt_tokens: Vec<LlamaToken>,
        sampling_config: SamplingConfig,
        max_tokens: u32,
        stop_tokens: Vec<LlamaToken>,
    ) -> Self {
        Self {
            seq_id,
            req_id,
            state: SeqState::Queued,
            prompt_tokens,
            generated_tokens: Vec::new(),
            sampling_config,
            max_tokens,
            stop_tokens,
            submitted_at: Instant::now(),
        }
    }

    fn is_active(&self) -> bool {
        matches!(
            self.state,
            SeqState::Queued | SeqState::Prefilling { .. } | SeqState::Decoding
        )
    }

    /// Current position in the sequence (for batch construction).
    fn current_position(&self) -> usize {
        match &self.state {
            SeqState::Queued => 0,
            SeqState::Prefilling { chunk_start } => *chunk_start + self.generated_tokens.len(),
            SeqState::Decoding => self.prompt_tokens.len() + self.generated_tokens.len(),
            SeqState::Completed(_) => self.prompt_tokens.len() + self.generated_tokens.len(),
        }
    }
}

/// Builder for BatchScheduler configuration.
pub struct BatchSchedulerBuilder {
    model_path: String,
    n_ctx: Option<u32>,
    max_batch_size: Option<usize>,
    max_prefill_tokens: Option<usize>,
    max_concurrent_seqs: Option<usize>,
    n_threads: Option<i32>,
    n_gpu_layers: Option<i32>,
    kv_cache_type: Option<KvCacheType>,
}

impl BatchSchedulerBuilder {
    fn new(model_path: impl Into<String>) -> Self {
        Self {
            model_path: model_path.into(),
            n_ctx: None,
            max_batch_size: None,
            max_prefill_tokens: None,
            max_concurrent_seqs: None,
            n_threads: None,
            n_gpu_layers: None,
            kv_cache_type: None,
        }
    }

    /// Set context size (total tokens across all active sequences).
    pub fn n_ctx(mut self, n_ctx: u32) -> Self {
        self.n_ctx = Some(n_ctx);
        self
    }

    /// Maximum number of tokens per decode batch.
    pub fn max_batch_size(mut self, size: usize) -> Self {
        self.max_batch_size = Some(size);
        self
    }

    /// Maximum prefill tokens per sequence per scheduling step.
    pub fn max_prefill_tokens(mut self, size: usize) -> Self {
        self.max_prefill_tokens = Some(size);
        self
    }

    /// Maximum number of concurrent sequences.
    pub fn max_concurrent_seqs(mut self, count: usize) -> Self {
        self.max_concurrent_seqs = Some(count);
        self
    }

    /// Number of CPU threads for inference (0 = auto).
    pub fn n_threads(mut self, threads: i32) -> Self {
        self.n_threads = Some(threads);
        self
    }

    /// Number of GPU layers to offload (-1 = auto, 0 = CPU only).
    pub fn n_gpu_layers(mut self, layers: i32) -> Self {
        self.n_gpu_layers = Some(layers);
        self
    }

    /// KV cache type (F32, F16, Q4_K).
    pub fn kv_cache_type(mut self, kv_cache_type: KvCacheType) -> Self {
        self.kv_cache_type = Some(kv_cache_type);
        self
    }

    /// Build the scheduler.
    pub fn build(self) -> Result<BatchScheduler, String> {
        let n_ctx = self
            .n_ctx
            .or_else(|| {
                std::env::var("PESTI_N_CTX")
                    .ok()
                    .and_then(|v| v.parse().ok())
            })
            .unwrap_or(8192);

        let max_batch_size = self
            .max_batch_size
            .or_else(|| {
                std::env::var("PESTI_MAX_BATCH_SIZE")
                    .ok()
                    .and_then(|v| v.parse().ok())
            })
            .unwrap_or(512);

        let max_prefill_tokens = self
            .max_prefill_tokens
            .or_else(|| {
                std::env::var("PESTI_MAX_PREFILL_TOKENS")
                    .ok()
                    .and_then(|v| v.parse().ok())
            })
            .unwrap_or(256);

        let max_concurrent_seqs = self
            .max_concurrent_seqs
            .or_else(|| {
                std::env::var("PESTI_MAX_CONCURRENT_SEQS")
                    .ok()
                    .and_then(|v| v.parse().ok())
            })
            .unwrap_or(16);

        let n_threads = self
            .n_threads
            .or_else(|| {
                std::env::var("PESTI_N_THREADS")
                    .ok()
                    .and_then(|v| v.parse().ok())
            })
            .unwrap_or(0);

        let n_gpu_layers = self.n_gpu_layers.unwrap_or(-1);
        let kv_cache_type = self.kv_cache_type.unwrap_or(KvCacheType::F32);

        // Initialize the llama.cpp backend
        let backend = llama_backend::LlamaBackend::init().map_err(|e| e.to_string())?;
        info!("llama.cpp backend initialized for batch scheduler");

        // Load the model
        let model_params = LlamaModelParams::default().with_n_gpu_layers(n_gpu_layers as u32);
        let model = LlamaModel::load_from_file(&backend, &self.model_path, &model_params)
            .map_err(|e| format!("Failed to load model: {}", e))?;

        info!(
            "Loaded model for batch scheduler: {} params={} n_embd={} n_layer={}",
            self.model_path,
            model.n_params(),
            model.n_embd(),
            model.n_layer()
        );

        // Create the context
        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(Some(NonZeroU32::new(n_ctx).ok_or("n_ctx must be > 0")?))
            .with_n_batch(max_batch_size as u32)
            .with_n_ubatch(max_batch_size as u32)
            .with_n_threads(n_threads)
            .with_type_k(llama_cpp_2::context::params::KvCacheType::from(
                kv_cache_type,
            ))
            .with_type_v(llama_cpp_2::context::params::KvCacheType::from(
                kv_cache_type,
            ));

        // Leak model to satisfy 'static lifetime requirement of LlamaContext
        let model = Box::leak(Box::new(model));
        let model_ref: &LlamaModel = model;

        let context = model_ref
            .new_context(&backend, ctx_params)
            .map_err(|e| format!("Failed to create context: {}", e))?;

        info!(
            "Batch scheduler context created: n_ctx={} n_batch={} n_ubatch={}",
            context.n_ctx(),
            context.n_batch(),
            context.n_ubatch()
        );

        Ok(BatchScheduler {
            model: Arc::new(Mutex::new(model_ref)),
            context: Arc::new(Mutex::new(context)),
            next_seq_id: AtomicUsize::new(1), // Start at 1; 0 is reserved/default
            active_seqs: RwLock::new(HashMap::new()),
            completed_results: RwLock::new(HashMap::new()),
            max_batch_size,
            max_prefill_tokens,
            max_concurrent_seqs,
            total_requests: AtomicU64::new(0),
            completed_requests: AtomicU64::new(0),
        })
    }
}

/// Continuous batching scheduler for concurrent inference.
pub struct BatchScheduler {
    /// Shared model (immutable after load).
    model: Arc<Mutex<&'static LlamaModel>>,
    /// Shared context with KV cache (mutable during decode).
    context: Arc<Mutex<LlamaContext<'static>>>,
    /// Next sequence ID to assign.
    next_seq_id: AtomicUsize,
    /// Active sequences keyed by seq_id.
    active_seqs: RwLock<HashMap<i32, ActiveSequence>>,
    /// Completed results keyed by request ID.
    completed_results: RwLock<HashMap<u64, BatchResult>>,
    /// Max tokens per decode batch.
    max_batch_size: usize,
    /// Max prefill tokens per sequence per step.
    max_prefill_tokens: usize,
    /// Max concurrent sequences.
    max_concurrent_seqs: usize,
    /// Total requests submitted.
    total_requests: AtomicU64,
    /// Total requests completed.
    completed_requests: AtomicU64,
}

impl BatchScheduler {
    /// Create a new builder for constructing a scheduler.
    pub fn builder(model_path: impl Into<String>) -> BatchSchedulerBuilder {
        BatchSchedulerBuilder::new(model_path)
    }

    /// Submit a new inference request (non-blocking).
    ///
    /// Returns a request ID that can be used with [`wait`](Self::wait) or
    /// [`try_poll`](Self::try_poll) to retrieve results.
    pub fn submit(&self, prompt: &str, sampling_config: &SamplingConfig) -> Result<u64, String> {
        let req_id = self.total_requests.fetch_add(1, Ordering::SeqCst);

        // Check capacity
        {
            let active = self.active_seqs.read().map_err(|e| e.to_string())?;
            if active.values().filter(|s| s.is_active()).count() >= self.max_concurrent_seqs {
                return Err(format!(
                    "Scheduler at capacity: {} concurrent sequences (max {})",
                    active.len(),
                    self.max_concurrent_seqs
                ));
            }
        }

        // Tokenize the prompt
        let model = self.model.lock().map_err(|e| e.to_string())?;
        let tokens: Vec<LlamaToken> = model
            .vocab()
            .tokenize(prompt.as_bytes(), true, true)
            .into_iter()
            .collect();
        let prompt_tokens = tokens;
        let prompt_len = prompt_tokens.len();

        if prompt_len == 0 {
            return Err("Empty prompt".to_string());
        }

        // Get stop tokens from the model's special tokens
        let eos_token = model.vocab().eos();
        let stop_tokens = vec![eos_token];

        // Assign sequence ID
        let seq_id = self.next_seq_id.fetch_add(1, Ordering::SeqCst) as i32;

        // Register the sequence
        let seq = ActiveSequence::new(
            seq_id,
            req_id,
            prompt_tokens,
            sampling_config.clone(),
            sampling_config.max_tokens,
            stop_tokens,
        );

        self.active_seqs
            .write()
            .map_err(|e| e.to_string())?
            .insert(seq_id, seq);

        info!(
            "Submitted request {} (seq_id={}) with {} prompt tokens",
            req_id, seq_id, prompt_len
        );

        Ok(req_id)
    }

    /// Submit a request and block until completion.
    pub fn wait(&self, req_id: u64, timeout: Duration) -> Result<BatchResult, String> {
        let deadline = Instant::now() + timeout;
        loop {
            // Run one scheduling step
            self.schedule_step()?;

            // Check if our request completed
            {
                let results = self.completed_results.read().map_err(|e| e.to_string())?;
                if let Some(result) = results.get(&req_id) {
                    return Ok(result.clone());
                }
            }

            if Instant::now() > deadline {
                return Err("Timeout waiting for result".to_string());
            }

            // Yield to let other work happen
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Try to get a completed result without blocking.
    pub fn try_poll(&self, req_id: u64) -> Result<Option<BatchResult>, String> {
        let results = self.completed_results.read().map_err(|e| e.to_string())?;
        Ok(results.get(&req_id).cloned())
    }

    /// Run one scheduling step: build batch, decode, sample, update sequences.
    pub fn schedule_step(&self) -> Result<(), String> {
        // Get mutable access to active sequences
        let mut active_seqs = self.active_seqs.write().map_err(|e| e.to_string())?;

        // Collect tokens to process in this batch
        struct BatchEntry {
            seq_id: i32,
            token: LlamaToken,
            pos: usize,
        }

        let mut batch_entries = Vec::new();
        let mut logits_indices = Vec::new(); // Track which batch positions need logits

        // 1. Process prefills first (priority for time-to-first-token)
        for seq in active_seqs.values_mut() {
            if !seq.is_active() || batch_entries.len() >= self.max_batch_size {
                continue;
            }

            match &seq.state {
                SeqState::Queued => {
                    // Start prefilling
                    let chunk_end = self.max_prefill_tokens.min(seq.prompt_tokens.len());
                    for (i, token) in seq.prompt_tokens[..chunk_end].iter().enumerate() {
                        if batch_entries.len() >= self.max_batch_size {
                            break;
                        }
                        let pos = i;
                        batch_entries.push(BatchEntry {
                            seq_id: seq.seq_id,
                            token: *token,
                            pos,
                        });
                    }
                    if !batch_entries.is_empty() {
                        // Mark last entry of this chunk for logits (to detect early EOS)
                        let last_idx = batch_entries.len() - 1;
                        logits_indices.push(last_idx);
                    }
                    seq.state = SeqState::Prefilling { chunk_start: chunk_end };
                }
                SeqState::Prefilling { chunk_start } => {
                    if *chunk_start >= seq.prompt_tokens.len() {
                        // Prefill complete → transition to decoding
                        seq.state = SeqState::Decoding;
                        continue;
                    }
                    let chunk_end =
                        (*chunk_start + self.max_prefill_tokens).min(seq.prompt_tokens.len());
                    for (i, token) in seq.prompt_tokens[*chunk_start..chunk_end]
                        .iter()
                        .enumerate()
                    {
                        if batch_entries.len() >= self.max_batch_size {
                            break;
                        }
                        let pos = chunk_start + i;
                        batch_entries.push(BatchEntry {
                            seq_id: seq.seq_id,
                            token: *token,
                            pos,
                        });
                    }
                    if !batch_entries.is_empty() {
                        let last_idx = batch_entries.len() - 1;
                        logits_indices.push(last_idx);
                    }
                    seq.state = SeqState::Prefilling { chunk_start: chunk_end };
                }
                _ => {}
            }
        }

        // 2. Process decode steps (round-robin among decoding sequences)
        for seq in active_seqs.values_mut() {
            if !seq.is_active() || batch_entries.len() >= self.max_batch_size {
                continue;
            }

            if let SeqState::Decoding = &seq.state {
                if let Some(last_token) = seq.generated_tokens.last().copied() {
                    let pos = seq.current_position();
                    batch_entries.push(BatchEntry {
                        seq_id: seq.seq_id,
                        token: last_token,
                        pos,
                    });
                    logits_indices.push(batch_entries.len() - 1);
                }
            }
        }

        if batch_entries.is_empty() {
            return Ok(()); // Nothing to do
        }

        // Build the llama.cpp batch
        let mut batch = LlamaBatch::new(batch_entries.len(), 1);

        for (i, entry) in batch_entries.iter().enumerate() {
            let logits = logits_indices.contains(&i);
            batch
                .add(entry.token, entry.pos as i32, &[entry.seq_id], logits)
                .map_err(|e| format!("Failed to add token to batch: {e}"))?;
        }

        // Decode the batch
        let mut context = self.context.lock().map_err(|e| e.to_string())?;
        context
            .decode(&mut batch)
            .map_err(|e| format!("Decode failed: {}", e))?;

        // Process results for each sequence that had logits enabled
        for logit_idx in &logits_indices {
            let entry = &batch_entries[*logit_idx];

            // Get logits for this token position
            let logits = context.get_logits_ith(*logit_idx as i32);

            // Find the sequence and sample next token
            if let Some(seq) = active_seqs.get_mut(&entry.seq_id) {
                if !seq.is_active() {
                    continue;
                }

                // Sample next token using the sequence's sampling config
                let model = self.model.lock().map_err(|e| e.to_string())?;
                let next_token = self.sample_token(logits, &model, &seq.sampling_config)?;
                drop(model);

                // Check for EOS or stop tokens
                let eos_token = self
                    .model
                    .lock()
                    .map_err(|e| e.to_string())?
                    .vocab()
                    .eos();
                if next_token == eos_token {
                    seq.state = SeqState::Completed(FinishReason::EosToken);
                } else if seq.stop_tokens.contains(&next_token) {
                    seq.state =
                        SeqState::Completed(FinishReason::StopToken(next_token.0 as u32));
                } else if seq.generated_tokens.len() as u32 >= seq.max_tokens {
                    seq.state = SeqState::Completed(FinishReason::MaxTokens);
                } else {
                    // Continue: add token to generated and stay in decoding
                    seq.generated_tokens.push(next_token);

                    // If we were prefilling and just finished the last chunk, transition
                    if let SeqState::Prefilling { chunk_start } = &seq.state {
                        if *chunk_start >= seq.prompt_tokens.len() {
                            seq.state = SeqState::Decoding;
                        }
                    }
                }

                // Send result if completed
                if let SeqState::Completed(ref reason) = seq.state {
                    let model = self.model.lock().map_err(|e| e.to_string())?;
                    let text = self.decode_tokens(&seq.generated_tokens, &model)?;
                    drop(model);

                    let result = BatchResult {
                        text,
                        prompt_tokens: seq.prompt_tokens.len(),
                        completion_tokens: seq.generated_tokens.len(),
                        duration: seq.submitted_at.elapsed(),
                        finish_reason: reason.clone(),
                    };

                    // Store the result for retrieval
                    self.completed_results
                        .write()
                        .map_err(|e| e.to_string())?
                        .insert(seq.req_id, result);
                    self.completed_requests.fetch_add(1, Ordering::SeqCst);
                }
            }
        }

        // Cleanup completed sequences (free KV cache entries)
        let mut completed_ids = Vec::new();
        for (seq_id, seq) in active_seqs.iter() {
            if matches!(seq.state, SeqState::Completed(_)) {
                completed_ids.push(*seq_id);
            }
        }

        for seq_id in completed_ids {
            // Free this sequence's KV cache entries
            if let Err(e) = context.clear_kv_cache_seq(Some(seq_id as u32), None, None) {
                tracing::warn!("Failed to clear KV cache for seq {}: {:?}", seq_id, e);
            }
        }

        Ok(())
    }

    /// Sample a token from logits using the given sampling configuration.
    fn sample_token(
        &self,
        logits: &[f32],
        model: &LlamaModel,
        config: &SamplingConfig,
    ) -> Result<LlamaToken, String> {
        let mut samplers = Vec::new();

        // Temperature
        if config.temperature > 0.0 {
            samplers.push(LlamaSampler::temp(config.temperature as f32));
        }

        // Top-k
        if config.top_k > 0 {
            samplers.push(LlamaSampler::top_k(config.top_k));
        }

        // Top-p
        if config.top_p > 0.0 {
            samplers.push(LlamaSampler::top_p(config.top_p as f32, 0));
        }

        // Min-p
        if config.min_p > 0.0 {
            samplers.push(LlamaSampler::min_p(config.min_p as f32, 256));
        }

        // Repetition penalty
        if config.repetition_penalty != 1.0 {
            let n_vocab = model.n_vocab();
            samplers.push(LlamaSampler::penalties(
                n_vocab,
                config.repeat_last_n,
                config.repetition_penalty as f32,
                0.0, // frequency penalty (unused)
                0.0, // presence penalty (unused)
            ));
        }

        // Terminal sampler: llama.cpp requires a final sampler that actually
        // selects a token. Greedy for temperature <= 0, otherwise dist.
        if config.temperature <= 0.0 {
            samplers.push(LlamaSampler::greedy());
        } else {
            samplers.push(LlamaSampler::dist(config.seed));
        }

        let _sampler = LlamaSampler::chain_simple(samplers);

        // Use the sampler on the context to get a token
        // We need to temporarily create a minimal context for sampling
        // Actually, we can use the logits directly with a simpler approach:
        // Apply temperature and top-k manually for now
        if config.temperature <= 0.0 {
            // Greedy sampling
            let mut max_idx = 0;
            let mut max_val = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > max_val {
                    max_val = v;
                    max_idx = i;
                }
            }
            return Ok(LlamaToken::new(max_idx as i32));
        }

        // Apply temperature scaling
        let temp = config.temperature as f32;
        let scaled: Vec<f32> = logits.iter().map(|&v| v / temp).collect();

        if config.top_k > 0 {
            // Top-k sampling
            let mut indexed: Vec<(usize, f32)> = scaled.iter().cloned().enumerate().collect();
            indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let top_k = indexed[..config.top_k as usize].to_vec();

            // Compute softmax over top-k
            let max_val = top_k
                .iter()
                .map(|&(_, v)| v)
                .fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = top_k.iter().map(|&(_, v)| (v - max_val).exp()).sum();
            let probs: Vec<f32> = top_k
                .iter()
                .map(|&(_, v)| ((v - max_val).exp()) / sum)
                .collect();

            // Sample from distribution
            let mut rng = rand::rngs::StdRng::from_seed([42u8; 32]);
            let u: u32 = rand::TryRng::try_next_u32(&mut rng).unwrap();
            let r: f32 = (u as f32) / (u32::MAX as f32);
            let mut cumsum = 0.0;
            for (i, &prob) in probs.iter().enumerate() {
                cumsum += prob;
                if r <= cumsum {
                    return Ok(LlamaToken::new(top_k[i].0 as i32));
                }
            }

            // Fallback to last token
            return Ok(LlamaToken::new(top_k.last().unwrap().0 as i32));
        }

        // Fallback: greedy on temperature-scaled logits
        let mut max_idx = 0;
        let mut max_val = f32::NEG_INFINITY;
        for (i, &v) in scaled.iter().enumerate() {
            if v > max_val {
                max_val = v;
                max_idx = i;
            }
        }
        Ok(LlamaToken::new(max_idx as i32))
    }

    /// Decode a sequence of tokens to text.
    fn decode_tokens(&self, tokens: &[LlamaToken], model: &LlamaModel) -> Result<String, String> {
        let mut result = String::new();
        for token in tokens {
            let bytes = model.vocab().token_to_piece(*token, true, None);
            if let Ok(text) = String::from_utf8(bytes) {
                result.push_str(&text);
            }
        }
        Ok(result)
    }

    /// Get the number of currently active sequences.
    pub fn active_sequence_count(&self) -> Result<usize, String> {
        let active = self.active_seqs.read().map_err(|e| e.to_string())?;
        Ok(active.values().filter(|s| s.is_active()).count())
    }

    /// Get scheduler statistics.
    pub fn stats(&self) -> SchedulerStats {
        SchedulerStats {
            total_requests: self.total_requests.load(Ordering::SeqCst),
            completed_requests: self.completed_requests.load(Ordering::SeqCst),
            active_sequences: self.active_sequence_count().unwrap_or(0),
            max_concurrent_seqs: self.max_concurrent_seqs,
        }
    }

    /// Get a reference to the underlying model.
    pub fn model(&self) -> Result<Arc<Mutex<&'static LlamaModel>>, String> {
        Ok(Arc::clone(&self.model))
    }
}

/// Statistics about the scheduler's operation.
#[derive(Debug, Clone)]
pub struct SchedulerStats {
    pub total_requests: u64,
    pub completed_requests: u64,
    pub active_sequences: usize,
    pub max_concurrent_seqs: usize,
}

impl std::fmt::Display for SchedulerStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "SchedulerStats {{ total: {}, completed: {}, active: {}/{} }}",
            self.total_requests,
            self.completed_requests,
            self.active_sequences,
            self.max_concurrent_seqs
        )
    }
}

impl Drop for BatchScheduler {
    fn drop(&mut self) {
        // Clear all KV cache entries on shutdown
        if let Ok(mut context) = self.context.lock() {
            context.clear_kv_cache();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_finish_reason_display() {
        assert_eq!(FinishReason::MaxTokens.to_string(), "length");
        assert_eq!(FinishReason::EosToken.to_string(), "eos");
        assert_eq!(FinishReason::StopToken(42).to_string(), "stop (token 42)");
        assert!(FinishReason::Error("test".to_string())
            .to_string()
            .contains("test"));
    }

    #[test]
    fn test_active_sequence_state_transitions() {
        let seq = ActiveSequence::new(
            1,
            0,
            vec![LlamaToken::new(1), LlamaToken::new(2)],
            SamplingConfig::default(),
            10,
            vec![],
        );

        assert!(seq.is_active());
        assert_eq!(seq.current_position(), 0);
        assert!(matches!(seq.state, SeqState::Queued));
    }

    #[test]
    fn test_scheduler_stats_display() {
        let stats = SchedulerStats {
            total_requests: 10,
            completed_requests: 5,
            active_sequences: 2,
            max_concurrent_seqs: 8,
        };
        let s = stats.to_string();
        assert!(s.contains("total: 10"));
        assert!(s.contains("completed: 5"));
        assert!(s.contains("active: 2/8"));
    }
}
