//! Embedding model runner using PESTI's transformer primitives.

use anyhow::{Result, anyhow};
use pesti_runner::load_gguf_weights;
use pesti_runner::transformer::model::LlamaModel;
use pesti_runner::transformer::tokenizer::{
    PestiTokenizer, TokenizerBackend, load_tokenizer_from_gguf,
};
use std::path::Path;

use crate::pooling::{PoolingStrategy, pool};
use crate::similarity::l2_normalize_owned;

/// Configuration for an embedding model.
#[derive(Debug, Clone)]
pub struct EmbeddingConfig {
    /// Path to GGUF or tokenizer files
    pub model_path: String,
    /// Optional path to tokenizer.json (for models without BPE merges in GGUF)
    pub tokenizer_path: Option<String>,
    /// Pooling strategy (default: Mean)
    pub pooling: PoolingStrategy,
    /// Whether to L2-normalize output embeddings
    pub normalize: bool,
    /// Maximum sequence length
    pub max_seq_len: usize,
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            tokenizer_path: None,
            pooling: PoolingStrategy::Mean,
            normalize: true,
            max_seq_len: 512,
        }
    }
}

/// Embedding model runner.
///
/// Loads a transformer model and produces dense vector embeddings from text.
pub struct Embedder {
    config: EmbeddingConfig,
    tokenizer: PestiTokenizer,
    model: LlamaModel,
    embed_dim: usize,
}

impl Embedder {
    /// Load an embedding model from GGUF files.
    pub fn load(path: &str) -> Result<Self> {
        let config = EmbeddingConfig {
            model_path: path.to_string(),
            ..Default::default()
        };
        Self::load_with_config(&config)
    }

    /// Load an embedding model with custom configuration.
    pub fn load_with_config(config: &EmbeddingConfig) -> Result<Self> {
        // Load GGUF weights
        let weights = load_gguf_weights(Path::new(&config.model_path)).map_err(|e| {
            anyhow!(
                "Failed to load GGUF weights from '{}': {}",
                config.model_path,
                e
            )
        })?;

        // Load tokenizer — try GGUF-embedded first, fall back to tokenizer.json
        let tokenizer = if let Some(ref tok_path) = config.tokenizer_path {
            // Use explicit tokenizer path
            let (_, tok) = pesti_runner::safetensors_tokenizer::load_tokenizer_from_safetensors(
                Path::new(tok_path),
            )
            .map_err(|e| anyhow!("Failed to load tokenizer from '{}': {}", tok_path, e))?;
            PestiTokenizer::MistralRs(tok)
        } else {
            // Try GGUF-embedded tokenizer (requires BPE merges)
            match load_tokenizer_from_gguf(
                Path::new(&config.model_path),
                TokenizerBackend::MistralRs,
            ) {
                Ok((_, tok)) => tok,
                Err(e) => {
                    // Fall back to looking for tokenizer.json in model directory
                    let model_dir = Path::new(&config.model_path)
                        .parent()
                        .ok_or_else(|| anyhow!("Model path has no parent directory"))?;
                    let tok_json = model_dir.join("tokenizer.json");
                    if tok_json.exists() {
                        eprintln!(
                            "GGUF tokenizer failed ({}) — loading from {}",
                            e,
                            tok_json.display()
                        );
                        let (_, tok) =
                            pesti_runner::safetensors_tokenizer::load_tokenizer_from_safetensors(
                                &tok_json,
                            )
                            .map_err(|e| {
                                anyhow!(
                                    "Failed to load tokenizer from '{}': {}",
                                    tok_json.display(),
                                    e
                                )
                            })?;
                        PestiTokenizer::MistralRs(tok)
                    } else {
                        return Err(anyhow!(
                            "Failed to load tokenizer: {} (no tokenizer.json found in model directory)",
                            e
                        ));
                    }
                }
            }
        };

        // Build model from weights
        let model = LlamaModel::from_gguf_weights(weights)
            .map_err(|e| anyhow!("Failed to build model from GGUF weights: {}", e))?;

        let embed_dim = model.config.embed_dim;

        Ok(Self {
            config: config.clone(),
            tokenizer,
            model,
            embed_dim,
        })
    }

    /// Embed a single text string.
    pub fn embed(&mut self, text: &str) -> Result<Vec<f32>> {
        let token_ids = self
            .tokenizer
            .encode(text)
            .map_err(|e| anyhow!("Tokenization failed: {}", e))?;

        // Truncate to max sequence length
        let truncated: Vec<u32> = token_ids
            .into_iter()
            .take(self.config.max_seq_len)
            .collect();

        if truncated.is_empty() {
            return Err(anyhow!("Empty token sequence"));
        }

        // Embed each token using the model's learned token embeddings
        let seq_len = truncated.len();
        let mut token_states: Vec<Vec<f32>> = Vec::with_capacity(seq_len);
        for (pos, &token_id) in truncated.iter().enumerate() {
            let embedding = self
                .model
                .embed(token_id, pos)
                .map_err(|e| anyhow!("Failed to embed token {}: {}", token_id, e))?;
            token_states.push(embedding);
        }

        // Pass through all transformer layers using forward_batch().
        // pesti-runner's attention is already full (non-causal) attention,
        // which is correct for embedding models that need bidirectional context.
        let mut current = token_states;
        for layer in self.model.layers.iter_mut() {
            current = layer.forward_batch(&current);
        }

        // Apply pooling strategy directly on per-token embeddings
        let pooled = pool(&current, self.config.pooling);

        // Optionally normalize
        if self.config.normalize {
            Ok(l2_normalize_owned(&pooled))
        } else {
            Ok(pooled)
        }
    }

    /// Embed multiple texts in a batch.
    pub fn embed_batch(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let mut embeddings = Vec::with_capacity(texts.len());
        for text in texts {
            embeddings.push(self.embed(text)?);
        }
        Ok(embeddings)
    }

    /// Get embedding dimension.
    pub fn embed_dim(&self) -> usize {
        self.embed_dim
    }

    /// Get model configuration.
    pub fn config(&self) -> &EmbeddingConfig {
        &self.config
    }
}
