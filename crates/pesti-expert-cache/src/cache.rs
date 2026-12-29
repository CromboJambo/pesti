//! Main expert cache coordinator for three-tier MoE memory management.
//!
//! The [`ExpertCache`] is the central component that orchestrates:
//! 1. VRAM residency decisions (via [`RoutingHeatMap`])
//! 2. Expert computation from any tier (via [`ExpertSource`])
//! 3. CPU/GPU overlap coordination (via [`DoorbellProtocol`])
//! 4. Pinned buffer management (via [`PinnedArena`])

use std::collections::HashMap;
use std::sync::Arc;

use thiserror::Error;
use tracing::info;

use crate::doorbell::{DoorbellConfig, DoorbellProtocol};
use crate::heat_map::RoutingHeatMap;
use crate::pinned::{PinnedArena, PinnedBuffer, PinnedError};
use crate::source::{ExpertError, ExpertResult, ExpertSource, PrefetchHandle};

/// Error type for the expert cache coordinator.
#[derive(Debug, Error)]
pub enum ExpertCacheError {
    /// Underlying expert source error.
    #[error("expert source error: {0}")]
    Source(#[from] ExpertError),

    /// Pinned memory allocation failed.
    #[error("pinned memory error: {0}")]
    Pinned(#[from] PinnedError),

    /// Doorbell protocol error.
    #[error("doorbell error: {0}")]
    Doorbell(#[from] crate::doorbell::DoorbellError),

    /// Layer index out of range.
    #[error("layer {layer} out of range (0..{max})")]
    LayerOutOfRange { layer: usize, max: usize },

    /// No expert source configured for a tier.
    #[error("no expert source configured for tier '{tier}'")]
    NoSourceForTier { tier: String },
}

/// Configuration for the expert cache.
#[derive(Debug, Clone)]
pub struct ExpertCacheConfig {
    /// Number of transformer layers.
    pub num_layers: usize,
    /// Number of experts per layer.
    pub experts_per_layer: usize,
    /// Hidden dimension of the model.
    pub hidden_dim: usize,
    /// Total VRAM slots for expert caching.
    pub total_vram_slots: usize,
    /// Maximum bytes for pinned RAM arena.
    pub max_pinned_ram_bytes: usize,
    /// Interval between cache updates (in tokens).
    pub swap_interval: usize,
    /// Enable doorbell protocol for CPU/GPU overlap.
    pub enable_doorbell: bool,
    /// Doorbell configuration (used when `enable_doorbell` is true).
    pub doorbell_config: DoorbellConfig,
}

impl Default for ExpertCacheConfig {
    fn default() -> Self {
        Self {
            num_layers: 48,
            experts_per_layer: 64,
            hidden_dim: 2048,
            total_vram_slots: 700,
            max_pinned_ram_bytes: 4 * 1024 * 1024 * 1024, // 4 GB
            swap_interval: 32,
            enable_doorbell: true,
            doorbell_config: DoorbellConfig::default(),
        }
    }
}

/// Statistics about expert cache operations.
#[derive(Debug, Clone, Default)]
pub struct ExpertCacheStats {
    /// Total number of expert computations performed.
    pub total_computes: u64,
    /// Computations served from VRAM.
    pub vram_computes: u64,
    /// Computations served from RAM.
    pub ram_computes: u64,
    /// Computations served from SSD.
    pub ssd_computes: u64,
    /// Total computation time in nanoseconds.
    pub total_compute_time_ns: u64,
    /// Number of cache evictions.
    pub evictions: u64,
    /// Number of prefetch operations initiated.
    pub prefetches: u64,
}

impl ExpertCacheStats {
    /// Get the VRAM hit rate (0.0 to 1.0).
    #[must_use]
    pub fn vram_hit_rate(&self) -> f64 {
        if self.total_computes == 0 {
            0.0
        } else {
            self.vram_computes as f64 / self.total_computes as f64
        }
    }

    /// Get the average computation time in nanoseconds.
    #[must_use]
    pub fn avg_compute_time_ns(&self) -> f64 {
        if self.total_computes == 0 {
            0.0
        } else {
            self.total_compute_time_ns as f64 / self.total_computes as f64
        }
    }
}

/// Three-tier MoE expert memory manager.
///
/// Coordinates VRAM, RAM, and SSD tiers to enable running Mixture-of-Experts
/// models on hardware where total expert weights exceed available VRAM.
pub struct ExpertCache {
    /// Configuration.
    config: ExpertCacheConfig,

    /// Expert sources for each tier (by name).
    sources: HashMap<String, Arc<dyn ExpertSource>>,

    /// Routing heat map for adaptive VRAM caching.
    heat_map: Arc<RoutingHeatMap>,

    /// Pinned memory arena for activation buffers and expert weights.
    pinned_arena: Arc<std::sync::Mutex<PinnedArena>>,

    /// Doorbell protocol for CPU/GPU overlap (optional).
    doorbell: Option<Arc<DoorbellProtocol>>,

    /// Runtime statistics (placeholder — will track hit/miss ratios, eviction counts).
    #[allow(dead_code)]
    stats: std::sync::Arc<std::sync::atomic::AtomicU64>,

    /// Current statistics (protected by a lock).
    current_stats: std::sync::Mutex<ExpertCacheStats>,
}

impl ExpertCache {
    /// Create a new expert cache with the given configuration.
    pub fn new(config: ExpertCacheConfig) -> Result<Self, ExpertCacheError> {
        let heat_map = Arc::new(RoutingHeatMap::new(
            config.num_layers,
            config.experts_per_layer,
            config.total_vram_slots,
            config.swap_interval,
        ));

        let doorbell = if config.enable_doorbell {
            Some(Arc::new(DoorbellProtocol::new(
                config.doorbell_config.clone(),
            )))
        } else {
            None
        };

        info!(
            num_layers = config.num_layers,
            experts_per_layer = config.experts_per_layer,
            total_vram_slots = config.total_vram_slots,
            max_pinned_ram_bytes = config.max_pinned_ram_bytes,
            enable_doorbell = config.enable_doorbell,
            "ExpertCache initialized"
        );

        let max_pinned = config.max_pinned_ram_bytes;

        Ok(Self {
            config,
            sources: HashMap::new(),
            heat_map,
            pinned_arena: Arc::new(std::sync::Mutex::new(PinnedArena::new(max_pinned))),
            doorbell,
            stats: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            current_stats: std::sync::Mutex::new(ExpertCacheStats::default()),
        })
    }

    /// Register an expert source for a tier.
    pub fn register_source(&mut self, name: String, source: Arc<dyn ExpertSource>) {
        info!(name = %name, "Registered expert source");
        self.sources.insert(name, source);
    }

    /// Get the number of registered expert sources.
    #[must_use]
    pub fn source_count(&self) -> usize {
        self.sources.len()
    }

    /// List names of registered expert sources.
    #[must_use]
    pub fn source_names(&self) -> Vec<String> {
        self.sources.keys().cloned().collect()
    }

    /// Allocate a pinned activation buffer for a layer.
    ///
    /// Returns the same buffer every time for the same layer (contract rule 1).
    pub fn allocate_activation_buffer(
        &self,
        layer: usize,
        token_count: usize,
    ) -> Result<Arc<PinnedBuffer>, ExpertCacheError> {
        if layer >= self.config.num_layers {
            return Err(ExpertCacheError::LayerOutOfRange {
                layer,
                max: self.config.num_layers,
            });
        }

        let size = token_count * self.config.hidden_dim * 2; // f16
        let name = format!("activation_layer_{layer}");

        let mut arena = self.pinned_arena.lock().map_err(|e| {
            ExpertCacheError::Pinned(PinnedError::AllocationFailed(format!(
                "arena lock poisoned: {e}"
            )))
        })?;

        arena.allocate(name, size).map_err(ExpertCacheError::Pinned)
    }

    /// Compute an expert's output using the appropriate tier.
    ///
    /// Checks VRAM residency first (via heat map), falls back to RAM/SSD sources.
    pub fn compute_expert(
        &self,
        layer: usize,
        expert_id: usize,
        activations: &PinnedBuffer,
        output: &mut [u8],
    ) -> Result<ExpertResult, ExpertCacheError> {
        if layer >= self.config.num_layers {
            return Err(ExpertCacheError::LayerOutOfRange {
                layer,
                max: self.config.num_layers,
            });
        }

        // Record the routing event for heat map tracking.
        self.heat_map.record_route(layer, expert_id);

        // Check if this expert is VRAM-resident.
        let from_vram = self.heat_map.is_vram_resident(layer, expert_id);

        // Find an appropriate source to compute this expert.
        // Priority: VRAM source (if available) → RAM source → SSD source.
        let result = if from_vram {
            // Try VRAM first; if no VRAM source is registered, fall through to RAM/SSD.
            match self.compute_from_source("vram", layer, expert_id, activations, output) {
                Ok(r) => r,
                Err(ExpertCacheError::NoSourceForTier { .. }) => {
                    // No VRAM source — fall back to RAM, then SSD.
                    match self.compute_from_source("ram", layer, expert_id, activations, output) {
                        Ok(r) => r,
                        Err(_) => {
                            self.compute_from_source("ssd", layer, expert_id, activations, output)?
                        }
                    }
                }
                Err(e) => return Err(e),
            }
        } else {
            // Try RAM first, then SSD.
            match self.compute_from_source("ram", layer, expert_id, activations, output) {
                Ok(r) => r,
                Err(_) => self.compute_from_source("ssd", layer, expert_id, activations, output)?,
            }
        };

        // Update statistics.
        let mut stats = self.current_stats.lock().map_err(|e| {
            ExpertCacheError::Source(ExpertError::ComputationFailed(format!(
                "stats lock poisoned: {e}"
            )))
        })?;
        stats.total_computes += 1;
        stats.total_compute_time_ns += result.compute_time_ns;
        if result.from_vram {
            stats.vram_computes += 1;
        } else if from_vram {
            // Was supposed to be VRAM but fell through — count as RAM.
            stats.ram_computes += 1;
        } else {
            stats.ssd_computes += 1;
        }

        Ok(result)
    }

    /// Compute an expert using a specific named source.
    fn compute_from_source(
        &self,
        source_name: &str,
        layer: usize,
        expert_id: usize,
        activations: &PinnedBuffer,
        output: &mut [u8],
    ) -> Result<ExpertResult, ExpertCacheError> {
        let source =
            self.sources
                .get(source_name)
                .ok_or_else(|| ExpertCacheError::NoSourceForTier {
                    tier: source_name.to_string(),
                })?;

        Ok(source.compute_expert(layer, expert_id, activations, output)?)
    }

    /// Check if an expert is currently VRAM-resident.
    #[must_use]
    pub fn is_vram_resident(&self, layer: usize, expert_id: usize) -> bool {
        self.heat_map.is_vram_resident(layer, expert_id)
    }

    /// Get the current VRAM hit rate from the heat map.
    #[must_use]
    pub fn vram_hit_rate(&self) -> f64 {
        self.heat_map.vram_hit_rate()
    }

    /// Prefetch an expert into a faster tier.
    pub fn prefetch(
        &self,
        source_name: &str,
        layer: usize,
        expert_id: usize,
    ) -> Result<PrefetchHandle, ExpertCacheError> {
        let source =
            self.sources
                .get(source_name)
                .ok_or_else(|| ExpertCacheError::NoSourceForTier {
                    tier: source_name.to_string(),
                })?;

        let handle = source.prefetch(layer, expert_id)?;

        // Update prefetch stats.
        let mut stats = self.current_stats.lock().unwrap();
        stats.prefetches += 1;

        Ok(handle)
    }

    /// Get a reference to the routing heat map.
    #[must_use]
    pub fn heat_map(&self) -> &Arc<RoutingHeatMap> {
        &self.heat_map
    }

    /// Get a reference to the doorbell protocol (if enabled).
    #[must_use]
    pub fn doorbell(&self) -> Option<&Arc<DoorbellProtocol>> {
        self.doorbell.as_ref()
    }

    /// Get current cache statistics.
    #[must_use]
    pub fn stats(&self) -> ExpertCacheStats {
        self.current_stats.lock().unwrap().clone()
    }

    /// Get the configuration.
    #[must_use]
    pub fn config(&self) -> &ExpertCacheConfig {
        &self.config
    }

    /// Get total pinned memory allocated.
    #[must_use]
    pub fn pinned_memory_used(&self) -> usize {
        self.pinned_arena.lock().unwrap().total_allocated()
    }
}

impl std::fmt::Debug for ExpertCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertCache")
            .field("config", &self.config)
            .field("source_count", &self.sources.len())
            .field("vram_hit_rate", &self.vram_hit_rate())
            .field("pinned_memory_used", &self.pinned_memory_used())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::RamExpertSource;

    fn test_config() -> ExpertCacheConfig {
        ExpertCacheConfig {
            num_layers: 2,
            experts_per_layer: 4,
            hidden_dim: 64,
            total_vram_slots: 8, // 4 per layer
            max_pinned_ram_bytes: 1024 * 1024,
            swap_interval: 10,
            enable_doorbell: false,
            doorbell_config: DoorbellConfig::default(),
        }
    }

    fn make_ram_source(config: &ExpertCacheConfig) -> Arc<dyn ExpertSource> {
        let mut source = RamExpertSource::new(
            "test-ram".to_string(),
            config.num_layers,
            config.experts_per_layer,
            config.hidden_dim,
        );

        // Load placeholder weights for all experts.
        let weight_size = 3 * config.hidden_dim * (config.hidden_dim * 4) * 2;
        for layer in 0..config.num_layers {
            for expert in 0..config.experts_per_layer {
                source
                    .load_expert_weights(layer, expert, vec![0u8; weight_size])
                    .unwrap();
            }
        }

        Arc::new(source) as Arc<dyn ExpertSource>
    }

    #[test]
    fn test_expert_cache_creation() {
        let config = test_config();
        let cache = ExpertCache::new(config).unwrap();

        assert_eq!(cache.source_count(), 0);
        assert_eq!(cache.vram_hit_rate(), 0.0);
    }

    #[test]
    fn test_register_and_compute() {
        let config = test_config();
        let mut cache = ExpertCache::new(config.clone()).unwrap();

        let source = make_ram_source(&config);
        cache.register_source("ram".to_string(), Arc::clone(&source));

        assert_eq!(cache.source_count(), 1);
        assert!(cache.source_names().contains(&"ram".to_string()));

        // Allocate activation buffer (1 token * 64 hidden * 2 bytes = 128).
        let activations = cache.allocate_activation_buffer(0, 1).unwrap();
        let mut output = vec![0u8; 128];

        // Compute expert 0 in layer 0.
        let result = cache
            .compute_expert(0, 0, &activations, &mut output)
            .unwrap();
        assert_eq!(result.token_count, 1);
        assert_eq!(result.hidden_dim, 64);
    }

    #[test]
    fn test_activation_buffer_stability() {
        let config = test_config();
        let cache = ExpertCache::new(config).unwrap();

        // Same layer → same buffer address.
        let buf1 = cache.allocate_activation_buffer(0, 1).unwrap();
        let buf2 = cache.allocate_activation_buffer(0, 1).unwrap();

        assert_eq!(buf1.as_ptr(), buf2.as_ptr());
    }

    #[test]
    fn test_stats_tracking() {
        let config = test_config();
        let mut cache = ExpertCache::new(config.clone()).unwrap();

        let source = make_ram_source(&config);
        cache.register_source("ram".to_string(), source);

        let activations = cache.allocate_activation_buffer(0, 1).unwrap();
        let mut output = vec![0u8; 128];

        for _ in 0..5 {
            cache
                .compute_expert(0, 0, &activations, &mut output)
                .unwrap();
        }

        let stats = cache.stats();
        assert_eq!(stats.total_computes, 5);
    }

    #[test]
    fn test_layer_out_of_range() {
        let config = test_config();
        let cache = ExpertCache::new(config.clone()).unwrap();

        let result = cache.allocate_activation_buffer(99, 1);
        assert!(matches!(
            result,
            Err(ExpertCacheError::LayerOutOfRange { .. })
        ));
    }

    #[test]
    fn test_no_source_for_tier() {
        let config = test_config();
        let cache = ExpertCache::new(config.clone()).unwrap();

        let activations = cache.allocate_activation_buffer(0, 1).unwrap();
        let mut output = vec![0u8; 128];

        // No sources registered → should fail.
        let result = cache.compute_expert(0, 0, &activations, &mut output);
        assert!(matches!(
            result,
            Err(ExpertCacheError::NoSourceForTier { .. })
        ));
    }
}
