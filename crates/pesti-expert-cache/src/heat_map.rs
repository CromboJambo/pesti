//! Adaptive routing heat map for VRAM expert cache management.
//!
//! Tracks which experts are most frequently routed to during inference and
//! uses that information to decide which experts stay in the fast VRAM tier
//! versus being evicted to slower RAM/SSD tiers.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::RwLock;
use tracing::debug;

/// Strategy for updating heat scores and triggering cache swaps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeatUpdateStrategy {
    /// Update heat scores every token (most accurate, highest overhead).
    PerToken,
    /// Update heat scores every N tokens (default: 32).
    EveryNTokens(usize),
    /// Only update at the end of each sequence (lowest overhead).
    PerSequence,
}

impl Default for HeatUpdateStrategy {
    fn default() -> Self {
        Self::EveryNTokens(32)
    }
}

/// Tracks routing frequencies per layer and manages VRAM slot allocation.
///
/// The heat map maintains a score for each (layer, expert_id) pair based on
/// how often that expert is routed to. Every `swap_interval` tokens, the
/// scores are re-ranked and the top-N experts per layer are kept in VRAM.
///
/// VRAM slots are partitioned evenly per layer:
/// - Layer 0 gets slots [0, q)
/// - Layer 1 gets slots [q, 2q)
/// - ...
/// where q = total_vram_slots / num_layers
#[derive(Debug)]
pub struct RoutingHeatMap {
    /// Number of transformer layers.
    num_layers: usize,
    /// Number of experts per layer.
    experts_per_layer: usize,
    /// Total number of VRAM slots available for expert caching.
    total_vram_slots: usize,
    /// Number of VRAM slots allocated per layer (total / num_layers).
    slots_per_layer: usize,

    /// Heat scores: (layer, expert_id) -> cumulative routing count.
    heat_scores: RwLock<HashMap<(usize, usize), u64>>,

    /// Current VRAM residency set: layer -> set of resident expert IDs.
    vram_resident: RwLock<HashMap<usize, Vec<usize>>>,

    /// Total tokens processed since last cache update.
    tokens_since_update: AtomicU64,

    /// Interval between cache updates (in tokens).
    swap_interval: usize,

    /// Update strategy.
    strategy: HeatUpdateStrategy,

    /// Running total of all routing events (for hit rate calculation).
    total_routes: AtomicU64,
    /// Count of routes that hit a VRAM-resident expert.
    vram_hits: AtomicU64,
}

impl RoutingHeatMap {
    /// Create a new routing heat map.
    #[must_use]
    pub fn new(
        num_layers: usize,
        experts_per_layer: usize,
        total_vram_slots: usize,
        swap_interval: usize,
    ) -> Self {
        let slots_per_layer = total_vram_slots / num_layers;

        // Initialize VRAM residency with the first N experts per layer
        // (will be updated based on actual routing after warmup).
        let mut vram_resident = HashMap::new();
        for layer in 0..num_layers {
            let initial: Vec<usize> = (0..slots_per_layer.min(experts_per_layer)).collect();
            vram_resident.insert(layer, initial);
        }

        Self {
            num_layers,
            experts_per_layer,
            total_vram_slots,
            slots_per_layer,
            heat_scores: RwLock::new(HashMap::new()),
            vram_resident: RwLock::new(vram_resident),
            tokens_since_update: AtomicU64::new(0),
            swap_interval,
            strategy: HeatUpdateStrategy::default(),
            total_routes: AtomicU64::new(0),
            vram_hits: AtomicU64::new(0),
        }
    }

    /// Record a routing event (expert was selected for a token).
    pub fn record_route(&self, layer: usize, expert_id: usize) {
        if layer >= self.num_layers || expert_id >= self.experts_per_layer {
            return;
        }

        // Update heat score.
        let mut scores = self.heat_scores.write();
        *scores.entry((layer, expert_id)).or_insert(0) += 1;

        // Track hit rate.
        self.total_routes.fetch_add(1, Ordering::Relaxed);
        if self.is_vram_resident(layer, expert_id) {
            self.vram_hits.fetch_add(1, Ordering::Relaxed);
        }

        // Check if we should trigger a cache update.
        let tokens = self.tokens_since_update.fetch_add(1, Ordering::Relaxed) + 1;
        if tokens >= self.swap_interval as u64 {
            self.maybe_update_cache();
        }
    }

    /// Record that a token was processed (for per-token strategy).
    pub fn record_token(&self) {
        let tokens = self.tokens_since_update.fetch_add(1, Ordering::Relaxed) + 1;
        if tokens >= self.swap_interval as u64 {
            self.maybe_update_cache();
        }
    }

    /// Check if an expert is currently in VRAM.
    #[must_use]
    pub fn is_vram_resident(&self, layer: usize, expert_id: usize) -> bool {
        let resident = self.vram_resident.read();
        resident
            .get(&layer)
            .map(|experts| experts.contains(&expert_id))
            .unwrap_or(false)
    }

    /// Get the current VRAM-resident experts for a layer.
    #[must_use]
    pub fn vram_residents_for_layer(&self, layer: usize) -> Vec<usize> {
        let resident = self.vram_resident.read();
        resident.get(&layer).cloned().unwrap_or_default()
    }

    /// Get the current VRAM hit rate (0.0 to 1.0).
    #[must_use]
    pub fn vram_hit_rate(&self) -> f64 {
        let total = self.total_routes.load(Ordering::Relaxed);
        let hits = self.vram_hits.load(Ordering::Relaxed);
        if total == 0 {
            0.0
        } else {
            hits as f64 / total as f64
        }
    }

    /// Get the number of VRAM slots per layer.
    #[must_use]
    pub fn slots_per_layer(&self) -> usize {
        self.slots_per_layer
    }

    /// Get the total number of VRAM slots.
    #[must_use]
    pub fn total_vram_slots(&self) -> usize {
        self.total_vram_slots
    }

    /// Force an immediate cache update (for testing or manual intervention).
    pub fn force_update(&self) {
        self.update_cache();
    }

    /// Reset all heat scores and counters (e.g., when loading a new model).
    pub fn reset(&self) {
        self.heat_scores.write().clear();
        self.tokens_since_update.store(0, Ordering::Relaxed);
        self.total_routes.store(0, Ordering::Relaxed);
        self.vram_hits.store(0, Ordering::Relaxed);

        // Re-initialize VRAM residency with first N experts per layer.
        let mut vram_resident = HashMap::new();
        for layer in 0..self.num_layers {
            let initial: Vec<usize> =
                (0..self.slots_per_layer.min(self.experts_per_layer)).collect();
            vram_resident.insert(layer, initial);
        }
        *self.vram_resident.write() = vram_resident;
    }

    /// Maybe update the cache based on the current strategy.
    fn maybe_update_cache(&self) {
        match self.strategy {
            HeatUpdateStrategy::PerToken => {
                self.update_cache();
            }
            HeatUpdateStrategy::EveryNTokens(_) => {
                // Already checked in record_route/record_token.
                self.update_cache();
            }
            HeatUpdateStrategy::PerSequence => {
                // Only update when explicitly told (via force_update).
            }
        }
    }

    /// Re-rank experts by heat score and update VRAM residency.
    fn update_cache(&self) {
        let scores = self.heat_scores.read();

        if scores.is_empty() {
            // No data yet — keep initial assignment.
            return;
        }

        let mut new_resident = HashMap::new();

        for layer in 0..self.num_layers {
            // Collect all experts in this layer with their heat scores.
            let mut layer_experts: Vec<(usize, u64)> = scores
                .iter()
                .filter(|((l, _), _)| *l == layer)
                .map(|(&(_, e), &score)| (e, score))
                .collect();

            // Include experts with zero score (they exist but haven't been routed to yet).
            for expert_id in 0..self.experts_per_layer {
                if !layer_experts.iter().any(|(e, _)| *e == expert_id) {
                    layer_experts.push((expert_id, 0));
                }
            }

            // Sort by heat score descending.
            layer_experts.sort_by_key(|&(_, score)| std::cmp::Reverse(score));

            // Take the top N (slots_per_layer) experts.
            let top_experts: Vec<usize> = layer_experts
                .into_iter()
                .take(self.slots_per_layer)
                .map(|(expert_id, _)| expert_id)
                .collect();

            new_resident.insert(layer, top_experts);
        }

        *self.vram_resident.write() = new_resident;
        self.tokens_since_update.store(0, Ordering::Relaxed);

        debug!(
            hit_rate = self.vram_hit_rate(),
            "Routing heat map: cache updated"
        );
    }
}

impl Default for RoutingHeatMap {
    fn default() -> Self {
        // Reasonable defaults for a 30B MoE model (e.g., Qwen3-30B-A3B).
        Self::new(
            48,  // layers
            64,  // experts per layer
            700, // total VRAM slots (~700 experts cached in VRAM)
            32,  // update every 32 tokens
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_heat_map_initialization() {
        let map = RoutingHeatMap::new(4, 8, 16, 32); // 4 layers, 8 experts, 16 slots

        assert_eq!(map.slots_per_layer(), 4); // 16 / 4 layers
        assert_eq!(map.total_vram_slots(), 16);

        // Initial residency: first 4 experts per layer.
        assert_eq!(map.vram_residents_for_layer(0), vec![0, 1, 2, 3]);
        assert_eq!(map.vram_residents_for_layer(3), vec![0, 1, 2, 3]);
    }

    #[test]
    fn test_record_route_updates_heat() {
        let map = RoutingHeatMap::new(1, 4, 2, 10); // 1 layer, 4 experts, 2 slots

        // Route to expert 0 many times.
        for _ in 0..5 {
            map.record_route(0, 0);
        }
        // Route to expert 1 a few times.
        for _ in 0..3 {
            map.record_route(0, 1);
        }
        // Route to expert 2 once.
        map.record_route(0, 2);

        // Force cache update.
        map.force_update();

        // Top 2 experts should be 0 and 1.
        let residents = map.vram_residents_for_layer(0);
        assert!(residents.contains(&0));
        assert!(residents.contains(&1));
        assert_eq!(residents.len(), 2);
    }

    #[test]
    fn test_vram_hit_rate() {
        let map = RoutingHeatMap::new(1, 4, 2, 100); // High interval to avoid auto-update.

        // Initial residency: experts 0 and 1.
        assert!(map.is_vram_resident(0, 0));
        assert!(map.is_vram_resident(0, 1));
        assert!(!map.is_vram_resident(0, 2));

        map.record_route(0, 0); // Hit
        map.record_route(0, 1); // Hit
        map.record_route(0, 2); // Miss
        map.record_route(0, 3); // Miss

        let rate = map.vram_hit_rate();
        assert!((rate - 0.5).abs() < f64::EPSILON);
    }

    #[test]
    fn test_reset_clears_scores() {
        let map = RoutingHeatMap::new(1, 4, 2, 100);

        for _ in 0..10 {
            map.record_route(0, 3);
        }
        map.force_update();
        assert!(map.is_vram_resident(0, 3));

        map.reset();

        // After reset, back to initial assignment (experts 0 and 1).
        assert!(map.is_vram_resident(0, 0));
        assert!(map.is_vram_resident(0, 1));
        assert!(!map.is_vram_resident(0, 3));
    }

    #[test]
    fn test_slots_capped_at_expert_count() {
        // More slots than experts — should cap at expert count.
        let map = RoutingHeatMap::new(1, 4, 16, 32); // 4 experts but 16 slots

        assert_eq!(map.slots_per_layer(), 16);
        // But residents can't exceed 4 experts.
        let residents = map.vram_residents_for_layer(0);
        assert_eq!(residents.len(), 4);
    }
}
