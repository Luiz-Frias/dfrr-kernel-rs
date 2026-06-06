//! Shadow PQ collector — parasitic Lane 3 measurement.
//!
//! Hooks into `FlatCosineIndex::query_with_shadow` to record what PQ
//! *would have* scored for each `(query, candidate)` pair. The collector
//! pre-encodes all vectors at construction time so the hot path only does
//! ADC table lookups (no encoding, no allocation).
//!
//! # Hot-path contract
//!
//! - ADC distance table: built **once per query** before the candidate loop.
//! - Per candidate: one table lookup (O(n_sub) additions). No allocation.
//! - Observations: batch-appended under a **single `Mutex` lock** after the
//!   candidate loop completes. Never locked per candidate.

use super::codebook::PQCodebook;
use super::config::ShadowPQConfig;
use super::error::PQError;
use super::report::{PQTightnessReport, RatioStats};
use crate::dfrr::rank::ClusterId;
use crate::types::NodeId;
use crate::vectors::VectorStore;
use std::sync::{Arc, Mutex};

/// Default ring buffer capacity.
const DEFAULT_MAX_OBSERVATIONS: usize = 16_384;

/// A single shadow PQ observation.
#[derive(Debug, Clone, Copy)]
struct ShadowObservation {
    /// `pq_distance / true_distance` ratio.
    ratio: f32,
    /// Whether the candidate was in the same cluster as the query.
    intra_cluster: bool,
}

/// Thread-safe shadow PQ collector.
///
/// Constructed with a pre-trained codebook and pre-encoded vector codes.
/// The collector is attached to `IndexState::Staging` and `IndexState::Building`
/// variants. On promotion, [`report`](Self::report) extracts the accumulated
/// statistics.
#[derive(Debug)]
pub struct ShadowPQCollector {
    /// Trained codebook for ADC computation.
    codebook: Arc<PQCodebook>,
    /// Pre-encoded PQ codes: `[n_vectors * n_sub]` flat.
    codes: Vec<u8>,
    /// Exact per-node PQ reconstruction residual norm.
    residual_norms: Vec<f32>,
    /// Number of sub-vectors per code.
    n_sub: usize,
    /// Ring buffer of observations (fixed capacity, wraps on overflow).
    observations: Mutex<ObservationBuffer>,
    /// Sampling and configuration.
    config: ShadowPQConfig,
}

/// Fixed-capacity ring buffer for observations.
#[derive(Debug)]
struct ObservationBuffer {
    data: Vec<ShadowObservation>,
    write_pos: usize,
    total_recorded: usize,
    capacity: usize,
}

impl ObservationBuffer {
    fn new(capacity: usize) -> Self {
        Self {
            data: Vec::with_capacity(capacity),
            write_pos: 0,
            total_recorded: 0,
            capacity,
        }
    }

    fn push(&mut self, obs: ShadowObservation) {
        if self.capacity == 0 {
            return;
        }
        if self.data.len() < self.capacity {
            self.data.push(obs);
        } else if let Some(slot) = self.data.get_mut(self.write_pos) {
            *slot = obs;
        }
        self.write_pos = (self.write_pos + 1) % self.capacity;
        self.total_recorded += 1;
    }
}

impl ShadowPQCollector {
    /// Build a shadow PQ collector by training a codebook and pre-encoding all vectors.
    ///
    /// # Errors
    ///
    /// Returns [`PQError`] if codebook training or vector encoding fails.
    pub fn build(vectors: &impl VectorStore, config: ShadowPQConfig) -> Result<Self, PQError> {
        // Validate config before doing any heavy work.
        if !config.enabled {
            // Return a stub collector with empty codes when disabled.
            return Ok(Self {
                codebook: Arc::new(PQCodebook::train(vectors, config.codebook, config.seed)?),
                codes: Vec::new(),
                residual_norms: Vec::new(),
                n_sub: config.codebook.n_sub,
                observations: Mutex::new(ObservationBuffer::new(0)),
                config,
            });
        }

        if !config.sample_rate.is_finite() || config.sample_rate < 0.0 || config.sample_rate > 1.0 {
            return Err(PQError::InvalidConfig {
                reason: "sample_rate must be finite and within [0.0, 1.0]",
            });
        }

        let codebook = PQCodebook::train(vectors, config.codebook, config.seed)?;
        let n_sub = codebook.n_sub();
        let n_vectors = vectors.len();
        let dimension = vectors.dimension();

        // Pre-encode all vectors. Each vector is L2-normalized before encoding
        // to match the normalized codebook (trained on normalized vectors).
        let mut codes = Vec::with_capacity(n_vectors * n_sub);
        let mut residual_norms = Vec::with_capacity(n_vectors);
        let mut scratch = vec![0.0_f32; dimension];
        for i in 0..n_vectors {
            let node = NodeId::try_from_usize(i).map_err(|e| PQError::VectorStoreAccess {
                reason: format!("node id conversion: {e}"),
            })?;
            vectors.dequantize_into(node, &mut scratch).map_err(|e| {
                PQError::VectorStoreAccess {
                    reason: format!("dequantize node {i}: {e}"),
                }
            })?;
            // L2-normalize to match the normalized codebook.
            let norm_sq: f32 = scratch.iter().map(|x| x * x).sum();
            if norm_sq > f32::EPSILON {
                let inv_norm = 1.0 / norm_sq.sqrt();
                for x in &mut scratch {
                    *x *= inv_norm;
                }
            }
            let (code, residual_norm) = codebook.encode_with_residual_norm(&scratch)?;
            codes.extend_from_slice(&code);
            residual_norms.push(residual_norm);
        }

        Ok(Self {
            codebook: Arc::new(codebook),
            codes,
            residual_norms,
            n_sub,
            observations: Mutex::new(ObservationBuffer::new(DEFAULT_MAX_OBSERVATIONS)),
            config,
        })
    }

    /// Build the per-query ADC distance table.
    ///
    /// Call this **once** before the candidate loop, then pass the table
    /// to [`shadow_distance`](Self::shadow_distance) for each candidate.
    ///
    /// # Errors
    ///
    /// Returns [`PQError`] if the query dimension doesn't match the codebook.
    pub fn build_query_table(&self, query: &[f32]) -> Result<Vec<f32>, PQError> {
        let mut table = Vec::with_capacity(self.n_sub * self.codebook.n_centroids());
        self.codebook
            .fill_distance_table_normalized_query(query, &mut table)?;
        Ok(table)
    }

    /// Recommend an upfront reservation for a query batch.
    ///
    /// The batch remains growable to preserve correctness when a particular
    /// query samples more candidates than expected, but most queries should
    /// stay close to the deterministic sample rate.
    #[expect(
        clippy::cast_precision_loss,
        reason = "candidate counts must be multiplied by a fractional sample rate"
    )]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "ceiling the positive estimate bounds the reservation to usize"
    )]
    #[expect(
        clippy::cast_sign_loss,
        reason = "sample rate is clamped to positive values before conversion"
    )]
    #[must_use]
    pub fn recommended_batch_capacity(&self, candidate_count: usize) -> usize {
        if !self.is_enabled() || candidate_count == 0 {
            return 0;
        }

        let sample_rate = self.config.sample_rate;
        if sample_rate >= 1.0 {
            return candidate_count;
        }
        if !sample_rate.is_finite() || sample_rate <= 0.0 {
            return 0;
        }

        let estimated = (candidate_count as f64 * f64::from(sample_rate)).ceil() as usize;
        estimated.clamp(1, candidate_count)
    }

    /// Compute the PQ approximate distance for a single candidate.
    ///
    /// Uses the pre-built ADC table and the pre-encoded codes. Pure
    /// table lookups — no allocation, no encoding.
    pub fn shadow_distance(&self, table: &[f32], node: NodeId) -> Option<f32> {
        let start = node.as_u32() as usize * self.n_sub;
        let code = self.codes.get(start..start + self.n_sub)?;
        self.codebook.asymmetric_distance(table, code).ok()
    }

    /// Record a batch of raw `(true_distance, pq_distance)` pairs from a single query.
    ///
    /// Takes the `Mutex` lock **once** for the entire batch. Call this
    /// after the candidate loop completes, not per candidate.
    ///
    /// `query_cluster` and `candidate_cluster` are `None` when cluster
    /// information is not available (Lane 1 flat search does not resolve clusters).
    pub fn record_raw_batch(&self, pairs: &[(f32, f32)]) {
        self.record_raw_batch_with_clusters(pairs, None, None);
    }

    /// Record a batch of raw `(true_distance, pq_distance)` pairs with cluster context.
    ///
    /// When cluster identifiers are provided, the observations are classified as
    /// intra-cluster or cross-cluster for separate percentile reporting.
    ///
    /// Takes the `Mutex` lock **once** for the entire batch.
    pub fn record_raw_batch_with_clusters(
        &self,
        pairs: &[(f32, f32)],
        query_cluster: Option<ClusterId>,
        candidate_cluster: Option<ClusterId>,
    ) {
        if !self.is_enabled() || pairs.is_empty() {
            return;
        }
        if let Ok(mut buf) = self.observations.lock() {
            for &(true_dist, pq_dist) in pairs {
                buf.push(make_observation(
                    true_dist,
                    pq_dist,
                    query_cluster,
                    candidate_cluster,
                ));
            }
        }
    }

    /// Determine whether a given query-candidate pair should be sampled.
    ///
    /// Uses a deterministic hash of the query index and candidate node
    /// to avoid mutable RNG state on the hot path.
    #[must_use]
    pub fn should_sample(&self, query_hash: u64, node: NodeId) -> bool {
        if !self.is_enabled() {
            return false;
        }
        if (self.config.sample_rate - 1.0).abs() < f32::EPSILON {
            return true;
        }
        if self.config.sample_rate <= 0.0 {
            return false;
        }
        // Deterministic hash: mix query hash with node id.
        let mixed = query_hash ^ (u64::from(node.as_u32()).wrapping_mul(0x517c_c1b7_2722_0a95));
        // Compare low 16 bits of hash against sample rate scaled to u16 range.
        // Mask guarantees the value fits in u16; try_from handles defensively.
        let hash_16 = u16::try_from(mixed & 0xFFFF).unwrap_or(0);
        f32::from(hash_16) < self.config.sample_rate * f32::from(u16::MAX)
    }

    /// Build the tightness report from accumulated observations.
    #[must_use]
    pub fn report(&self) -> PQTightnessReport {
        let (snapshot, total_recorded) = self.observations.lock().map_or_else(
            |_| (Vec::new(), 0),
            |buf| (buf.data.clone(), buf.total_recorded),
        );

        let sample_count = total_recorded;
        let mut all_ratios: Vec<f32> = snapshot.iter().map(|o| o.ratio).collect();
        let mut intra_ratios: Vec<f32> = snapshot
            .iter()
            .filter(|o| o.intra_cluster)
            .map(|o| o.ratio)
            .collect();
        let mut cross_ratios: Vec<f32> = snapshot
            .iter()
            .filter(|o| !o.intra_cluster)
            .map(|o| o.ratio)
            .collect();

        PQTightnessReport {
            sample_count,
            overall: RatioStats::from_ratios(&mut all_ratios),
            intra_cluster: RatioStats::from_ratios(&mut intra_ratios),
            cross_cluster: RatioStats::from_ratios(&mut cross_ratios),
            embedding_model: None,
        }
    }

    /// Whether shadow PQ collection is enabled in the config.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    /// Extract the codebook and pre-encoded codes for [`PQBound`](crate::dfrr::ub::PQBound)
    /// construction.
    ///
    /// **Consumes** the collector (by value). The `codes: Vec<u8>` is moved
    /// (zero-copy ownership transfer). The observation ring buffer is dropped,
    /// freeing ~260KB.
    ///
    /// Returns `(codebook, codes, residual_norms, n_vectors)`.
    ///
    /// # Usage
    ///
    /// Call at promotion time after [`report`](Self::report) has been extracted:
    ///
    /// ```ignore
    /// let report = collector.report();
    /// let (codebook, codes, residual_norms, n_vectors) = collector.extract_for_pq_bound();
    /// let pq_bound = PQBound::new_with_residual_norms(codebook, codes, residual_norms, n_vectors)?;
    /// ```
    #[must_use]
    pub fn extract_for_pq_bound(self) -> (Arc<PQCodebook>, Vec<u8>, Vec<f32>, usize) {
        let n_vectors = self.codes.len().checked_div(self.n_sub).unwrap_or(0);
        // `self.observations` (Mutex<ObservationBuffer>) is dropped here,
        // freeing the ring buffer allocation.
        (self.codebook, self.codes, self.residual_norms, n_vectors)
    }
}

/// Create a shadow observation from true and PQ distances.
#[must_use]
fn make_observation(
    true_distance: f32,
    pq_distance: f32,
    query_cluster: Option<ClusterId>,
    candidate_cluster: Option<ClusterId>,
) -> ShadowObservation {
    let ratio = if true_distance > f32::EPSILON {
        (pq_distance / true_distance).max(0.0)
    } else {
        // Self-distance or near-zero: ratio is meaningless, record 1.0
        1.0
    };

    let intra_cluster = match (query_cluster, candidate_cluster) {
        (Some(q), Some(c)) => q == c,
        _ => false,
    };

    ShadowObservation {
        ratio,
        intra_cluster,
    }
}

/// Deterministic query hash for sampling decisions.
///
/// Mixes the query vector's first few values into a u64 hash.
#[must_use]
pub(crate) fn query_hash(query: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325; // FNV offset basis
    for &val in query.iter().take(8) {
        h ^= u64::from(val.to_bits());
        h = h.wrapping_mul(0x0100_0000_01b3); // FNV prime
    }
    h
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pq::config::PQConfig;
    use crate::vectors::Float32Vectors;

    fn fixture_vectors() -> Float32Vectors {
        let data: Vec<Vec<f32>> = (0..16)
            .map(|i| {
                let base = i as f32 / 16.0;
                (0..8).map(|d| base + d as f32 * 0.1).collect()
            })
            .collect();
        Float32Vectors::from_f32(&data).unwrap_or_else(|e| panic!("test vectors: {e}"))
    }

    fn tiny_shadow_config() -> ShadowPQConfig {
        ShadowPQConfig {
            enabled: true,
            sample_rate: 1.0,
            codebook: PQConfig {
                n_sub: 2,
                n_centroids: 2,
                min_training_vectors: 4,
                sub_dim: 4,
            },
            seed: 42,
        }
    }

    #[test]
    fn build_produces_pre_encoded_codes() {
        let vectors = fixture_vectors();
        let config = tiny_shadow_config();
        let collector = ShadowPQCollector::build(&vectors, config).unwrap();

        // 16 vectors * 2 sub-vectors = 32 codes
        assert_eq!(collector.codes.len(), 16 * 2);
        assert!(collector.codes.iter().all(|&c| c < 2)); // < n_centroids
        assert_eq!(collector.residual_norms.len(), 16);
        assert!(
            collector
                .residual_norms
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0)
        );
    }

    #[test]
    fn shadow_distance_returns_non_negative() {
        let vectors = fixture_vectors();
        let config = tiny_shadow_config();
        let collector = ShadowPQCollector::build(&vectors, config).unwrap();

        let query = vec![0.5_f32; 8];
        let table = collector.build_query_table(&query).unwrap();

        let node = NodeId::try_from_usize(0).unwrap();
        let dist = collector.shadow_distance(&table, node);
        assert!(dist.is_some());
        assert!(dist.unwrap() >= 0.0);
    }

    #[test]
    fn build_query_table_normalizes_non_unit_queries() {
        let vectors = fixture_vectors();
        let config = tiny_shadow_config();
        let collector = ShadowPQCollector::build(&vectors, config).unwrap();

        let query = vec![0.5_f32; 8];
        let table = collector.build_query_table(&query).unwrap();

        let norm = query.iter().map(|x| x * x).sum::<f32>().sqrt();
        let normalized_query: Vec<f32> = query.iter().map(|x| x / norm).collect();
        let expected = collector
            .codebook
            .build_distance_table(&normalized_query)
            .unwrap();

        assert_eq!(table.len(), expected.len());
        for (actual, expected) in table.iter().zip(expected.iter()) {
            assert!(
                (actual - expected).abs() < 1e-6,
                "expected normalized table entry {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn record_raw_batch_accumulates_observations() {
        let vectors = fixture_vectors();
        let config = tiny_shadow_config();
        let collector = ShadowPQCollector::build(&vectors, config).unwrap();

        let pairs = vec![(1.0_f32, 1.2_f32), (0.5, 0.8)];
        collector.record_raw_batch(&pairs);

        let report = collector.report();
        assert_eq!(report.sample_count, 2);
    }

    #[test]
    fn report_accumulates_multiple_batches() {
        let vectors = fixture_vectors();
        let config = tiny_shadow_config();
        let collector = ShadowPQCollector::build(&vectors, config).unwrap();

        collector.record_raw_batch(&[(1.0, 1.2), (0.5, 0.8)]);
        collector.record_raw_batch(&[(0.3, 0.4)]);

        let report = collector.report();
        assert_eq!(report.sample_count, 3);
    }

    #[test]
    fn sample_rate_1_always_samples() {
        let vectors = fixture_vectors();
        let config = tiny_shadow_config();
        let collector = ShadowPQCollector::build(&vectors, config).unwrap();

        let node = NodeId::try_from_usize(5).unwrap();
        assert!(collector.should_sample(12345, node));
    }

    #[test]
    fn sample_rate_0_never_samples() {
        let vectors = fixture_vectors();
        let mut config = tiny_shadow_config();
        config.sample_rate = 0.0;
        let collector = ShadowPQCollector::build(&vectors, config).unwrap();

        let node = NodeId::try_from_usize(5).unwrap();
        assert!(!collector.should_sample(12345, node));
    }

    #[test]
    fn disabled_collector_never_samples_or_reserves() {
        let vectors = fixture_vectors();
        let mut config = tiny_shadow_config();
        config.enabled = false;
        let collector = ShadowPQCollector::build(&vectors, config).unwrap();

        let node = NodeId::try_from_usize(5).unwrap();
        assert!(!collector.should_sample(12345, node));
        assert_eq!(collector.recommended_batch_capacity(vectors.len()), 0);
    }

    #[test]
    fn disabled_collector_ignores_recorded_batches() {
        let vectors = fixture_vectors();
        let mut config = tiny_shadow_config();
        config.enabled = false;
        let collector = ShadowPQCollector::build(&vectors, config).unwrap();

        collector.record_raw_batch(&[(1.0, 1.2), (0.5, 0.75)]);
        collector.record_raw_batch_with_clusters(&[(0.25, 0.3)], None, None);

        let report = collector.report();
        assert_eq!(report.sample_count, 0);
    }

    #[test]
    fn recommended_batch_capacity_tracks_sample_rate() {
        let vectors = fixture_vectors();
        let mut config = tiny_shadow_config();
        config.sample_rate = 0.25;
        let collector = ShadowPQCollector::build(&vectors, config).unwrap();

        assert_eq!(collector.recommended_batch_capacity(16), 4);
        assert_eq!(collector.recommended_batch_capacity(3), 1);
    }

    #[test]
    fn ring_buffer_wraps_at_capacity() {
        let mut buf = ObservationBuffer::new(3);
        for i in 0..5 {
            buf.push(ShadowObservation {
                ratio: i as f32,
                intra_cluster: false,
            });
        }
        assert_eq!(buf.data.len(), 3);
        assert_eq!(buf.total_recorded, 5);
        // Oldest values overwritten: should have 2.0, 3.0, 4.0
        let ratios: Vec<f32> = buf.data.iter().map(|o| o.ratio).collect();
        assert!(ratios.contains(&3.0));
        assert!(ratios.contains(&4.0));
    }

    #[test]
    fn observation_ratio_handles_zero_distance() {
        let obs = make_observation(0.0, 0.5, None, None);
        assert!((obs.ratio - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn query_hash_is_deterministic() {
        let q = vec![0.5_f32; 8];
        assert_eq!(query_hash(&q), query_hash(&q));
    }

    #[test]
    fn query_hash_differs_for_different_queries() {
        let q1 = vec![0.5_f32; 8];
        let q2 = vec![0.6_f32; 8];
        assert_ne!(query_hash(&q1), query_hash(&q2));
    }
}
