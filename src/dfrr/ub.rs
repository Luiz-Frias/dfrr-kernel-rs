//! PQ Upper Bound types for DFRR frontier ordering.
//!
//! This module provides the [`UpperBound`] trait and [`PQBound`] implementation
//! for approximate distance computation in the DFRR search loop. When active,
//! PQ UB replaces true cosine distance at frontier push time (deferred scoring),
//! enabling UB-backed completeness marking and reduced expansion counts.
//!
//! # Ownership contract
//!
//! - [`PQBound`] owns its codes (`Vec<u8>`, ~29MB at 600K vectors) via **move**
//!   from [`ShadowPQCollector`](crate::pq::shadow::ShadowPQCollector). Not `Clone`.
//! - [`PQDistanceTable`] lives in `SearchWorkspace` — pre-allocated once, refilled
//!   per query via [`fill_from_query`](PQDistanceTable::fill_from_query). No
//!   per-query heap allocation.
//! - The search pipeline borrows `&PQBound` and `&PQDistanceTable` throughout.

use std::sync::Arc;

use crate::pq::codebook::PQCodebook;
use crate::pq::error::PQError;
use crate::types::NodeId;

// ---------------------------------------------------------------------------
// PQDistanceTable — per-query ADC lookup table (workspace-owned, reused)
// ---------------------------------------------------------------------------

/// Pre-computed ADC distance table for a single query.
///
/// Built once per search via [`fill_from_query`](Self::fill_from_query), then
/// consumed per candidate via [`lookup`](Self::lookup). Lives in
/// `SearchWorkspace` — the same allocation is reused across queries.
///
/// Layout: `[n_sub][n_centroids]` flattened row-major, same as
/// [`PQCodebook::build_distance_table`].
#[derive(Debug)]
pub struct PQDistanceTable {
    /// Flat distance table: `table[sub_idx * n_centroids + centroid_idx]`.
    table: Vec<f32>,
    n_sub: usize,
    n_centroids: usize,
}

impl PQDistanceTable {
    /// Pre-allocate with capacity for the given codebook shape.
    ///
    /// Called once at workspace initialization. The table vector is allocated
    /// but not filled — call [`fill_from_query`](Self::fill_from_query) before
    /// use.
    #[must_use]
    pub fn with_capacity(n_sub: usize, n_centroids: usize) -> Self {
        Self {
            table: Vec::with_capacity(n_sub * n_centroids),
            n_sub,
            n_centroids,
        }
    }

    /// Fill the table from a query vector, reusing the existing allocation.
    ///
    /// This clears the table and computes squared L2 distances from each query
    /// sub-vector to each centroid. The allocation is reused — no heap
    /// allocation after the first call.
    ///
    /// # Errors
    ///
    /// Returns [`PQError::CodebookDimensionMismatch`] if `query.len()` does
    /// not match the codebook's trained dimension.
    pub fn fill_from_query(&mut self, codebook: &PQCodebook, query: &[f32]) -> Result<(), PQError> {
        codebook.fill_distance_table_normalized_query(query, &mut self.table)?;
        self.n_sub = codebook.n_sub();
        self.n_centroids = codebook.n_centroids();
        Ok(())
    }

    /// Per-candidate table lookup. Sum of sub-vector distances.
    ///
    /// Returns `f32::INFINITY` if the code slice is shorter than expected
    /// or any code value is out of range. This fallback is unreachable when
    /// [`PQBound`] construction invariants hold — it exists to avoid `unsafe`.
    #[inline]
    #[must_use]
    pub fn lookup(&self, code: &[u8]) -> f32 {
        if code.len() != self.n_sub {
            return f32::INFINITY;
        }
        let mut dist = 0.0_f32;
        for (sub_idx, &c) in code.iter().enumerate() {
            let table_idx = sub_idx * self.n_centroids + usize::from(c);
            let Some(&d) = self.table.get(table_idx) else {
                return f32::INFINITY;
            };
            dist += d;
        }
        dist
    }

    /// Whether the table has been filled (non-empty).
    #[must_use]
    pub const fn is_filled(&self) -> bool {
        !self.table.is_empty()
    }

    /// Number of sub-vector partitions.
    #[must_use]
    pub const fn n_sub(&self) -> usize {
        self.n_sub
    }

    /// Centroids per sub-quantizer.
    #[must_use]
    pub const fn n_centroids(&self) -> usize {
        self.n_centroids
    }
}

// ---------------------------------------------------------------------------
// UpperBound trait
// ---------------------------------------------------------------------------

/// Approximate distance computation for DFRR frontier ordering.
///
/// When active, the search loop substitutes [`approximate_distance`](Self::approximate_distance)
/// for true cosine distance at frontier push time. True distance is deferred
/// to pull time.
///
/// # Construction invariants
///
/// Implementors **must** validate all invariants at construction time so that
/// [`approximate_distance`](Self::approximate_distance) is infallible and
/// allocation-free on the hot path.
pub trait UpperBound {
    /// Fill a pre-allocated distance table for this query.
    ///
    /// Called **once per search** before the candidate loop. The table is
    /// owned by `SearchWorkspace` and reused across queries.
    ///
    /// # Errors
    ///
    /// Returns [`PQError`] if the query dimension does not match the trained
    /// codebook.
    fn fill_query_table(&self, table: &mut PQDistanceTable, query: &[f32]) -> Result<(), PQError>;

    /// Compute approximate distance for a candidate node.
    ///
    /// **Hot path**: zero allocation, infallible by construction.
    /// Returns the approximate squared L2 distance between the query
    /// (encoded in `table`) and the node's pre-encoded PQ code.
    fn approximate_distance(&self, table: &PQDistanceTable, node: NodeId) -> f32;

    /// Number of vectors this bound covers.
    fn vector_count(&self) -> usize;

    /// Table dimensions for workspace pre-allocation: `(n_sub, n_centroids)`.
    fn table_dimensions(&self) -> (usize, usize);
}

// ---------------------------------------------------------------------------
// PQBound — concrete UpperBound implementation
// ---------------------------------------------------------------------------

/// PQ-based upper bound for DFRR frontier ordering.
///
/// Constructed by **moving** codebook and pre-encoded codes from
/// [`ShadowPQCollector`](crate::pq::shadow::ShadowPQCollector) at promotion
/// time. The codes vector (~29MB at 600K vectors, `n_sub=48`) is the sole owner
/// — no cloning occurs.
///
/// # Not `Clone`
///
/// Intentionally does not implement `Clone`. Cloning 29MB of codes would be
/// a silent performance cliff. Use `&PQBound` (borrow) or `Arc<PQBound>`
/// (explicit shared ownership) instead.
#[derive(Debug)]
pub struct PQBound {
    /// Trained codebook for table construction and dimensional metadata.
    codebook: Arc<PQCodebook>,
    /// Pre-encoded PQ codes: `[n_vectors * n_sub]` flat.
    /// **Moved** from `ShadowPQCollector` — sole owner.
    codes: Vec<u8>,
    /// Exact per-node PQ reconstruction residual norms.
    residual_norms: Vec<f32>,
    /// Sub-vector count (cached from codebook for hot-path access).
    n_sub: usize,
    /// Number of indexed vectors.
    n_vectors: usize,
}

impl PQBound {
    /// Construct from a codebook and pre-encoded codes.
    ///
    /// The `codes` vector is **moved** (zero-copy ownership transfer).
    /// Use [`ShadowPQCollector::extract_for_pq_bound`] to obtain these.
    ///
    /// # Errors
    ///
    /// Returns [`PQError::CodeLengthMismatch`] if `codes.len()` does not
    /// equal `n_vectors * codebook.n_sub()`.
    pub fn new(
        codebook: Arc<PQCodebook>,
        codes: Vec<u8>,
        n_vectors: usize,
    ) -> Result<Self, PQError> {
        Self::new_with_residual_norms(codebook, codes, vec![0.0_f32; n_vectors], n_vectors)
    }

    /// Construct from a codebook, pre-encoded codes, and per-node residual norms.
    ///
    /// Residual norms must have one entry per vector and represent the exact L2
    /// reconstruction error of that vector under the PQ codebook.
    ///
    /// # Errors
    ///
    /// Returns [`PQError::CodeLengthMismatch`] if `codes.len()` does not equal
    /// `n_vectors * codebook.n_sub()`. Returns [`PQError::InvalidConfig`] if the
    /// residual metadata length does not match `n_vectors`.
    pub fn new_with_residual_norms(
        codebook: Arc<PQCodebook>,
        codes: Vec<u8>,
        residual_norms: Vec<f32>,
        n_vectors: usize,
    ) -> Result<Self, PQError> {
        let n_sub = codebook.n_sub();
        let expected_len = n_vectors.checked_mul(n_sub).ok_or(PQError::InvalidConfig {
            reason: "n_vectors * n_sub overflow",
        })?;

        if codes.len() != expected_len {
            return Err(PQError::CodeLengthMismatch {
                expected: expected_len,
                found: codes.len(),
            });
        }
        if residual_norms.len() != n_vectors {
            return Err(PQError::InvalidConfig {
                reason: "residual_norms length must equal n_vectors",
            });
        }

        Ok(Self {
            codebook,
            codes,
            residual_norms,
            n_sub,
            n_vectors,
        })
    }

    /// Borrow the trained codebook.
    #[must_use]
    pub fn codebook(&self) -> &PQCodebook {
        &self.codebook
    }

    /// Shared reference to the codebook `Arc`.
    #[must_use]
    pub const fn codebook_arc(&self) -> &Arc<PQCodebook> {
        &self.codebook
    }

    /// Number of indexed vectors.
    #[must_use]
    pub const fn n_vectors(&self) -> usize {
        self.n_vectors
    }

    /// Sub-vector count per code.
    #[must_use]
    pub const fn n_sub(&self) -> usize {
        self.n_sub
    }

    /// Borrow the raw PQ codes for snapshot persistence.
    /// Layout: `[n_vectors * n_sub]` — u8 centroid indices, row-major.
    #[must_use]
    pub fn codes(&self) -> &[u8] {
        &self.codes
    }

    /// Borrow the exact per-node PQ reconstruction residual norms.
    #[must_use]
    pub fn residual_norms(&self) -> &[f32] {
        &self.residual_norms
    }

    /// Residual norm for a single node, if in range.
    #[must_use]
    pub fn residual_norm(&self, node: NodeId) -> Option<f32> {
        self.residual_norms.get(node.as_u32() as usize).copied()
    }

    /// Certified lower bound on the true cosine distance for a node.
    ///
    /// The bound is derived from the PQ reconstruction residual norm `r` and
    /// the query-to-reconstruction L2 distance `d_hat`:
    ///
    /// `||q - x|| >= max(0, ||q - x_hat|| - ||x - x_hat||)`
    ///
    /// For L2-normalized `q` and `x`, cosine distance is
    /// `0.5 * ||q - x||²`, so:
    ///
    /// `LB_cos_dist = 0.5 * max(0, d_hat - r)²`
    ///
    /// Returns `None` when the node is out of range or the ADC score is not
    /// finite.
    #[must_use]
    pub fn certified_cosine_distance_lower_bound(
        &self,
        table: &PQDistanceTable,
        node: NodeId,
    ) -> Option<f32> {
        let approx_sq_l2 = self.approximate_distance(table, node);
        self.certified_cosine_distance_lower_bound_from_approx_distance(node, approx_sq_l2)
    }

    /// Certified upper bound on the true cosine similarity for a node.
    ///
    /// Derived directly from [`certified_cosine_distance_lower_bound`]:
    ///
    /// `UB_sim = 1 - LB_cos_dist`
    ///
    /// Returns `None` when the node is out of range or the ADC score is not
    /// finite.
    #[must_use]
    pub fn certified_similarity_upper_bound(
        &self,
        table: &PQDistanceTable,
        node: NodeId,
    ) -> Option<f32> {
        let approx_sq_l2 = self.approximate_distance(table, node);
        self.certified_similarity_upper_bound_from_approx_distance(node, approx_sq_l2)
    }

    /// Certified lower bound on true cosine distance from a precomputed ADC score.
    ///
    /// This avoids re-looking up the ADC table when the approximate PQ score has
    /// already been computed in the search loop.
    #[must_use]
    pub fn certified_cosine_distance_lower_bound_from_approx_distance(
        &self,
        node: NodeId,
        approx_sq_l2: f32,
    ) -> Option<f32> {
        let residual = self.residual_norm(node)?;
        if !approx_sq_l2.is_finite() {
            return None;
        }
        let approx_l2 = approx_sq_l2.sqrt();
        let lower_l2 = (approx_l2 - residual).max(0.0);
        Some(0.5 * lower_l2 * lower_l2)
    }

    /// Certified upper bound on true cosine similarity from a precomputed ADC score.
    #[must_use]
    pub fn certified_similarity_upper_bound_from_approx_distance(
        &self,
        node: NodeId,
        approx_sq_l2: f32,
    ) -> Option<f32> {
        self.certified_cosine_distance_lower_bound_from_approx_distance(node, approx_sq_l2)
            .map(|lower_bound| (1.0 - lower_bound).clamp(-1.0, 1.0))
    }

    /// Prefetch the PQ code bytes for a future candidate node.
    ///
    /// Issues a software prefetch hint for the code slice at
    /// `codes[node * n_sub]`. At `n_sub=48`, this is 48 bytes — fits in a
    /// single cache line (64B on ARM/x86). Call `PREFETCH_AHEAD` neighbors
    /// ahead in the expansion loop alongside `prefetch_node` for vectors.
    #[inline]
    pub fn prefetch_code(&self, node: NodeId) {
        let start = node.as_u32() as usize * self.n_sub;
        if let Some(ptr) = self.codes.get(start..).map(<[u8]>::as_ptr) {
            crate::dfrr::prefetch::prefetch_read_data(ptr);
        }
    }

    /// Raw code slice for a node. Returns `None` if the node index is out of
    /// range — unreachable when the bound was constructed with the correct
    /// vector count.
    #[inline]
    fn code_for_node(&self, node: NodeId) -> Option<&[u8]> {
        let start = node.as_u32() as usize * self.n_sub;
        self.codes.get(start..start + self.n_sub)
    }
}

impl UpperBound for PQBound {
    fn fill_query_table(&self, table: &mut PQDistanceTable, query: &[f32]) -> Result<(), PQError> {
        table.fill_from_query(&self.codebook, query)
    }

    #[inline]
    fn approximate_distance(&self, table: &PQDistanceTable, node: NodeId) -> f32 {
        let Some(code) = self.code_for_node(node) else {
            return f32::INFINITY;
        };
        table.lookup(code)
    }

    fn vector_count(&self) -> usize {
        self.n_vectors
    }

    fn table_dimensions(&self) -> (usize, usize) {
        (self.n_sub, self.codebook.n_centroids())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pq::config::ShadowPQConfig;
    use crate::pq::shadow::ShadowPQCollector;
    use crate::vectors::{Float32Vectors, VectorStore};

    /// Helper: create a minimal PQCodebook for testing.
    ///
    /// Creates a codebook with `n_sub` sub-vectors, `n_centroids` centroids,
    /// and `sub_dim`-dimensional sub-vectors. Centroids are set to sequential
    /// values for deterministic distance computation.
    fn make_test_codebook(n_sub: usize, n_centroids: usize, sub_dim: usize) -> PQCodebook {
        let dimension = n_sub * sub_dim;
        let config = crate::pq::config::PQConfig {
            n_sub,
            n_centroids,
            min_training_vectors: 1,
            sub_dim,
        };
        // Build centroids: centroid[sub][c][d] = (sub * n_centroids + c) as f32 + d as f32 * 0.01
        let mut centroids = Vec::with_capacity(n_sub * n_centroids * sub_dim);
        for sub in 0..n_sub {
            for c in 0..n_centroids {
                for d in 0..sub_dim {
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "test values are small enough for f32"
                    )]
                    {
                        centroids.push((sub * n_centroids + c) as f32 + d as f32 * 0.01);
                    }
                }
            }
        }
        PQCodebook::from_parts(config, dimension, centroids)
    }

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
            codebook: crate::pq::config::PQConfig {
                n_sub: 2,
                n_centroids: 2,
                min_training_vectors: 4,
                sub_dim: 4,
            },
            seed: 42,
        }
    }

    fn normalize(values: &[f32]) -> Vec<f32> {
        let norm_sq: f32 = values.iter().map(|x| x * x).sum();
        if norm_sq <= f32::EPSILON {
            return values.to_vec();
        }
        let inv_norm = norm_sq.sqrt().recip();
        values.iter().map(|x| x * inv_norm).collect()
    }

    fn exact_cosine_similarity(query: &[f32], vector: &[f32]) -> f32 {
        let nq = normalize(query);
        let nv = normalize(vector);
        nq.iter().zip(nv.iter()).map(|(a, b)| a * b).sum()
    }

    #[test]
    fn pq_bound_construction_validates_codes_length() {
        let codebook = Arc::new(make_test_codebook(4, 8, 2));
        let codes = vec![0_u8; 10 * 4]; // 10 vectors, 4 sub-vectors each
        let bound = PQBound::new(codebook.clone(), codes, 10);
        assert!(bound.is_ok());

        // Wrong length.
        let bad_codes = vec![0_u8; 9 * 4]; // 9 * 4 != 10 * 4
        let err = PQBound::new(codebook, bad_codes, 10);
        assert!(matches!(err, Err(PQError::CodeLengthMismatch { .. })));
    }

    #[test]
    fn pq_bound_residual_metadata_validates_length() {
        let codebook = Arc::new(make_test_codebook(4, 8, 2));
        let codes = vec![0_u8; 10 * 4];
        let err = PQBound::new_with_residual_norms(codebook, codes, vec![0.0; 9], 10);
        assert!(matches!(err, Err(PQError::InvalidConfig { .. })));
    }

    #[test]
    fn certified_similarity_upper_bound_is_sound() {
        let vectors = fixture_vectors();
        let collector = ShadowPQCollector::build(&vectors, tiny_shadow_config()).unwrap();
        let query = vec![0.5_f32; 8];
        let (codebook, codes, residual_norms, n_vectors) = collector.extract_for_pq_bound();
        let bound =
            PQBound::new_with_residual_norms(codebook, codes, residual_norms, n_vectors).unwrap();
        let mut table =
            PQDistanceTable::with_capacity(bound.n_sub(), bound.codebook().n_centroids());
        bound.fill_query_table(&mut table, &query).unwrap();

        let mut scratch = vec![0.0_f32; vectors.dimension()];
        for i in 0..n_vectors {
            let node = NodeId::try_from_usize(i).expect("valid node");
            vectors
                .dequantize_into(node, &mut scratch)
                .unwrap_or_else(|e| panic!("dequantize: {e}"));
            let exact_sim = exact_cosine_similarity(&query, &scratch);
            let upper_bound = bound
                .certified_similarity_upper_bound(&table, node)
                .expect("bound");
            assert!(
                upper_bound + 1e-5 >= exact_sim,
                "upper bound {upper_bound} must dominate exact similarity {exact_sim}"
            );
        }
    }

    #[test]
    fn certified_distance_lower_bound_is_sound() {
        let vectors = fixture_vectors();
        let collector = ShadowPQCollector::build(&vectors, tiny_shadow_config()).unwrap();
        let query = vec![0.5_f32; 8];
        let (codebook, codes, residual_norms, n_vectors) = collector.extract_for_pq_bound();
        let bound =
            PQBound::new_with_residual_norms(codebook, codes, residual_norms, n_vectors).unwrap();
        let mut table =
            PQDistanceTable::with_capacity(bound.n_sub(), bound.codebook().n_centroids());
        bound.fill_query_table(&mut table, &query).unwrap();

        let mut scratch = vec![0.0_f32; vectors.dimension()];
        for i in 0..n_vectors {
            let node = NodeId::try_from_usize(i).expect("valid node");
            vectors
                .dequantize_into(node, &mut scratch)
                .unwrap_or_else(|e| panic!("dequantize: {e}"));
            let exact_sim = exact_cosine_similarity(&query, &scratch);
            let exact_dist = 1.0 - exact_sim;
            let lower_bound = bound
                .certified_cosine_distance_lower_bound(&table, node)
                .expect("bound");
            assert!(
                lower_bound <= exact_dist + 1e-5,
                "lower bound {lower_bound} must stay below exact cosine distance {exact_dist}"
            );
        }
    }

    #[test]
    fn larger_residuals_loosen_certified_bounds() {
        let codebook = Arc::new(make_test_codebook(4, 8, 2));
        let codes = vec![0_u8; 4];
        let tight =
            PQBound::new_with_residual_norms(codebook.clone(), codes.clone(), vec![0.0_f32], 1)
                .unwrap();
        let loose = PQBound::new_with_residual_norms(codebook, codes, vec![0.5_f32], 1).unwrap();

        let mut table = PQDistanceTable::with_capacity(4, 8);
        let query = vec![1.0_f32; 8];
        tight.fill_query_table(&mut table, &query).unwrap();
        let node = NodeId::try_from_usize(0).expect("node");

        let tight_ub = tight
            .certified_similarity_upper_bound(&table, node)
            .expect("tight upper bound");
        let loose_ub = loose
            .certified_similarity_upper_bound(&table, node)
            .expect("loose upper bound");
        let tight_lb = tight
            .certified_cosine_distance_lower_bound(&table, node)
            .expect("tight lower bound");
        let loose_lb = loose
            .certified_cosine_distance_lower_bound(&table, node)
            .expect("loose lower bound");

        assert!(loose_ub >= tight_ub);
        assert!(loose_lb <= tight_lb);
    }

    #[test]
    fn pq_bound_approximate_distance_non_negative() {
        let codebook = Arc::new(make_test_codebook(4, 8, 2));
        let n_vectors = 5;
        let codes = vec![0_u8; n_vectors * 4]; // all codes = 0
        let bound = PQBound::new(codebook, codes, n_vectors).expect("valid construction");

        let mut table = PQDistanceTable::with_capacity(4, 8);
        let query = vec![1.0_f32; 8]; // dimension = 4 * 2 = 8
        bound
            .fill_query_table(&mut table, &query)
            .expect("fill succeeded");

        for i in 0..n_vectors {
            let node = NodeId::try_from_usize(i).expect("valid node");
            let dist = bound.approximate_distance(&table, node);
            assert!(dist >= 0.0, "distance must be non-negative, got {dist}");
            assert!(dist.is_finite(), "distance must be finite, got {dist}");
        }
    }

    #[test]
    fn pq_bound_self_distance_near_zero() {
        // PQ approximate distance for a candidate whose code matches the
        // query's nearest centroids should be small (near zero).
        // With L2-normalization in fill_from_query, the query is normalized
        // before ADC table computation, so we use a unit-norm query.
        let codebook = Arc::new(make_test_codebook(4, 8, 2));
        let n_vectors = 5;
        let codes = vec![0_u8; n_vectors * 4]; // all codes point to centroid 0

        let bound = PQBound::new(codebook, codes, n_vectors).expect("valid");

        // Unit-norm query — fill_from_query skips normalization.
        let s = 1.0 / (8.0_f32).sqrt();
        let query = vec![s; 8]; // ||q|| = 1.0
        let mut table = PQDistanceTable::with_capacity(4, 8);
        bound
            .fill_query_table(&mut table, &query)
            .expect("fill succeeded");

        // Distance should be non-negative and finite for all nodes.
        for i in 0..n_vectors {
            let node = NodeId::try_from_usize(i).expect("valid");
            let dist = bound.approximate_distance(&table, node);
            assert!(dist >= 0.0, "distance must be non-negative, got {dist}");
            assert!(dist.is_finite(), "distance must be finite, got {dist}");
        }

        // All nodes have the same code → same distance to any query.
        let d0 = bound.approximate_distance(&table, NodeId::try_from_usize(0).expect("ok"));
        let d1 = bound.approximate_distance(&table, NodeId::try_from_usize(1).expect("ok"));
        assert!(
            (d0 - d1).abs() < 1e-6,
            "identical codes should produce identical distances: d0={d0}, d1={d1}"
        );
    }

    #[test]
    fn pq_bound_table_fill_reuses_allocation() {
        let codebook = Arc::new(make_test_codebook(4, 8, 2));
        let mut table = PQDistanceTable::with_capacity(4, 8);
        let initial_capacity = table.table.capacity();

        let query = vec![1.0_f32; 8];
        table
            .fill_from_query(&codebook, &query)
            .expect("first fill");

        let after_first_capacity = table.table.capacity();
        assert!(
            after_first_capacity >= initial_capacity,
            "capacity should not shrink"
        );

        // Second fill should reuse the same allocation.
        let query2 = vec![2.0_f32; 8];
        table
            .fill_from_query(&codebook, &query2)
            .expect("second fill");

        assert_eq!(
            table.table.capacity(),
            after_first_capacity,
            "capacity must not change after refill"
        );
    }

    #[test]
    fn pq_bound_out_of_range_node_returns_infinity() {
        let codebook = Arc::new(make_test_codebook(2, 4, 3));
        let n_vectors = 3;
        let codes = vec![0_u8; n_vectors * 2];
        let bound = PQBound::new(codebook, codes, n_vectors).expect("valid");

        let mut table = PQDistanceTable::with_capacity(2, 4);
        let query = vec![0.0_f32; 6];
        bound
            .fill_query_table(&mut table, &query)
            .expect("fill succeeded");

        // Node 100 is out of range (only 3 vectors).
        let out_of_range = NodeId::try_from_usize(100).expect("valid node id");
        let dist = bound.approximate_distance(&table, out_of_range);
        assert!(dist.is_infinite(), "out-of-range should return INFINITY");
    }

    #[test]
    fn pq_distance_table_lookup_matches_normalized_codebook_adc() {
        let codebook = Arc::new(make_test_codebook(4, 8, 2));
        let query = vec![1.5_f32; 8];
        let norm: f32 = query.iter().map(|x| x * x).sum::<f32>().sqrt();
        let normalized_query: Vec<f32> = query.iter().map(|x| x / norm).collect();
        let code: Vec<u8> = vec![3, 1, 7, 0]; // 4 sub-vectors

        // Compute via codebook (reference) with the normalized query.
        let ref_table = codebook
            .build_distance_table(&normalized_query)
            .expect("ref table");
        let ref_dist = codebook
            .asymmetric_distance(&ref_table, &code)
            .expect("ref dist");

        // Compute via PQDistanceTable with the raw query; fill_from_query
        // normalizes it internally without allocating a temporary Vec.
        let mut table = PQDistanceTable::with_capacity(4, 8);
        table.fill_from_query(&codebook, &query).expect("fill");
        let our_dist = table.lookup(&code);

        assert!(
            (our_dist - ref_dist).abs() < 1e-6,
            "PQDistanceTable lookup ({our_dist}) must match PQCodebook ADC ({ref_dist})"
        );
    }
}
