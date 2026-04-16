//! Landmark-based triangle inequality bounds for DFRR search.
//!
//! A small set of reference vectors (landmarks) with precomputed distances to
//! every indexed node. At query time, the triangle inequality gives a
//! **mathematically sound lower bound** on the true distance between the query
//! and any candidate:
//!
//! ```text
//! LB(q, v) = max_j |d(v, L_j) - d(q, L_j)|  ≤  d(q, v)
//! ```
//!
//! If `LB > best_true`, the candidate is **provably** worse than the current
//! top-k and can be skipped without computing the true distance. This
//! complements PQ UB (approximate) with an exact pruning signal.
//!
//! # Persistence
//!
//! Landmark data is persisted as a companion binary file (`landmarks.bin`) in
//! the snapshot directory, following the same pattern as `binary_vectors.bin`.
//! CRC32 integrity is validated on restore.
//!
//! # Memory
//!
//! At 600K vectors × 20 landmarks: ~48MB for distances + ~80KB for vectors.
//! Single contiguous `Vec<f32>` — no fragmentation, no per-node allocations.

use crate::errors::SearchError;
use crate::types::NodeId;
use crate::vectors::VectorStore;
use serde::{Deserialize, Serialize};
// LandmarkConfig uses both derives; LandmarkIndex uses from_bytes (not serde).

/// File name for persisted landmark distances in the snapshot directory.
pub const LANDMARKS_FILE_NAME: &str = "landmarks.bin";

/// Convert a cosine-distance threshold to angular space for landmark comparison.
///
/// Call once per pull batch (when `admission_threshold` changes), then pass the
/// cached result to [`LandmarkIndex::is_provably_worse`] per candidate.
///
/// `cosine_threshold = 1 - cos(θ)` → `angular_threshold = arccos(1 - cosine_threshold)`
#[inline]
#[must_use]
pub fn cosine_to_angular_threshold(cosine_threshold: f32) -> f32 {
    (1.0 - cosine_threshold).clamp(-1.0, 1.0).acos()
}

/// Angular distance from precomputed norms and dot product.
///
/// Uses `arccos(cosine_similarity)` which IS a proper metric satisfying the
/// triangle inequality. This is essential for landmark lower bounds to be sound.
///
/// Returns `π/2` for zero-norm vectors (maximum orthogonal distance).
#[inline]
fn angular_dist_from_norms(a_norm_sq: f32, b_norm_sq: f32, dot: f32) -> f32 {
    let denom = (a_norm_sq * b_norm_sq).sqrt();
    if denom <= f32::EPSILON {
        return std::f32::consts::FRAC_PI_2;
    }
    let cosine_sim = (dot / denom).clamp(-1.0, 1.0);
    cosine_sim.acos()
}

// ---------------------------------------------------------------------------
// LandmarkConfig
// ---------------------------------------------------------------------------

/// Configuration for landmark-based lower bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LandmarkConfig {
    /// Whether landmark bounds are enabled.
    pub enabled: bool,
    /// Number of landmarks to select (default: 20).
    pub n_landmarks: usize,
}

impl Default for LandmarkConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            n_landmarks: 20,
        }
    }
}

// ---------------------------------------------------------------------------
// LandmarkIndex
// ---------------------------------------------------------------------------

/// Precomputed landmark distances for triangle inequality lower bounds.
///
/// At index time, computes `d(node_i, landmark_j)` for all N × k landmarks.
/// At query time, computes `d(query, landmark_j)` once per query, then uses
/// the triangle inequality `|d(v,L) - d(q,L)| ≤ d(q,v)` as a lower bound
/// per candidate.
///
/// # Layout
///
/// - `distances`: flat `[n_vectors × n_landmarks]` row-major. Node `i`'s
///   landmark distances start at `i * n_landmarks`.
/// - `landmark_vectors`: flat `[n_landmarks × dimension]` row-major.
///
/// # Not `Clone`
///
/// The distances vector can be ~48MB. Explicit `Arc` for shared access.
#[derive(Debug)]
pub struct LandmarkIndex {
    /// Precomputed `d(node_i, landmark_j)`: `[n_vectors * n_landmarks]` flat.
    distances: Vec<f32>,
    /// Landmark reference vectors: `[n_landmarks * dimension]` flat.
    landmark_vectors: Vec<f32>,
    /// Number of landmarks.
    n_landmarks: usize,
    /// Number of indexed vectors.
    n_vectors: usize,
    /// Vector dimensionality.
    dimension: usize,
}

/// Per-query precomputed landmark distances: `d(query, landmark_j)`.
///
/// Built once per query via [`LandmarkIndex::query_distances`]. Used by
/// [`LandmarkIndex::lower_bound`] for O(k) per-candidate lookups.
#[derive(Debug)]
pub struct QueryLandmarkDistances {
    /// `d(query, landmark_j)` for each landmark.
    distances: Vec<f32>,
}

impl LandmarkIndex {
    /// Build a landmark index from a vector store.
    ///
    /// Selects `n_landmarks` reference vectors using a greedy farthest-point
    /// sampling strategy (maximizes minimum distance between landmarks for
    /// good spatial coverage). Then computes distances from every node to
    /// each landmark.
    ///
    /// # Errors
    ///
    /// Returns `SearchError` if vector access fails.
    pub fn build(vectors: &impl VectorStore, config: LandmarkConfig) -> Result<Self, SearchError> {
        let n_vectors = vectors.len();
        let dimension = vectors.dimension();
        let n_landmarks = config.n_landmarks.min(n_vectors);

        if n_landmarks == 0 || n_vectors == 0 {
            return Ok(Self {
                distances: Vec::new(),
                landmark_vectors: Vec::new(),
                n_landmarks: 0,
                n_vectors,
                dimension,
            });
        }

        // Select landmarks via farthest-point sampling.
        let landmark_ids = select_landmarks_farthest_point(vectors, n_landmarks)?;

        // Store landmark vectors.
        let mut landmark_vectors = vec![0.0_f32; n_landmarks * dimension];
        let mut scratch = vec![0.0_f32; dimension];
        for (l_idx, &l_node) in landmark_ids.iter().enumerate() {
            vectors.dequantize_into(l_node, &mut scratch).map_err(|e| {
                SearchError::CapacityOverflow {
                    context: "landmark vector dequantize",
                    value: e.to_string().len(),
                }
            })?;
            let dst = landmark_vectors
                .get_mut(l_idx * dimension..(l_idx + 1) * dimension)
                .ok_or(SearchError::CapacityOverflow {
                    context: "landmark vector buffer",
                    value: l_idx,
                })?;
            dst.copy_from_slice(&scratch);
        }

        // Compute d(node_i, landmark_j) for all nodes.
        let mut distances = vec![0.0_f32; n_vectors * n_landmarks];
        let mut node_scratch = vec![0.0_f32; dimension];

        for i in 0..n_vectors {
            let node = NodeId::try_from_usize(i).map_err(|_| SearchError::CapacityOverflow {
                context: "landmark node id",
                value: i,
            })?;
            vectors
                .dequantize_into(node, &mut node_scratch)
                .map_err(|e| SearchError::CapacityOverflow {
                    context: "landmark distance computation",
                    value: e.to_string().len(),
                })?;

            let node_norm_sq: f32 = node_scratch.iter().map(|x| x * x).sum();

            for (l_idx, landmark_vec) in landmark_vectors.chunks_exact(dimension).enumerate() {
                let landmark_norm_sq: f32 = landmark_vec.iter().map(|x| x * x).sum();
                let dot: f32 = node_scratch
                    .iter()
                    .zip(landmark_vec.iter())
                    .map(|(a, b)| a * b)
                    .sum();

                let dist = angular_dist_from_norms(node_norm_sq, landmark_norm_sq, dot);
                let idx = i * n_landmarks + l_idx;
                if let Some(slot) = distances.get_mut(idx) {
                    *slot = dist;
                }
            }
        }

        Ok(Self {
            distances,
            landmark_vectors,
            n_landmarks,
            n_vectors,
            dimension,
        })
    }

    /// Compute `d(query, landmark_j)` for all landmarks. Called once per query.
    #[must_use]
    pub fn query_distances(&self, query: &[f32]) -> QueryLandmarkDistances {
        let query_norm_sq: f32 = query.iter().map(|x| x * x).sum();
        let mut dists = Vec::with_capacity(self.n_landmarks);

        for landmark_vec in self.landmark_vectors.chunks_exact(self.dimension) {
            let landmark_norm_sq: f32 = landmark_vec.iter().map(|x| x * x).sum();
            let dot: f32 = query
                .iter()
                .zip(landmark_vec.iter())
                .map(|(a, b)| a * b)
                .sum();
            dists.push(angular_dist_from_norms(
                query_norm_sq,
                landmark_norm_sq,
                dot,
            ));
        }

        QueryLandmarkDistances { distances: dists }
    }

    /// Compute the triangle inequality lower bound for a candidate.
    ///
    /// `LB = max_j |d(node, L_j) - d(query, L_j)|`
    ///
    /// Returns `0.0` if the node is out of range or no landmarks exist.
    /// This is a **sound** lower bound: `LB ≤ d(query, node)`.
    #[inline]
    #[must_use]
    pub fn lower_bound(&self, node: NodeId, query_dists: &QueryLandmarkDistances) -> f32 {
        if self.n_landmarks == 0 {
            return 0.0;
        }

        let node_idx = node.as_u32() as usize;
        let start = node_idx * self.n_landmarks;
        let Some(node_dists) = self.distances.get(start..start + self.n_landmarks) else {
            return 0.0;
        };

        let mut max_lb = 0.0_f32;
        for (nd, qd) in node_dists.iter().zip(query_dists.distances.iter()) {
            let lb = (nd - qd).abs();
            if lb > max_lb {
                max_lb = lb;
            }
        }
        max_lb
    }

    /// Compute the triangle inequality lower bound for an arbitrary vector.
    ///
    /// Useful for cluster-level routing where centroids are not part of the
    /// indexed node set but should still be ranked against the query using the
    /// same landmark geometry.
    #[must_use]
    pub fn lower_bound_for_vector(
        &self,
        vector: &[f32],
        query_dists: &QueryLandmarkDistances,
    ) -> f32 {
        if self.n_landmarks == 0 || vector.len() != self.dimension {
            return 0.0;
        }

        let vector_norm_sq: f32 = vector.iter().map(|x| x * x).sum();
        let mut max_lb = 0.0_f32;
        for (landmark_vec, qd) in self
            .landmark_vectors
            .chunks_exact(self.dimension)
            .zip(query_dists.distances.iter())
        {
            let landmark_norm_sq: f32 = landmark_vec.iter().map(|x| x * x).sum();
            let dot: f32 = vector
                .iter()
                .zip(landmark_vec.iter())
                .map(|(a, b)| a * b)
                .sum();
            let vector_dist = angular_dist_from_norms(vector_norm_sq, landmark_norm_sq, dot);
            let lb = (vector_dist - qd).abs();
            if lb > max_lb {
                max_lb = lb;
            }
        }
        max_lb
    }

    /// Check whether a candidate is provably worse than a cached angular threshold.
    ///
    /// The `angular_threshold` should be pre-computed from the cosine-distance
    /// admission threshold via [`cosine_to_angular_threshold`] — cached once per
    /// pull batch, not recomputed per candidate.
    ///
    /// Returns `true` if the candidate is provably worse (can be skipped).
    #[inline]
    #[must_use]
    pub fn is_provably_worse(
        &self,
        node: NodeId,
        query_dists: &QueryLandmarkDistances,
        angular_threshold: f32,
    ) -> bool {
        self.lower_bound(node, query_dists) > angular_threshold
    }

    /// Number of landmarks.
    #[must_use]
    pub const fn n_landmarks(&self) -> usize {
        self.n_landmarks
    }

    /// Number of indexed vectors.
    #[must_use]
    pub const fn n_vectors(&self) -> usize {
        self.n_vectors
    }

    /// Whether the index is empty (no landmarks or no vectors).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.n_landmarks == 0 || self.n_vectors == 0
    }

    /// Serialize distances as LE f32 bytes for snapshot persistence.
    #[must_use]
    pub fn distances_to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(self.distances.len() * size_of::<f32>());
        for &d in &self.distances {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf
    }

    /// Serialize landmark vectors as LE f32 bytes for snapshot persistence.
    #[must_use]
    pub fn landmark_vectors_to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(self.landmark_vectors.len() * size_of::<f32>());
        for &v in &self.landmark_vectors {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf
    }

    /// Construct from persisted raw bytes + metadata.
    ///
    /// # Errors
    ///
    /// Returns error if byte length doesn't match expected dimensions.
    pub fn from_bytes(
        bytes: &[u8],
        landmark_vectors: Vec<f32>,
        n_landmarks: usize,
        n_vectors: usize,
        dimension: usize,
    ) -> Result<Self, SearchError> {
        let expected = n_vectors * n_landmarks * size_of::<f32>();
        if bytes.len() != expected {
            return Err(SearchError::CapacityOverflow {
                context: "landmark distances byte length mismatch",
                value: bytes.len(),
            });
        }
        let expected_vec_len = n_landmarks * dimension;
        if landmark_vectors.len() != expected_vec_len {
            return Err(SearchError::CapacityOverflow {
                context: "landmark vectors length mismatch",
                value: landmark_vectors.len(),
            });
        }

        let mut distances = vec![0.0_f32; n_vectors * n_landmarks];
        for (i, chunk) in bytes.chunks_exact(4).enumerate() {
            let arr: [u8; 4] = chunk
                .try_into()
                .map_err(|_| SearchError::CapacityOverflow {
                    context: "landmark distance byte conversion",
                    value: i,
                })?;
            if let Some(slot) = distances.get_mut(i) {
                *slot = f32::from_le_bytes(arr);
            }
        }

        Ok(Self {
            distances,
            landmark_vectors,
            n_landmarks,
            n_vectors,
            dimension,
        })
    }
}

// ---------------------------------------------------------------------------
// Landmark selection: farthest-point sampling
// ---------------------------------------------------------------------------

/// Select landmarks via greedy farthest-point sampling.
///
/// Starts from node 0, then iteratively picks the node farthest from all
/// existing landmarks. This maximizes spatial coverage.
fn select_landmarks_farthest_point(
    vectors: &impl VectorStore,
    k: usize,
) -> Result<Vec<NodeId>, SearchError> {
    let n = vectors.len();
    if k == 0 || n == 0 {
        return Ok(Vec::new());
    }

    let dim = vectors.dimension();
    let mut selected = Vec::with_capacity(k);
    let mut min_dist_to_landmark = vec![f32::INFINITY; n];
    let mut scratch_a = vec![0.0_f32; dim];
    let mut scratch_b = vec![0.0_f32; dim];

    // Start with node 0.
    let first = NodeId::try_from_usize(0).map_err(|_| SearchError::CapacityOverflow {
        context: "landmark first node",
        value: 0,
    })?;
    selected.push(first);

    vectors
        .dequantize_into(first, &mut scratch_a)
        .map_err(|e| SearchError::CapacityOverflow {
            context: "landmark farthest-point init",
            value: e.to_string().len(),
        })?;
    let first_norm_sq: f32 = scratch_a.iter().map(|x| x * x).sum();

    // Update distances from all nodes to node 0.
    for i in 0..n {
        let node = NodeId::try_from_usize(i).map_err(|_| SearchError::CapacityOverflow {
            context: "landmark distance init",
            value: i,
        })?;
        vectors.dequantize_into(node, &mut scratch_b).map_err(|e| {
            SearchError::CapacityOverflow {
                context: "landmark farthest-point scan",
                value: e.to_string().len(),
            }
        })?;

        let node_norm_sq: f32 = scratch_b.iter().map(|x| x * x).sum();
        let dot: f32 = scratch_a
            .iter()
            .zip(scratch_b.iter())
            .map(|(a, b)| a * b)
            .sum();
        let dist = angular_dist_from_norms(first_norm_sq, node_norm_sq, dot);
        if let Some(slot) = min_dist_to_landmark.get_mut(i) {
            *slot = dist;
        }
    }

    // Mark the seed (node 0) ineligible so the argmax cannot re-select it.
    // Its self-distance is 0.0, which ties with duplicates and could cause
    // re-selection on the first greedy iteration.
    if let Some(slot) = min_dist_to_landmark.get_mut(0) {
        *slot = f32::NEG_INFINITY;
    }

    // Greedily pick farthest point k-1 more times.
    for _ in 1..k {
        // Find node with maximum min-distance to existing landmarks.
        let best_idx = min_dist_to_landmark
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map_or(0, |(i, _)| i);

        let best_node =
            NodeId::try_from_usize(best_idx).map_err(|_| SearchError::CapacityOverflow {
                context: "landmark farthest-point select",
                value: best_idx,
            })?;
        selected.push(best_node);

        // Mark the selected index ineligible for future rounds. Duplicate
        // vectors (or k > distinct vectors) would otherwise cause the same
        // index to win again — its min-distance stays 0.0 after an exact-match
        // neighbor is picked, and `max_by` re-selects it on ties.
        // `f32::NEG_INFINITY` is permanently below every valid angular distance
        // (non-negative), and `min(NEG_INFINITY, x)` is always `NEG_INFINITY`
        // so the update loop below cannot un-mark it.
        if let Some(slot) = min_dist_to_landmark.get_mut(best_idx) {
            *slot = f32::NEG_INFINITY;
        }

        // Update min distances: for each node, min(current, d(node, new_landmark)).
        vectors
            .dequantize_into(best_node, &mut scratch_a)
            .map_err(|e| SearchError::CapacityOverflow {
                context: "landmark farthest-point update",
                value: e.to_string().len(),
            })?;
        let new_norm_sq: f32 = scratch_a.iter().map(|x| x * x).sum();

        for i in 0..n {
            let node = NodeId::try_from_usize(i).map_err(|_| SearchError::CapacityOverflow {
                context: "landmark min-dist update",
                value: i,
            })?;
            vectors.dequantize_into(node, &mut scratch_b).map_err(|e| {
                SearchError::CapacityOverflow {
                    context: "landmark farthest-point update scan",
                    value: e.to_string().len(),
                }
            })?;

            let node_norm_sq: f32 = scratch_b.iter().map(|x| x * x).sum();
            let dot: f32 = scratch_a
                .iter()
                .zip(scratch_b.iter())
                .map(|(a, b)| a * b)
                .sum();
            let dist = angular_dist_from_norms(new_norm_sq, node_norm_sq, dot);
            if let Some(slot) = min_dist_to_landmark.get_mut(i) {
                *slot = slot.min(dist);
            }
        }
    }

    Ok(selected)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vectors::Float32Vectors;

    fn make_test_vectors(vecs: &[&[f32]]) -> Float32Vectors {
        let owned: Vec<Vec<f32>> = vecs.iter().map(|v| v.to_vec()).collect();
        Float32Vectors::from_f32(&owned).expect("test vectors")
    }

    #[test]
    fn landmark_lower_bound_is_sound() {
        // LB ≤ true distance for all candidates.
        // Triangle inequality for cosine distance requires L2-normalized vectors
        // (which is the standard for embedding vectors in production).
        let s = 1.0 / 2.0_f32.sqrt();
        let vecs: &[&[f32]] = &[
            &[1.0, 0.0, 0.0], // unit vector
            &[0.0, 1.0, 0.0], // unit vector
            &[s, s, 0.0],     // unit vector (normalized [0.7, 0.7, 0])
            &[0.0, 0.0, 1.0], // unit vector
        ];
        let vectors = make_test_vectors(vecs);
        let config = LandmarkConfig {
            enabled: true,
            n_landmarks: 2,
        };
        let index = LandmarkIndex::build(&vectors, config).expect("build");

        // Query must also be normalized for cosine triangle inequality.
        let q_raw = [0.5_f32, 0.5, 0.0];
        let q_norm = (q_raw[0] * q_raw[0] + q_raw[1] * q_raw[1] + q_raw[2] * q_raw[2]).sqrt();
        let query = [q_raw[0] / q_norm, q_raw[1] / q_norm, q_raw[2] / q_norm];
        let qd = index.query_distances(&query);

        let query_norm_sq: f32 = query.iter().map(|x| x * x).sum();

        for i in 0..vectors.len() {
            let node = NodeId::try_from_usize(i).expect("valid");
            let lb = index.lower_bound(node, &qd);

            // Compute true distance for comparison.
            let mut node_vec = vec![0.0_f32; 3];
            vectors.dequantize_into(node, &mut node_vec).expect("ok");
            let node_norm_sq: f32 = node_vec.iter().map(|x| x * x).sum();
            let dot: f32 = query.iter().zip(node_vec.iter()).map(|(a, b)| a * b).sum();
            let true_dist = angular_dist_from_norms(query_norm_sq, node_norm_sq, dot);

            assert!(
                lb <= true_dist + 1e-5,
                "LB ({lb}) must be ≤ true distance ({true_dist}) for node {i}"
            );
        }
    }

    #[test]
    fn landmark_prunes_distant_candidates() {
        let vecs = [
            [1.0_f32, 0.0].as_slice(),
            [0.99, 0.01].as_slice(), // very close to query direction
            [-1.0, 0.0].as_slice(),  // opposite — should have large LB
        ];
        let vectors = make_test_vectors(&vecs);
        let config = LandmarkConfig {
            enabled: true,
            n_landmarks: 2,
        };
        let index = LandmarkIndex::build(&vectors, config).expect("build");

        let query = [1.0_f32, 0.0];
        let qd = index.query_distances(&query);

        let lb_close = index.lower_bound(NodeId::try_from_usize(1).expect("ok"), &qd);
        let lb_far = index.lower_bound(NodeId::try_from_usize(2).expect("ok"), &qd);

        assert!(
            lb_far > lb_close,
            "opposite node LB ({lb_far}) should be larger than close node LB ({lb_close})"
        );
    }

    #[test]
    fn landmark_vector_lower_bound_distinguishes_centroids() {
        let vecs = [
            [1.0_f32, 0.0].as_slice(),
            [0.95, 0.05].as_slice(),
            [-1.0, 0.0].as_slice(),
        ];
        let vectors = make_test_vectors(&vecs);
        let config = LandmarkConfig {
            enabled: true,
            n_landmarks: 2,
        };
        let index = LandmarkIndex::build(&vectors, config).expect("build");

        let query = [1.0_f32, 0.0];
        let qd = index.query_distances(&query);
        let close_lb = index.lower_bound_for_vector(&[1.0, 0.0], &qd);
        let far_lb = index.lower_bound_for_vector(&[-1.0, 0.0], &qd);

        assert!(
            far_lb > close_lb,
            "far centroid should have a strictly larger landmark lower bound"
        );
    }

    #[test]
    fn empty_landmark_index() {
        let vecs: &[&[f32]] = &[];
        let vectors = make_test_vectors(vecs);
        let config = LandmarkConfig {
            enabled: true,
            n_landmarks: 5,
        };
        let index = LandmarkIndex::build(&vectors, config).expect("build");
        assert!(index.is_empty());
    }

    #[test]
    fn farthest_point_selects_diverse_landmarks() {
        let vecs = [
            [1.0_f32, 0.0, 0.0].as_slice(),
            [0.0, 1.0, 0.0].as_slice(),
            [0.0, 0.0, 1.0].as_slice(),
            [0.5, 0.5, 0.0].as_slice(),
        ];
        let vectors = make_test_vectors(&vecs);
        let config = LandmarkConfig {
            enabled: true,
            n_landmarks: 3,
        };
        let index = LandmarkIndex::build(&vectors, config).expect("build");
        assert_eq!(index.n_landmarks(), 3);
        assert_eq!(index.n_vectors(), 4);
    }

    // Regression: bug_001 — farthest-point argmax must not re-select already-picked
    // indices. When duplicate vectors exist every node that duplicates the seed has
    // min_dist = 0.0; on a tie `max_by` can return any index including the seed
    // itself, producing duplicate entries in `selected`.
    #[test]
    fn bug_001_farthest_point_no_duplicate_landmarks_with_duplicate_corpus() {
        // Corpus: two distinct directions plus two exact copies of the first vector.
        // Selecting k=3 landmarks from 4 nodes where nodes 0, 2, 3 are identical
        // should yield 3 *distinct* NodeIds.
        let v = 1.0_f32 / 2.0_f32.sqrt();
        let vecs: &[&[f32]] = &[
            &[1.0, 0.0], // node 0 — seed
            &[0.0, 1.0], // node 1 — genuinely far
            &[1.0, 0.0], // node 2 — exact duplicate of node 0
            &[1.0, 0.0], // node 3 — exact duplicate of node 0
        ];
        let vectors = make_test_vectors(vecs);

        let selected = select_landmarks_farthest_point(&vectors, 3).expect("selection");

        // All three must be distinct.
        let mut sorted = selected.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(
            sorted.len(),
            selected.len(),
            "farthest-point returned duplicate landmarks: {selected:?}"
        );

        // Node 1 (genuinely far) must be among the landmarks.
        let node1 = NodeId::try_from_usize(1).expect("valid");
        assert!(
            selected.contains(&node1),
            "the farthest node (1) must be selected; got {selected:?}"
        );

        // Bonus: requesting k > distinct vectors (k=4, distinct=2) must not
        // duplicate either distinct direction.
        let vecs2: &[&[f32]] = &[
            &[1.0, 0.0], // node 0
            &[v, v],     // node 1 — only other distinct direction
            &[1.0, 0.0], // node 2 — duplicate
            &[1.0, 0.0], // node 3 — duplicate
        ];
        let vectors2 = make_test_vectors(vecs2);
        let selected2 = select_landmarks_farthest_point(&vectors2, 4).expect("selection");
        let mut sorted2 = selected2.clone();
        sorted2.sort_unstable();
        sorted2.dedup();
        assert_eq!(
            sorted2.len(),
            selected2.len(),
            "k > distinct vectors produced duplicates: {selected2:?}"
        );
    }
}
