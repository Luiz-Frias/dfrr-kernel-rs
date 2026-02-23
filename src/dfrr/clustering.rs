//! Stride-based vector clustering for DFRR rank-index initialization.
//!
//! This module replaces the inert single-cluster assignment in `build_dfrr_state()`
//! with real evenly-spaced centroid selection and nearest-centroid assignment.
//!
//! # Algorithm
//!
//! 1. **Centroid selection** (`build_stride_centroids`): Pick `count` evenly-spaced
//!    vectors from the store. Stride spacing avoids randomness so results are fully
//!    deterministic for a given dataset.
//!
//! 2. **Assignment** (`assign_to_nearest_centroid`): For each vector, compute cosine
//!    distance to every centroid and assign the nearest. This produces per-node
//!    `ClusterAssignment` records consumed by `RankIndex::build`.
//!
//! 3. **All-in-one** (`build_clustered_rank_index`): Composes centroid selection,
//!    assignment, rank-index build, and centroid registration into a single call.

use crate::dfrr::distance::cosine_distance_from_components;
use crate::dfrr::rank::{ClusterAssignment, ClusterId, QueryCentroid, RankIndex};
use crate::errors::ClusteringError;
use crate::types::NodeId;
use crate::vectors::VectorStore;

/// Result of a complete clustered rank-index build.
#[derive(Debug)]
pub struct ClusteredRankResult {
    /// Fully-built rank index with registered cluster centroids.
    pub rank_index: RankIndex,
    /// Default cluster (always cluster 0).
    pub default_cluster: ClusterId,
    /// Number of clusters that received at least one node assignment.
    pub effective_cluster_count: usize,
}

/// Select `count` evenly-spaced centroids from a vector store.
///
/// Each centroid is a full-dimension `f32` vector dequantized from the store.
/// The stride formula `i * len / count` guarantees deterministic, uniform
/// coverage across the ordered vector indices.
///
/// # Errors
///
/// - `ClusteringError::EmptyVectorStore` if the store has no vectors.
/// - `ClusteringError::InvalidClusterCount` if `count == 0`.
/// - `ClusteringError::VectorStore` on dequantization failure.
pub fn build_stride_centroids(
    vectors: &impl VectorStore,
    count: usize,
) -> Result<Vec<Vec<f32>>, ClusteringError> {
    if vectors.is_empty() {
        return Err(ClusteringError::EmptyVectorStore);
    }
    if count == 0 {
        return Err(ClusteringError::InvalidClusterCount { count: 0 });
    }

    let effective_count = count.min(vectors.len()).max(1);
    let dim = vectors.dimension();
    let mut centroids = Vec::with_capacity(effective_count);
    let mut scratch = vec![0.0_f32; dim];

    for i in 0..effective_count {
        let idx = i.saturating_mul(vectors.len()) / effective_count;
        let node = NodeId::try_from_usize(idx)?;
        vectors.dequantize_into(node, &mut scratch)?;
        centroids.push(scratch.clone());
    }

    Ok(centroids)
}

/// Assign every vector in the store to its nearest centroid.
///
/// For each vector, cosine distance is computed against all centroids and
/// the minimum-distance centroid wins. Produces one `ClusterAssignment`
/// per vector.
///
/// # Errors
///
/// - `ClusteringError::EmptyVectorStore` if the store has no vectors.
/// - `ClusteringError::DimensionMismatch` if centroid dimension differs from store.
/// - `ClusteringError::VectorStore` on dequantization failure.
/// - `ClusteringError::NodeId` on node id conversion failure.
pub fn assign_to_nearest_centroid(
    vectors: &impl VectorStore,
    centroids: &[Vec<f32>],
) -> Result<Vec<ClusterAssignment>, ClusteringError> {
    if vectors.is_empty() {
        return Err(ClusteringError::EmptyVectorStore);
    }

    let dim = vectors.dimension();
    for centroid in centroids {
        if centroid.len() != dim {
            return Err(ClusteringError::DimensionMismatch {
                centroid_dim: centroid.len(),
                vector_dim: dim,
            });
        }
    }

    let mut assignments = Vec::with_capacity(vectors.len());
    let mut scratch = vec![0.0_f32; dim];

    for idx in 0..vectors.len() {
        let node = NodeId::try_from_usize(idx)?;
        vectors.dequantize_into(node, &mut scratch)?;

        // Precompute query norm for cosine_distance_from_components.
        let norm_sq: f32 = scratch.iter().map(|v| v * v).sum();

        let mut best_cluster_idx = 0_usize;
        let mut best_distance = f32::INFINITY;

        for (centroid_idx, centroid) in centroids.iter().enumerate() {
            let distance = cosine_distance_from_components(&scratch, norm_sq, centroid);
            if distance < best_distance {
                best_cluster_idx = centroid_idx;
                best_distance = distance;
            }
        }

        #[expect(
            clippy::cast_possible_truncation,
            reason = "cluster index is bounded by centroid count which is far below u32::MAX"
        )]
        let cluster_id = ClusterId::new(best_cluster_idx as u32)?;

        assignments.push(ClusterAssignment {
            node,
            cluster: cluster_id,
            distance: best_distance,
        });
    }

    Ok(assignments)
}

/// Build a complete clustered rank index in one step.
///
/// Composes: stride centroid selection -> nearest-centroid assignment ->
/// `RankIndex::build` -> `set_cluster_centroids`.
///
/// # Errors
///
/// Propagates errors from centroid selection, assignment, rank-index build,
/// and centroid registration.
pub fn build_clustered_rank_index(
    vectors: &impl VectorStore,
    count: usize,
) -> Result<ClusteredRankResult, ClusteringError> {
    let centroids = build_stride_centroids(vectors, count)?;
    let assignments = assign_to_nearest_centroid(vectors, &centroids)?;

    let mut rank_index = RankIndex::build(&assignments)?;
    let effective_cluster_count = rank_index.cluster_count();

    // Register centroids for query-aware routing.
    let query_centroids: Vec<QueryCentroid> = centroids
        .into_iter()
        .enumerate()
        .filter_map(|(idx, vector)| {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "centroid index bounded by count which is far below u32::MAX"
            )]
            let cluster_id = ClusterId::new(idx as u32).ok()?;
            Some(QueryCentroid { cluster_id, vector })
        })
        .collect();

    rank_index.set_cluster_centroids(query_centroids)?;

    let default_cluster = ClusterId::new(0)?;

    Ok(ClusteredRankResult {
        rank_index,
        default_cluster,
        effective_cluster_count,
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vectors::Float32Vectors;

    /// Generate `count` deterministic pseudo-random normalized vectors of
    /// dimension `dim` using sine/cosine offsets. No external RNG needed.
    #[allow(
        clippy::cast_precision_loss,
        reason = "test indices are tiny, f32 precision loss is irrelevant"
    )]
    #[allow(
        clippy::suboptimal_flops,
        reason = "test helper readability over mul_add micro-optimization"
    )]
    fn generate_test_vectors(count: usize, dim: usize) -> Vec<Vec<f32>> {
        let mut vectors = Vec::with_capacity(count);
        for i in 0..count {
            let mut vec = Vec::with_capacity(dim);
            for d in 0..dim {
                // Use golden-ratio-offset trigonometric deterministic generation
                let angle = (i as f32) * 1.618_034 + (d as f32) * 0.731;
                vec.push(angle.sin());
            }
            // Normalize
            let norm_sq: f32 = vec.iter().map(|v| v * v).sum();
            let norm = norm_sq.sqrt();
            if norm > 1e-12 {
                for v in &mut vec {
                    *v /= norm;
                }
            }
            vectors.push(vec);
        }
        vectors
    }

    fn make_store(vectors: &[Vec<f32>]) -> Float32Vectors {
        #[allow(clippy::unwrap_used, reason = "test helper with known-valid data")]
        Float32Vectors::from_f32(vectors).unwrap()
    }

    // 1. centroid_count_matches_request
    #[test]
    fn centroid_count_matches_request() {
        let vecs = generate_test_vectors(100, 16);
        let store = make_store(&vecs);

        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let centroids = build_stride_centroids(&store, 8).unwrap();
        assert_eq!(centroids.len(), 8);
    }

    // 2. centroid_dimensions_match_vectors
    #[test]
    fn centroid_dimensions_match_vectors() {
        let vecs = generate_test_vectors(50, 32);
        let store = make_store(&vecs);

        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let centroids = build_stride_centroids(&store, 5).unwrap();
        for centroid in &centroids {
            assert_eq!(centroid.len(), 32);
        }
    }

    // 3. stride_spacing_is_even
    #[test]
    fn stride_spacing_is_even() {
        let dim = 8;
        let vecs = generate_test_vectors(12, dim);
        let store = make_store(&vecs);

        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let centroids = build_stride_centroids(&store, 4).unwrap();
        assert_eq!(centroids.len(), 4);

        // Expected stride indices: i * 12 / 4 = [0, 3, 6, 9]
        let expected_indices = [0_usize, 3, 6, 9];
        #[allow(
            clippy::indexing_slicing,
            reason = "test indices are known-valid constants"
        )]
        for (centroid, &expected_idx) in centroids.iter().zip(expected_indices.iter()) {
            let expected_vec = &vecs[expected_idx];
            for (actual, expected) in centroid.iter().zip(expected_vec.iter()) {
                assert!(
                    (actual - expected).abs() < 1e-6,
                    "centroid mismatch at index {expected_idx}: {actual} != {expected}"
                );
            }
        }
    }

    // 4. cluster_count_clamped_to_vector_count
    #[test]
    fn cluster_count_clamped_to_vector_count() {
        let vecs = generate_test_vectors(3, 8);
        let store = make_store(&vecs);

        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let centroids = build_stride_centroids(&store, 100).unwrap();
        assert_eq!(centroids.len(), 3);
    }

    // 5. assignments_have_nonzero_distances
    #[test]
    fn assignments_have_nonzero_distances() {
        let vecs = generate_test_vectors(50, 16);
        let store = make_store(&vecs);

        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let centroids = build_stride_centroids(&store, 4).unwrap();
        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let assignments = assign_to_nearest_centroid(&store, &centroids).unwrap();

        // At least some nodes should have non-zero distance to their centroid.
        let nonzero_count = assignments.iter().filter(|a| a.distance > 0.0).count();
        assert!(
            nonzero_count > 0,
            "expected at least some nodes with distance > 0.0, all were zero"
        );
    }

    // 6. single_vector_produces_single_cluster
    #[test]
    fn single_vector_produces_single_cluster() {
        let vecs = generate_test_vectors(1, 8);
        let store = make_store(&vecs);

        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let result = build_clustered_rank_index(&store, 8).unwrap();
        assert_eq!(result.effective_cluster_count, 1);
    }

    // 7. zero_cluster_count_returns_error
    #[test]
    fn zero_cluster_count_returns_error() {
        let vecs = generate_test_vectors(10, 8);
        let store = make_store(&vecs);

        let result = build_stride_centroids(&store, 0);
        assert!(matches!(
            result,
            Err(ClusteringError::InvalidClusterCount { count: 0 })
        ));
    }

    // 8. empty_store_returns_error
    #[test]
    fn empty_store_returns_error() {
        let empty: Vec<Vec<f32>> = Vec::new();
        let store = make_store(&empty);

        let result = build_stride_centroids(&store, 4);
        assert!(matches!(result, Err(ClusteringError::EmptyVectorStore)));
    }

    // 9. build_clustered_rank_index_registers_centroids
    #[test]
    fn build_clustered_rank_index_registers_centroids() {
        let vecs = generate_test_vectors(100, 16);
        let store = make_store(&vecs);

        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let result = build_clustered_rank_index(&store, 8).unwrap();
        assert_eq!(
            result.rank_index.centroid_count(),
            result.effective_cluster_count,
            "centroid count should match effective cluster count"
        );
    }

    // 10. nearest_centroid_assigns_correct_cluster
    #[test]
    fn nearest_centroid_assigns_correct_cluster() {
        // Create axis-aligned unit vectors in 4D:
        // v0 = [1,0,0,0], v1 = [0,1,0,0], v2 = [0,0,1,0], v3 = [0,0,0,1]
        let axis_vectors: Vec<Vec<f32>> = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0],
        ];

        // Create "near-axis" vectors that should cluster with their respective axis
        let near_axis: Vec<Vec<f32>> = vec![
            // Near axis 0
            normalize(&[0.95, 0.05, 0.0, 0.0]),
            // Near axis 1
            normalize(&[0.05, 0.95, 0.0, 0.0]),
            // Near axis 2
            normalize(&[0.0, 0.0, 0.95, 0.05]),
            // Near axis 3
            normalize(&[0.0, 0.05, 0.0, 0.95]),
        ];

        // Use axis vectors as centroids
        let all_vectors: Vec<Vec<f32>> = near_axis;
        let store = make_store(&all_vectors);

        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let assignments = assign_to_nearest_centroid(&store, &axis_vectors).unwrap();

        // Each near-axis vector should be assigned to its matching axis cluster.
        // v[0] ~ axis0 -> cluster 0, v[1] ~ axis1 -> cluster 1, etc.
        #[allow(
            clippy::indexing_slicing,
            reason = "test assertions on 4 known-present elements"
        )]
        {
            assert_eq!(
                assignments[0].cluster.as_u32(),
                0,
                "near-axis-0 should go to cluster 0"
            );
            assert_eq!(
                assignments[1].cluster.as_u32(),
                1,
                "near-axis-1 should go to cluster 1"
            );
            assert_eq!(
                assignments[2].cluster.as_u32(),
                2,
                "near-axis-2 should go to cluster 2"
            );
            assert_eq!(
                assignments[3].cluster.as_u32(),
                3,
                "near-axis-3 should go to cluster 3"
            );
        }
    }

    /// Normalize a vector in-place and return owned.
    fn normalize(values: &[f32]) -> Vec<f32> {
        let norm_sq: f32 = values.iter().map(|v| v * v).sum();
        let norm = norm_sq.sqrt();
        if norm <= 1e-12 {
            return values.to_vec();
        }
        values.iter().map(|v| v / norm).collect()
    }
}
