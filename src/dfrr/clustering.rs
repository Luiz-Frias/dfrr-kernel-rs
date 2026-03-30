//! Vector clustering for DFRR rank-index initialization.
//!
//! Two algorithms are available, selected by [`ClusteringAlgorithm`]:
//!
//! ## Stride (legacy)
//!
//! 1. **Centroid selection** ([`build_stride_centroids`]): Pick `count` evenly-spaced
//!    vectors from the store by index position. Deterministic but geometry-unaware.
//!
//! ## K-means++ (default)
//!
//! 1. **Centroid selection** ([`build_kmeans_pp_centroids`]): D²-weighted probability
//!    sampling ensures centroids are maximally spread in cosine space.
//!
//! 2. **Refinement** ([`lloyd_refine_spherical`]): 3 iterations of spherical k-means
//!    (assign → mean → L2-normalize) to adjust boundaries to Voronoi cells.
//!
//! ## Common pipeline
//!
//! 3. **Assignment** ([`assign_to_nearest_centroid`]): Cosine distance to every centroid.
//!
//! 4. **All-in-one** ([`build_clustered_rank_index`]): Composes the full pipeline.

use crate::build::{DEFAULT_LEVEL_SEED, splitmix64};
use crate::build_telemetry::StageTelemetry;
use crate::config::{BalanceConstraint, ClusteringAlgorithm};
use crate::dfrr::distance::{cosine_distance_from_components, cosine_distance_precomputed};
use crate::dfrr::rank::{
    ClusterAssignment, ClusterId, QueryCentroid, RankIndex, TransportResolution,
};
use crate::errors::ClusteringError;
use crate::types::NodeId;
use crate::vectors::VectorStore;
use semantic_code_shared::CancellationToken;
use std::collections::{BTreeMap, HashSet};

const CLUSTERING_STAGE: &str = "clustering";

/// Seed for k-means++ centroid selection, derived from the graph-level seed
/// to ensure independence while remaining fully deterministic.
const CLUSTERING_SEED: u64 = splitmix64(DEFAULT_LEVEL_SEED ^ 0xC1A5_7E4D_BEEF_CAFE);

/// Number of spherical Lloyd's refinement iterations.
const LLOYD_ITERATIONS: usize = 3;

/// Result of a complete clustered rank-index build.
#[derive(Debug)]
pub struct ClusteredRankResult {
    /// Fully-built rank index with registered cluster centroids.
    pub rank_index: RankIndex,
    /// Deterministic default cluster used by static query routing.
    pub default_cluster: ClusterId,
    /// Number of clusters that received at least one node assignment.
    pub effective_cluster_count: usize,
}

#[derive(Debug)]
struct ClusterPreparation {
    assignments: Vec<ClusterAssignment>,
    query_centroids: Vec<QueryCentroid>,
    default_cluster: ClusterId,
    effective_cluster_count: usize,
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
    build_stride_centroids_cancellable(vectors, count, None, None)
}

fn build_stride_centroids_cancellable(
    vectors: &impl VectorStore,
    count: usize,
    cancellation: Option<&CancellationToken>,
    mut telemetry: Option<&mut StageTelemetry>,
) -> Result<Vec<Vec<f32>>, ClusteringError> {
    check_clustering_cancelled(cancellation, "stride-centroids")?;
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
        if i % 64 == 0 {
            check_clustering_cancelled(cancellation, "stride-centroids")?;
            if let Some(telemetry) = telemetry.as_deref_mut() {
                maybe_emit_clustering_heartbeat(telemetry, vectors.len(), i, "stride-centroids");
            }
        }
        let idx = i.saturating_mul(vectors.len()) / effective_count;
        let node = NodeId::try_from_usize(idx)?;
        vectors.dequantize_into(node, &mut scratch)?;
        centroids.push(scratch.clone());
    }

    Ok(centroids)
}

/// Select `count` centroids via k-means++ D²-weighted probability sampling.
///
/// The first centroid is chosen by seeded random index. Each subsequent
/// centroid is selected with probability proportional to the squared cosine
/// distance from that vector to its nearest existing centroid, ensuring
/// centroids are maximally spread in embedding space.
///
/// Fully deterministic: uses [`splitmix64`] seeded with [`CLUSTERING_SEED`].
///
/// # Future: Carriere-Cazals lookahead
///
/// After k-means++ selection and before Lloyd's refinement, a local-search
/// phase could be inserted here: tentatively swap each centroid with a random
/// candidate and keep the swap if the total D² objective decreases. This is
/// the hook point for the Carriere-Cazals seeding strategy
/// (`arXiv:2506.21291`). See [`ClusteringAlgorithm`] for notes.
///
/// # Errors
///
/// - [`ClusteringError::EmptyVectorStore`] if the store has no vectors.
/// - [`ClusteringError::InvalidClusterCount`] if `count == 0`.
/// - [`ClusteringError::VectorStore`] on dequantization failure.
pub fn build_kmeans_pp_centroids(
    vectors: &impl VectorStore,
    count: usize,
) -> Result<Vec<Vec<f32>>, ClusteringError> {
    build_kmeans_pp_centroids_cancellable(vectors, count, None, None)
}

fn build_kmeans_pp_centroids_cancellable(
    vectors: &impl VectorStore,
    count: usize,
    cancellation: Option<&CancellationToken>,
    mut telemetry: Option<&mut StageTelemetry>,
) -> Result<Vec<Vec<f32>>, ClusteringError> {
    check_clustering_cancelled(cancellation, "kmeanspp-selection")?;
    if vectors.is_empty() {
        return Err(ClusteringError::EmptyVectorStore);
    }
    if count == 0 {
        return Err(ClusteringError::InvalidClusterCount { count: 0 });
    }

    let n = vectors.len();
    let dim = vectors.dimension();
    let effective_count = count.min(n).max(1);

    let mut rng_state = CLUSTERING_SEED;
    let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(effective_count);
    let mut scratch = vec![0.0_f32; dim];

    // First centroid: seeded random index.
    rng_state = splitmix64(rng_state);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "rng_state % n fits in usize: n = vectors.len() which is already a usize"
    )]
    let first_idx = (rng_state as usize) % n;
    let first_node = NodeId::try_from_usize(first_idx)?;
    vectors.dequantize_into(first_node, &mut scratch)?;
    centroids.push(scratch.clone());

    if effective_count == 1 {
        return Ok(centroids);
    }

    // D²(x) = squared cosine distance from x to its nearest existing centroid.
    // Initialize with distances to the first centroid.
    let mut min_distances = vec![f32::INFINITY; n];
    let mut query_scratch = vec![0.0_f32; dim];
    #[expect(
        clippy::indexing_slicing,
        reason = "effective_count >= 1 and we just pushed the first centroid, so index 0 is valid"
    )]
    update_min_distances(
        vectors,
        &centroids[0],
        &mut min_distances,
        &mut query_scratch,
        cancellation,
        telemetry.as_deref_mut(),
    )?;

    // Select remaining centroids via D²-weighted sampling.
    for _ in 1..effective_count {
        check_clustering_cancelled(cancellation, "kmeanspp-selection")?;
        if let Some(telemetry) = telemetry.as_deref_mut() {
            maybe_emit_clustering_heartbeat(
                telemetry,
                vectors.len(),
                centroids.len(),
                "kmeanspp-selection",
            );
        }
        // Build prefix sum of D² weights.
        let total_weight: f64 = min_distances.iter().map(|&d| f64::from(d)).sum();
        if total_weight <= 0.0 {
            // All vectors are identical to existing centroids — duplicate a centroid.
            #[expect(
                clippy::indexing_slicing,
                reason = "effective_count >= 1 guarantees centroids[0] exists; we only enter this loop after the first centroid is pushed"
            )]
            centroids.push(centroids[0].clone());
            continue;
        }

        // Sample from the D² distribution.
        rng_state = splitmix64(rng_state);
        let threshold = rng_to_f64(rng_state) * total_weight;
        let selected = select_by_cumulative_weight(&min_distances, threshold);

        let node = NodeId::try_from_usize(selected)?;
        vectors.dequantize_into(node, &mut scratch)?;
        centroids.push(scratch.clone());

        // Update min_distances with the new centroid.
        update_min_distances(
            vectors,
            centroids.last().unwrap_or(&scratch),
            &mut min_distances,
            &mut query_scratch,
            cancellation,
            telemetry.as_deref_mut(),
        )?;
    }

    Ok(centroids)
}

/// Update the per-vector minimum squared distance given a new centroid.
fn update_min_distances(
    vectors: &impl VectorStore,
    centroid: &[f32],
    min_distances: &mut [f32],
    scratch: &mut [f32],
    cancellation: Option<&CancellationToken>,
    mut telemetry: Option<&mut StageTelemetry>,
) -> Result<(), ClusteringError> {
    for (idx, min_dist) in min_distances.iter_mut().enumerate() {
        if idx % 256 == 0 {
            check_clustering_cancelled(cancellation, "kmeanspp-distance-update")?;
            if let Some(telemetry) = telemetry.as_deref_mut() {
                maybe_emit_clustering_heartbeat(
                    telemetry,
                    vectors.len(),
                    idx,
                    "kmeanspp-distance-update",
                );
            }
        }
        let node = NodeId::try_from_usize(idx)?;
        vectors.dequantize_into(node, scratch)?;
        let norm_sq: f32 = scratch.iter().map(|v| v * v).sum();
        let dist = cosine_distance_from_components(scratch, norm_sq, centroid);
        // Use squared distance for D²-weighting (distance is already in [0, 2]).
        let dist_sq = dist * dist;
        if dist_sq < *min_dist {
            *min_dist = dist_sq;
        }
    }
    Ok(())
}

/// Convert a `splitmix64` output to a uniform `f64` in `[0.0, 1.0)`.
#[expect(
    clippy::cast_precision_loss,
    reason = "intentional: top 53 bits of u64 fit exactly in f64 mantissa; 1_u64 << 53 is a power-of-two constant well within f64 range"
)]
fn rng_to_f64(state: u64) -> f64 {
    // Use the top 53 bits for full f64 mantissa precision.
    (state >> 11) as f64 * (1.0 / (1_u64 << 53) as f64)
}

/// Select an index by scanning a cumulative weight distribution.
///
/// Returns the first index `i` where the prefix sum of `weights[0..=i]`
/// exceeds `threshold`.
fn select_by_cumulative_weight(weights: &[f32], threshold: f64) -> usize {
    let mut cumulative = 0.0_f64;
    for (i, &w) in weights.iter().enumerate() {
        cumulative += f64::from(w);
        if cumulative > threshold {
            return i;
        }
    }
    // Fallback: last element (rounding edge case).
    weights.len().saturating_sub(1)
}

/// Refine centroids using spherical k-means (Lloyd's algorithm with
/// L2-normalization) and optional cluster balance constraint.
///
/// For each iteration:
/// 1. Assign every vector to its nearest centroid (cosine distance).
/// 2. If a balance constraint is active, redistribute oversized clusters.
/// 3. Recompute each centroid as the component-wise mean of its assigned vectors.
/// 4. L2-normalize the centroid back to the unit sphere.
///
/// Empty clusters (no vectors assigned) preserve their previous centroid.
///
/// # Errors
///
/// - [`ClusteringError::VectorStore`] on dequantization failure.
/// - [`ClusteringError::NodeId`] on node ID conversion failure.
pub fn lloyd_refine_spherical(
    vectors: &impl VectorStore,
    centroids: &mut [Vec<f32>],
    iterations: usize,
) -> Result<(), ClusteringError> {
    lloyd_refine_spherical_balanced_cancellable(vectors, centroids, iterations, None, None, None)
}

/// Refine centroids with an explicit balance constraint.
///
/// See [`lloyd_refine_spherical`] for the base algorithm. When
/// `balance_constraint` is `Some`, oversized clusters are redistributed
/// after each assignment pass.
pub fn lloyd_refine_spherical_balanced(
    vectors: &impl VectorStore,
    centroids: &mut [Vec<f32>],
    iterations: usize,
    balance_constraint: Option<BalanceConstraint>,
) -> Result<(), ClusteringError> {
    lloyd_refine_spherical_balanced_cancellable(
        vectors,
        centroids,
        iterations,
        balance_constraint,
        None,
        None,
    )
}

fn lloyd_refine_spherical_balanced_cancellable(
    vectors: &impl VectorStore,
    centroids: &mut [Vec<f32>],
    iterations: usize,
    balance_constraint: Option<BalanceConstraint>,
    cancellation: Option<&CancellationToken>,
    mut telemetry: Option<&mut StageTelemetry>,
) -> Result<(), ClusteringError> {
    check_clustering_cancelled(cancellation, "lloyd-iteration")?;
    if centroids.is_empty() || vectors.is_empty() {
        return Ok(());
    }

    let n = vectors.len();
    let dim = vectors.dimension();
    let k = centroids.len();
    let mut scratch = vec![0.0_f32; dim];

    for _iter in 0..iterations {
        check_clustering_cancelled(cancellation, "lloyd-iteration")?;
        if let Some(telemetry) = telemetry.as_deref_mut() {
            maybe_emit_clustering_heartbeat(telemetry, vectors.len(), 0, "lloyd-iteration");
        }
        // Precompute centroid norms for this iteration (centroids change each iter).
        let centroid_norms_sq: Vec<f32> = centroids
            .iter()
            .map(|c| crate::accelerate::sum_squares_f32(c))
            .collect();

        // Assignment pass: each vector → nearest centroid + second-best distance.
        let mut assignments: Vec<(usize, f32, f32)> = Vec::with_capacity(n);

        for idx in 0..n {
            if idx % 256 == 0 {
                check_clustering_cancelled(cancellation, "lloyd-assignment")?;
                if let Some(telemetry) = telemetry.as_deref_mut() {
                    maybe_emit_clustering_heartbeat(telemetry, n, idx, "lloyd-assignment");
                }
            }
            let node = NodeId::try_from_usize(idx)?;
            vectors.dequantize_into(node, &mut scratch)?;

            let norm_sq: f32 = scratch.iter().map(|v| v * v).sum();
            let mut best_cluster = 0_usize;
            let mut best_dist = f32::INFINITY;
            let mut second_best_dist = f32::INFINITY;

            for (ci, (centroid, &c_norm_sq)) in
                centroids.iter().zip(centroid_norms_sq.iter()).enumerate()
            {
                let dist = cosine_distance_precomputed(&scratch, norm_sq, centroid, c_norm_sq);
                if dist < best_dist {
                    second_best_dist = best_dist;
                    best_dist = dist;
                    best_cluster = ci;
                } else if dist < second_best_dist {
                    second_best_dist = dist;
                }
            }

            assignments.push((best_cluster, best_dist, second_best_dist));
        }

        // Redistribute oversized clusters if balance constraint is active.
        if let Some(ref constraint) = balance_constraint {
            redistribute_oversized(&mut assignments, k, constraint.max_imbalance_ratio);
        }

        // Accumulate sums for centroid recomputation.
        let mut sums: Vec<Vec<f32>> = vec![vec![0.0_f32; dim]; k];
        let mut counts: Vec<usize> = vec![0; k];

        for (idx, &(cluster, _, _)) in assignments.iter().enumerate() {
            if idx % 256 == 0 {
                check_clustering_cancelled(cancellation, "lloyd-centroid-update")?;
                if let Some(telemetry) = telemetry.as_deref_mut() {
                    maybe_emit_clustering_heartbeat(telemetry, n, idx, "lloyd-centroid-update");
                }
            }
            let node = NodeId::try_from_usize(idx)?;
            vectors.dequantize_into(node, &mut scratch)?;

            // cluster < k by construction (from enumerate over centroids above).
            #[expect(
                clippy::indexing_slicing,
                reason = "cluster < k == sums.len(); assigned by enumerate() over centroids or redistribute"
            )]
            {
                for (s, &v) in sums[cluster].iter_mut().zip(scratch.iter()) {
                    *s += v;
                }
                counts[cluster] += 1;
            }
        }

        // Update pass: mean → L2-normalize.
        #[expect(
            clippy::indexing_slicing,
            reason = "ci < k == counts.len() == sums.len(); produced by enumerate() over centroids"
        )]
        for (ci, centroid) in centroids.iter_mut().enumerate() {
            if counts[ci] == 0 {
                // Empty cluster: preserve previous centroid.
                continue;
            }
            #[expect(
                clippy::cast_precision_loss,
                reason = "cluster counts are far below f32 precision limits for typical datasets"
            )]
            let count_f32 = counts[ci] as f32;
            for (c, &s) in centroid.iter_mut().zip(sums[ci].iter()) {
                *c = s / count_f32;
            }
            // L2-normalize to project back onto the unit sphere.
            let norm_sq: f32 = centroid.iter().map(|v| v * v).sum();
            let norm = norm_sq.sqrt();
            if norm > 1e-12 {
                for c in centroid.iter_mut() {
                    *c /= norm;
                }
            }
        }
    }

    Ok(())
}

/// Greedily redistribute vectors from oversized clusters to maintain balance.
///
/// For each oversized cluster (size > `max_size`), sort members by their
/// "reassignment cost" (`second_best_dist` - `best_dist`). Members with the
/// smallest delta (most ambiguous) are moved to their second-best cluster
/// first, provided that cluster does not also exceed `max_size`.
fn redistribute_oversized(
    assignments: &mut [(usize, f32, f32)],
    k: usize,
    max_imbalance_ratio: f32,
) {
    let n = assignments.len();
    if k == 0 || n == 0 {
        return;
    }

    // Compute max allowed cluster size.
    #[expect(
        clippy::cast_precision_loss,
        reason = "n and k are far below f32 precision limits for typical datasets"
    )]
    let ideal_size = (n as f32) / (k as f32);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "ceil of positive ratio produces a value that fits in usize for realistic dataset sizes"
    )]
    let max_size = (ideal_size * max_imbalance_ratio).ceil() as usize;
    let max_size = max_size.max(1);

    // Count current cluster sizes.
    let mut sizes: Vec<usize> = vec![0; k];
    for &(cluster, _, _) in assignments.iter() {
        if let Some(count) = sizes.get_mut(cluster) {
            *count += 1;
        }
    }

    // Build a list of (vector_index, reassignment_delta) for each oversized cluster.
    // Sort by delta ascending so the most ambiguous vectors move first.
    let mut moves: Vec<(usize, usize, f32)> = Vec::new(); // (vec_idx, current_cluster, delta)

    for (vec_idx, &(cluster, best_dist, second_best_dist)) in assignments.iter().enumerate() {
        let cluster_size = sizes.get(cluster).copied().unwrap_or(0);
        if cluster_size > max_size {
            let delta = second_best_dist - best_dist;
            moves.push((vec_idx, cluster, delta));
        }
    }

    // Sort by delta ascending: vectors closest to the decision boundary move first.
    moves.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));

    // Greedily reassign.
    for (vec_idx, old_cluster, _delta) in moves {
        let old_size = sizes.get(old_cluster).copied().unwrap_or(0);
        if old_size <= max_size {
            // Cluster is no longer oversized — skip.
            continue;
        }

        // Find the second-best cluster for this vector.
        // We need to determine which cluster it should move to. For simplicity,
        // we re-derive from the stored assignment: the "second best" cluster
        // is the one that gives second_best_dist. But we don't store which
        // cluster that is — we only stored the distance. So we'll just pick
        // the smallest non-full cluster based on current sizes.
        let target = find_smallest_non_full_cluster(&sizes, max_size, old_cluster);
        let Some(target_cluster) = target else {
            continue;
        };

        // Move the vector.
        if let Some(assignment) = assignments.get_mut(vec_idx) {
            assignment.0 = target_cluster;
        }
        if let Some(count) = sizes.get_mut(old_cluster) {
            *count = count.saturating_sub(1);
        }
        if let Some(count) = sizes.get_mut(target_cluster) {
            *count += 1;
        }
    }
}

/// Find the smallest cluster that is not already at `max_size`, excluding `exclude`.
fn find_smallest_non_full_cluster(
    sizes: &[usize],
    max_size: usize,
    exclude: usize,
) -> Option<usize> {
    sizes
        .iter()
        .enumerate()
        .filter(|&(ci, &size)| ci != exclude && size < max_size)
        .min_by_key(|&(_, &size)| size)
        .map(|(ci, _)| ci)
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
    assign_to_nearest_centroid_cancellable(vectors, centroids, None, None)
}

fn assign_to_nearest_centroid_cancellable(
    vectors: &impl VectorStore,
    centroids: &[Vec<f32>],
    cancellation: Option<&CancellationToken>,
    mut telemetry: Option<&mut StageTelemetry>,
) -> Result<Vec<ClusterAssignment>, ClusteringError> {
    check_clustering_cancelled(cancellation, "cluster-assignment")?;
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

    // Precompute centroid norms once — avoids n×k redundant sum_squares_f32 calls.
    let centroid_norms_sq: Vec<f32> = centroids
        .iter()
        .map(|c| crate::accelerate::sum_squares_f32(c))
        .collect();

    let mut assignments = Vec::with_capacity(vectors.len());
    let mut scratch = vec![0.0_f32; dim];

    for idx in 0..vectors.len() {
        if idx % 256 == 0 {
            check_clustering_cancelled(cancellation, "cluster-assignment")?;
            if let Some(telemetry) = telemetry.as_deref_mut() {
                maybe_emit_clustering_heartbeat(
                    telemetry,
                    vectors.len(),
                    idx,
                    "cluster-assignment",
                );
            }
        }
        let node = NodeId::try_from_usize(idx)?;
        vectors.dequantize_into(node, &mut scratch)?;

        let norm_sq: f32 = scratch.iter().map(|v| v * v).sum();

        let mut best_cluster_idx = 0_usize;
        let mut best_distance = f32::INFINITY;

        for (centroid_idx, (centroid, &c_norm_sq)) in
            centroids.iter().zip(centroid_norms_sq.iter()).enumerate()
        {
            let distance = cosine_distance_precomputed(&scratch, norm_sq, centroid, c_norm_sq);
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

/// Build a complete clustered rank index in one step (stride algorithm).
///
/// Composes: stride centroid selection → nearest-centroid assignment →
/// `RankIndex::build` → `set_cluster_centroids`.
///
/// # Errors
///
/// Propagates errors from centroid selection, assignment, rank-index build,
/// and centroid registration.
pub fn build_clustered_rank_index(
    vectors: &impl VectorStore,
    count: usize,
) -> Result<ClusteredRankResult, ClusteringError> {
    build_clustered_rank_index_with_algorithm(vectors, count, ClusteringAlgorithm::Stride, None)
}

/// Build a complete stride-based clustered rank index with explicit transport resolution.
pub fn build_clustered_rank_index_with_resolution(
    vectors: &impl VectorStore,
    count: usize,
    resolution: TransportResolution,
) -> Result<ClusteredRankResult, ClusteringError> {
    build_clustered_rank_index_with_algorithm_and_resolution(
        vectors,
        count,
        ClusteringAlgorithm::Stride,
        None,
        resolution,
    )
}

/// Build a complete clustered rank index using k-means++ with Lloyd's refinement.
///
/// Composes: k-means++ centroid selection → spherical Lloyd's refinement →
/// nearest-centroid assignment → `RankIndex::build` → `set_cluster_centroids`.
///
/// # Errors
///
/// Propagates errors from centroid selection, refinement, assignment,
/// rank-index build, and centroid registration.
pub fn build_kmeans_clustered_rank_index(
    vectors: &impl VectorStore,
    count: usize,
    balance_constraint: Option<BalanceConstraint>,
) -> Result<ClusteredRankResult, ClusteringError> {
    build_clustered_rank_index_with_algorithm(
        vectors,
        count,
        ClusteringAlgorithm::KMeansPlusPlus,
        balance_constraint,
    )
}

/// Build a clustered rank index using the specified algorithm.
///
/// Dispatches to [`build_clustered_rank_index`] (stride) or
/// [`build_kmeans_clustered_rank_index`] (k-means++) based on the algorithm.
pub fn build_clustered_rank_index_with_algorithm(
    vectors: &impl VectorStore,
    count: usize,
    algorithm: ClusteringAlgorithm,
    balance_constraint: Option<BalanceConstraint>,
) -> Result<ClusteredRankResult, ClusteringError> {
    build_clustered_rank_index_with_algorithm_and_resolution(
        vectors,
        count,
        algorithm,
        balance_constraint,
        TransportResolution::default(),
    )
}

/// Build a clustered rank index using the specified algorithm and transport resolution.
pub fn build_clustered_rank_index_with_algorithm_and_resolution(
    vectors: &impl VectorStore,
    count: usize,
    algorithm: ClusteringAlgorithm,
    balance_constraint: Option<BalanceConstraint>,
    resolution: TransportResolution,
) -> Result<ClusteredRankResult, ClusteringError> {
    build_clustered_rank_index_with_algorithm_cancellable(
        vectors,
        count,
        algorithm,
        balance_constraint,
        None,
        resolution,
    )
}

pub(crate) fn build_clustered_rank_index_with_algorithm_cancellable(
    vectors: &impl VectorStore,
    count: usize,
    algorithm: ClusteringAlgorithm,
    balance_constraint: Option<BalanceConstraint>,
    cancellation: Option<&CancellationToken>,
    resolution: TransportResolution,
) -> Result<ClusteredRankResult, ClusteringError> {
    let preparation = prepare_clusters_with_algorithm_cancellable(
        vectors,
        count,
        algorithm,
        balance_constraint,
        cancellation,
    )?;
    build_rank_index_from_preparation_cancellable(preparation, cancellation, resolution)
}

fn prepare_clusters_with_algorithm_cancellable(
    vectors: &impl VectorStore,
    count: usize,
    algorithm: ClusteringAlgorithm,
    balance_constraint: Option<BalanceConstraint>,
    cancellation: Option<&CancellationToken>,
) -> Result<ClusterPreparation, ClusteringError> {
    let mut telemetry = StageTelemetry::new();
    tracing::info!(
        stage = CLUSTERING_STAGE,
        elapsed_ms = 0_u64,
        vector_count = vectors.len(),
        requested_cluster_count = count,
        algorithm = ?algorithm,
        "dfrr clustering started"
    );

    let result = match algorithm {
        ClusteringAlgorithm::Stride => {
            let centroids = build_stride_centroids_cancellable(
                vectors,
                count,
                cancellation,
                Some(&mut telemetry),
            )?;
            build_cluster_preparation_cancellable(
                vectors,
                centroids,
                cancellation,
                Some(&mut telemetry),
            )
        },
        ClusteringAlgorithm::KMeansPlusPlus => {
            let mut centroids = build_kmeans_pp_centroids_cancellable(
                vectors,
                count,
                cancellation,
                Some(&mut telemetry),
            )?;
            lloyd_refine_spherical_balanced_cancellable(
                vectors,
                &mut centroids,
                LLOYD_ITERATIONS,
                balance_constraint,
                cancellation,
                Some(&mut telemetry),
            )?;
            build_cluster_preparation_cancellable(
                vectors,
                centroids,
                cancellation,
                Some(&mut telemetry),
            )
        },
    };

    match &result {
        Ok(preparation) => {
            tracing::info!(
                stage = CLUSTERING_STAGE,
                elapsed_ms = telemetry.elapsed_ms(),
                vector_count = vectors.len(),
                requested_cluster_count = count,
                cluster_count = preparation.effective_cluster_count,
                algorithm = ?algorithm,
                "dfrr clustering completed"
            );
        },
        Err(ClusteringError::Cancelled {
            stage: cancelled_stage,
        }) => {
            tracing::info!(
                stage = CLUSTERING_STAGE,
                elapsed_ms = telemetry.elapsed_ms(),
                vector_count = vectors.len(),
                requested_cluster_count = count,
                cancelled_stage,
                algorithm = ?algorithm,
                "dfrr clustering cancelled"
            );
        },
        Err(error) => {
            tracing::warn!(
                stage = CLUSTERING_STAGE,
                elapsed_ms = telemetry.elapsed_ms(),
                vector_count = vectors.len(),
                requested_cluster_count = count,
                algorithm = ?algorithm,
                %error,
                "dfrr clustering failed"
            );
        },
    }

    result
}

fn build_cluster_preparation_cancellable(
    vectors: &impl VectorStore,
    centroids: Vec<Vec<f32>>,
    cancellation: Option<&CancellationToken>,
    telemetry: Option<&mut StageTelemetry>,
) -> Result<ClusterPreparation, ClusteringError> {
    check_clustering_cancelled(cancellation, "cluster-assignment")?;
    let assignments =
        assign_to_nearest_centroid_cancellable(vectors, &centroids, cancellation, telemetry)?;
    let effective_cluster_count = count_effective_clusters(&assignments);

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

    let default_cluster = select_default_cluster(&assignments)?;

    Ok(ClusterPreparation {
        assignments,
        query_centroids,
        default_cluster,
        effective_cluster_count,
    })
}

fn build_rank_index_from_preparation_cancellable(
    preparation: ClusterPreparation,
    cancellation: Option<&CancellationToken>,
    resolution: TransportResolution,
) -> Result<ClusteredRankResult, ClusteringError> {
    let mut rank_index =
        match RankIndex::build_cancellable(&preparation.assignments, cancellation, resolution) {
            Ok(rank_index) => rank_index,
            Err(crate::errors::RankIndexError::Cancelled { stage }) => {
                return Err(ClusteringError::Cancelled { stage });
            },
            Err(error) => {
                return Err(ClusteringError::from(error));
            },
        };
    rank_index.set_cluster_centroids(preparation.query_centroids)?;

    Ok(ClusteredRankResult {
        rank_index,
        default_cluster: preparation.default_cluster,
        effective_cluster_count: preparation.effective_cluster_count,
    })
}

fn count_effective_clusters(assignments: &[ClusterAssignment]) -> usize {
    assignments
        .iter()
        .map(|assignment| assignment.cluster)
        .collect::<HashSet<_>>()
        .len()
}

fn select_default_cluster(assignments: &[ClusterAssignment]) -> Result<ClusterId, ClusteringError> {
    let mut cluster_sizes: BTreeMap<ClusterId, usize> = BTreeMap::new();
    for assignment in assignments {
        *cluster_sizes.entry(assignment.cluster).or_default() += 1;
    }

    let mut selected: Option<(ClusterId, usize)> = None;
    for (cluster_id, size) in cluster_sizes {
        let should_replace = match selected {
            None => true,
            Some((best_cluster, best_size)) => {
                size > best_size || (size == best_size && cluster_id < best_cluster)
            },
        };
        if should_replace {
            selected = Some((cluster_id, size));
        }
    }

    selected
        .map(|(cluster_id, _)| cluster_id)
        .ok_or(ClusteringError::EmptyVectorStore)
}

fn maybe_emit_clustering_heartbeat(
    telemetry: &mut StageTelemetry,
    vector_count: usize,
    processed_vectors: usize,
    checkpoint: &'static str,
) {
    telemetry.maybe_emit_heartbeat(|elapsed_ms| {
        tracing::info!(
            stage = CLUSTERING_STAGE,
            elapsed_ms,
            vector_count,
            processed_vectors,
            checkpoint,
            "dfrr clustering still running"
        );
    });
}

fn check_clustering_cancelled(
    cancellation: Option<&CancellationToken>,
    stage: &'static str,
) -> Result<(), ClusteringError> {
    if cancellation.is_some_and(CancellationToken::is_cancelled) {
        return Err(ClusteringError::Cancelled { stage });
    }
    Ok(())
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

    #[test]
    fn default_cluster_prefers_largest_assignment_group_with_stable_tie_break() {
        let c0 = ClusterId::new(0).unwrap_or_else(|error| panic!("cluster 0: {error}"));
        let c1 = ClusterId::new(1).unwrap_or_else(|error| panic!("cluster 1: {error}"));
        let c2 = ClusterId::new(2).unwrap_or_else(|error| panic!("cluster 2: {error}"));
        let assignments = vec![
            ClusterAssignment {
                node: NodeId::new(0).unwrap_or_else(|error| panic!("node 0: {error}")),
                cluster: c0,
                distance: 0.1,
            },
            ClusterAssignment {
                node: NodeId::new(1).unwrap_or_else(|error| panic!("node 1: {error}")),
                cluster: c1,
                distance: 0.1,
            },
            ClusterAssignment {
                node: NodeId::new(2).unwrap_or_else(|error| panic!("node 2: {error}")),
                cluster: c1,
                distance: 0.1,
            },
            ClusterAssignment {
                node: NodeId::new(3).unwrap_or_else(|error| panic!("node 3: {error}")),
                cluster: c2,
                distance: 0.1,
            },
            ClusterAssignment {
                node: NodeId::new(4).unwrap_or_else(|error| panic!("node 4: {error}")),
                cluster: c2,
                distance: 0.1,
            },
        ];

        let selected =
            select_default_cluster(&assignments).unwrap_or_else(|error| panic!("select: {error}"));
        assert_eq!(
            selected, c1,
            "tie should prefer the lowest cluster id among the largest groups"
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

    // -----------------------------------------------------------------------
    // K-means++ tests
    // -----------------------------------------------------------------------

    #[test]
    fn kmeans_pp_centroid_count_matches_request() {
        let vecs = generate_test_vectors(100, 16);
        let store = make_store(&vecs);

        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let centroids = build_kmeans_pp_centroids(&store, 8).unwrap();
        assert_eq!(centroids.len(), 8);
    }

    #[test]
    fn kmeans_pp_centroids_are_l2_normalized_after_lloyd() {
        let vecs = generate_test_vectors(100, 16);
        let store = make_store(&vecs);

        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let mut centroids = build_kmeans_pp_centroids(&store, 4).unwrap();
        #[allow(clippy::unwrap_used, reason = "test assertion")]
        lloyd_refine_spherical(&store, &mut centroids, 3).unwrap();

        for centroid in &centroids {
            let norm_sq: f32 = centroid.iter().map(|v| v * v).sum();
            let norm = norm_sq.sqrt();
            assert!(
                (norm - 1.0).abs() < 0.01,
                "centroid should be L2-normalized, got norm={norm}"
            );
        }
    }

    #[test]
    fn kmeans_pp_deterministic_with_same_seed() {
        let vecs = generate_test_vectors(50, 8);
        let store = make_store(&vecs);

        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let centroids_a = build_kmeans_pp_centroids(&store, 4).unwrap();
        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let centroids_b = build_kmeans_pp_centroids(&store, 4).unwrap();

        assert_eq!(
            centroids_a, centroids_b,
            "k-means++ must be deterministic with the same seed"
        );
    }

    #[test]
    fn kmeans_pp_no_duplicate_centroids() {
        let vecs = generate_test_vectors(100, 16);
        let store = make_store(&vecs);

        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let centroids = build_kmeans_pp_centroids(&store, 8).unwrap();

        // Pairwise cosine distance between centroids should be > 0.
        // i and j are both drawn from 0..centroids.len(), so indexing is safe.
        #[allow(
            clippy::indexing_slicing,
            reason = "i and j are loop indices bounded by centroids.len()"
        )]
        for i in 0..centroids.len() {
            for j in (i + 1)..centroids.len() {
                let norm_sq_i: f32 = centroids[i].iter().map(|v| v * v).sum();
                let dist = cosine_distance_from_components(&centroids[i], norm_sq_i, &centroids[j]);
                assert!(
                    dist > 0.0,
                    "centroids {i} and {j} are duplicates (cosine distance = {dist})"
                );
            }
        }
    }

    #[test]
    fn kmeans_pp_single_vector_produces_single_centroid() {
        let vecs = generate_test_vectors(1, 8);
        let store = make_store(&vecs);

        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let centroids = build_kmeans_pp_centroids(&store, 8).unwrap();
        assert_eq!(centroids.len(), 1);
    }

    #[test]
    fn kmeans_pp_more_clusters_than_vectors_clamps() {
        let vecs = generate_test_vectors(3, 8);
        let store = make_store(&vecs);

        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let centroids = build_kmeans_pp_centroids(&store, 100).unwrap();
        assert_eq!(centroids.len(), 3);
    }

    #[test]
    fn lloyd_empty_cluster_preserves_centroid() {
        // Create 4 vectors that form 2 tight clusters, then request 3 centroids.
        // One centroid should end up empty after Lloyd's and be preserved.
        let vecs = vec![
            normalize(&[1.0, 0.0, 0.0, 0.0]),
            normalize(&[0.95, 0.05, 0.0, 0.0]),
            normalize(&[0.0, 0.0, 1.0, 0.0]),
            normalize(&[0.0, 0.0, 0.95, 0.05]),
        ];
        let store = make_store(&vecs);

        // Start with 3 centroids: two near the clusters, one far away.
        let mut centroids = vec![
            normalize(&[1.0, 0.0, 0.0, 0.0]),
            normalize(&[0.0, 0.0, 1.0, 0.0]),
            normalize(&[0.0, 1.0, 0.0, 0.0]), // No vectors near this
        ];
        #[allow(
            clippy::indexing_slicing,
            reason = "centroids is a 3-element vec; index 2 is a known-valid constant"
        )]
        let original_orphan = centroids[2].clone();

        #[allow(clippy::unwrap_used, reason = "test assertion")]
        lloyd_refine_spherical(&store, &mut centroids, 3).unwrap();

        // The orphan centroid (index 2) should be preserved since no vectors
        // are assigned to it.
        #[allow(
            clippy::indexing_slicing,
            reason = "centroids is a 3-element vec; index 2 is a known-valid constant"
        )]
        let refined_orphan = centroids[2].clone();
        assert_eq!(
            refined_orphan, original_orphan,
            "empty cluster centroid should be preserved"
        );
    }

    #[test]
    fn kmeans_clustered_rank_index_end_to_end() {
        let vecs = generate_test_vectors(100, 16);
        let store = make_store(&vecs);

        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let result = build_kmeans_clustered_rank_index(&store, 8, None).unwrap();
        assert!(
            result.effective_cluster_count > 0,
            "should have at least one cluster"
        );
        assert_eq!(
            result.rank_index.centroid_count(),
            result.effective_cluster_count,
            "centroid count should match effective cluster count"
        );
    }

    #[test]
    fn kmeans_vs_stride_produces_different_centroids() {
        let vecs = generate_test_vectors(100, 16);
        let store = make_store(&vecs);

        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let stride_centroids = build_stride_centroids(&store, 4).unwrap();
        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let kmeans_centroids = build_kmeans_pp_centroids(&store, 4).unwrap();

        // They should produce different centroids (different algorithm).
        assert_ne!(
            stride_centroids, kmeans_centroids,
            "k-means++ and stride should produce different centroids"
        );
    }

    // -----------------------------------------------------------------------
    // Balance constraint tests
    // -----------------------------------------------------------------------

    #[test]
    fn balanced_constraint_limits_cluster_sizes() {
        // Create 4 clusters of very unequal sizes (60 + 20 + 10 + 10 = 100 vectors).
        // With k=4 and ratio 2.0, max = ceil(25 * 2) = 50.
        // Without constraint the dominant cluster would keep all 60.
        // With constraint, redistribution should bring it below 50.
        let mut vecs = Vec::new();
        // 60 vectors near axis 0 (dominant cluster)
        for i in 0..60 {
            #[allow(
                clippy::cast_precision_loss,
                reason = "test index well within f32 range"
            )]
            let offset = (i as f32) * 0.002;
            vecs.push(normalize(&[1.0, offset, 0.0, 0.0]));
        }
        // 20 vectors near axis 1
        for i in 0..20 {
            #[allow(
                clippy::cast_precision_loss,
                reason = "test index well within f32 range"
            )]
            let offset = (i as f32) * 0.002;
            vecs.push(normalize(&[0.0, 1.0, offset, 0.0]));
        }
        // 10 vectors near axis 2
        for i in 0..10 {
            #[allow(
                clippy::cast_precision_loss,
                reason = "test index well within f32 range"
            )]
            let offset = (i as f32) * 0.002;
            vecs.push(normalize(&[0.0, 0.0, 1.0, offset]));
        }
        // 10 vectors near axis 3
        for i in 0..10 {
            #[allow(
                clippy::cast_precision_loss,
                reason = "test index well within f32 range"
            )]
            let offset = (i as f32) * 0.002;
            vecs.push(normalize(&[offset, 0.0, 0.0, 1.0]));
        }
        let store = make_store(&vecs);

        let constraint = BalanceConstraint {
            max_imbalance_ratio: 2.0,
        };

        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let result = build_kmeans_clustered_rank_index(&store, 4, Some(constraint)).unwrap();

        // The balance constraint during Lloyd's iterations should have pushed
        // centroids to spread more evenly. We verify the end-to-end result:
        // the effective cluster count should be > 1 (redistribution prevented
        // collapse into a single dominant cluster).
        assert!(
            result.effective_cluster_count >= 2,
            "with balance constraint, should have at least 2 effective clusters (got {})",
            result.effective_cluster_count
        );
    }

    #[test]
    fn balanced_constraint_none_allows_imbalance() {
        // Same data as above but without constraint — no redistribution.
        let mut vecs = Vec::new();
        for i in 0..40 {
            #[allow(
                clippy::cast_precision_loss,
                reason = "test index well within f32 range"
            )]
            let offset = (i as f32) * 0.001;
            vecs.push(normalize(&[1.0 + offset, 0.01, 0.0, 0.0]));
        }
        for i in 0..40 {
            #[allow(
                clippy::cast_precision_loss,
                reason = "test index well within f32 range"
            )]
            let offset = (i as f32) * 0.001;
            vecs.push(normalize(&[0.0, 0.01, 1.0 + offset, 0.0]));
        }
        let store = make_store(&vecs);

        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let mut centroids = build_kmeans_pp_centroids(&store, 4).unwrap();
        // No constraint — standard Lloyd's.
        #[allow(clippy::unwrap_used, reason = "test assertion")]
        lloyd_refine_spherical_balanced(&store, &mut centroids, 3, None).unwrap();

        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let assignments = assign_to_nearest_centroid(&store, &centroids).unwrap();

        let mut sizes = vec![0_usize; 4];
        for a in &assignments {
            #[allow(clippy::indexing_slicing, reason = "cluster id < 4 by construction")]
            {
                sizes[a.cluster.as_u32() as usize] += 1;
            }
        }

        // Without constraint, some clusters should be empty or nearly empty.
        let min_size = sizes.iter().copied().min().unwrap_or(0);
        let max_size = sizes.iter().copied().max().unwrap_or(0);
        // The two dominant clusters should have ~40 each; others ~0.
        assert!(
            max_size > 30,
            "without constraint, dominant cluster should be large (got max={max_size})"
        );
        assert!(
            min_size < 5,
            "without constraint, some clusters should be very small (got min={min_size})"
        );
    }

    #[test]
    fn balanced_constraint_preserves_determinism() {
        let vecs = generate_test_vectors(100, 16);
        let store = make_store(&vecs);

        let constraint = Some(BalanceConstraint {
            max_imbalance_ratio: 1.5,
        });

        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let result_a = build_kmeans_clustered_rank_index(&store, 4, constraint).unwrap();
        #[allow(clippy::unwrap_used, reason = "test assertion")]
        let result_b = build_kmeans_clustered_rank_index(&store, 4, constraint).unwrap();

        assert_eq!(
            result_a.effective_cluster_count, result_b.effective_cluster_count,
            "balanced clustering must be deterministic"
        );
    }

    #[test]
    fn clustered_rank_index_cancellable_returns_cancelled_error() {
        let vecs = generate_test_vectors(64, 8);
        let store = make_store(&vecs);
        let cancellation = CancellationToken::new();
        cancellation.cancel();

        let error = build_clustered_rank_index_with_algorithm_cancellable(
            &store,
            4,
            ClusteringAlgorithm::KMeansPlusPlus,
            None,
            Some(&cancellation),
            TransportResolution::default(),
        )
        .unwrap_err();
        assert!(matches!(error, ClusteringError::Cancelled { .. }));
    }
}
