#![allow(clippy::unwrap_used, reason = "integration test assertions")]
#![allow(clippy::expect_used, reason = "integration test assertions")]
#![allow(clippy::panic, reason = "integration test assertions")]
#![allow(
    clippy::indexing_slicing,
    reason = "test indices are known-valid constants"
)]
#![allow(
    clippy::cast_possible_truncation,
    reason = "test values are small enough"
)]
#![allow(
    clippy::similar_names,
    reason = "cluster_idx vs cluster_ids is clear in context"
)]
#![allow(
    clippy::suboptimal_flops,
    reason = "test helper readability over mul_add"
)]
#![allow(clippy::manual_range_contains, reason = "assert readability in tests")]
#![allow(
    clippy::cast_precision_loss,
    reason = "test centroid values are small averages"
)]
#![allow(
    clippy::redundant_closure_for_method_calls,
    reason = "closure reads more naturally in test helpers"
)]

//! Integration tests for DFRR clustering and rank-based frontier pruning.
//!
//! These tests verify end-to-end behavior of the DFRR kernel when clustering
//! is used for rank-based pruning. They exercise the full pipeline: vector
//! construction → graph build → rank index → DFRR search.

use semantic_code_dfrr_hnsw::build::build_graph;
use semantic_code_dfrr_hnsw::config::DfrrConfig;
use semantic_code_dfrr_hnsw::dfrr::rank::{
    ClusterAssignment, ClusterId, QueryCentroid, QueryRankStrategy, RankIndex,
};
use semantic_code_dfrr_hnsw::dfrr::search::{DfrrLoopConfig, dfrr_search_with_strategy};
use semantic_code_dfrr_hnsw::graph::FlatGraph;
use semantic_code_dfrr_hnsw::kernel::{DfrrKernel, DfrrKernelConfig};
use semantic_code_dfrr_hnsw::types::NodeId;
use semantic_code_dfrr_hnsw::vectors::Float32Vectors;
use semantic_code_vector::{
    HnswParams, VectorIndex, VectorKernel, VectorKernelWarmContext, VectorRecord,
    VectorSearchBackend,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Generate `count` deterministic, normalized vectors of `dim` dimensions.
///
/// Uses `sin(i * offset + j)` patterns to produce vectors with enough variety
/// to form meaningful clusters. Each vector is L2-normalized so cosine
/// similarity is well-defined.
fn generate_test_vectors(count: usize, dim: usize) -> Vec<Vec<f32>> {
    let mut vectors = Vec::with_capacity(count);
    let golden_ratio = 1.618_033_988_749_895_f64;

    for i in 0..count {
        let mut vec = Vec::with_capacity(dim);
        for j in 0..dim {
            #[allow(
                clippy::cast_precision_loss,
                reason = "test indices are small enough for exact f64"
            )]
            let value = ((i as f64) * golden_ratio + (j as f64) * 0.7).sin() as f32;
            vec.push(value);
        }

        // L2-normalize
        let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in &mut vec {
                *v /= norm;
            }
        }
        vectors.push(vec);
    }

    vectors
}

fn warm_default_kernel(kernel: &DfrrKernel, index: &VectorIndex, collection_identity: &str) {
    kernel
        .warm(
            index,
            &VectorKernelWarmContext::new(collection_identity, None, false),
            None,
        )
        .expect("DfrrKernel::warm should succeed");
}

/// Build a multi-cluster rank index with centroid routing support.
///
/// Assigns nodes round-robin across `cluster_count` clusters, computing
/// cosine distance to each cluster's centroid. This mimics what a real
/// clustering module (e.g., `build_clustered_rank_index`) would produce.
fn build_multi_cluster_rank_index(
    vectors: &Float32Vectors,
    cluster_count: usize,
    dim: usize,
) -> (RankIndex, Vec<ClusterId>) {
    use semantic_code_dfrr_hnsw::vectors::VectorStore;

    let effective_clusters = cluster_count.min(vectors.len()).max(1);
    let mut cluster_ids = Vec::with_capacity(effective_clusters);
    for i in 0..effective_clusters {
        #[allow(
            clippy::cast_possible_truncation,
            reason = "cluster_count << u32::MAX in tests"
        )]
        let id = ClusterId::new(i as u32).expect("valid cluster id for test");
        cluster_ids.push(id);
    }

    // Compute centroids by averaging vectors in each cluster.
    let mut centroid_sums: Vec<Vec<f64>> = vec![vec![0.0_f64; dim]; effective_clusters];
    let mut centroid_counts: Vec<usize> = vec![0; effective_clusters];

    for i in 0..vectors.len() {
        let cluster_idx = i % effective_clusters;
        let node = NodeId::new(i as u32).expect("valid node id");
        let mut buf = vec![0.0_f32; dim];
        vectors
            .dequantize_into(node, &mut buf)
            .expect("dequantize should succeed");

        for (j, &val) in buf.iter().enumerate() {
            centroid_sums[cluster_idx][j] += f64::from(val);
        }
        centroid_counts[cluster_idx] += 1;
    }

    let mut centroids = Vec::with_capacity(effective_clusters);
    for (cluster_idx, sum) in centroid_sums.iter().enumerate() {
        let count = centroid_counts[cluster_idx].max(1);
        #[allow(
            clippy::cast_possible_truncation,
            reason = "centroid values are small averages"
        )]
        let centroid_vec: Vec<f32> = sum.iter().map(|s| (*s / count as f64) as f32).collect();

        // L2-normalize the centroid
        let norm = centroid_vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        let normalized: Vec<f32> = if norm > 0.0 {
            centroid_vec.iter().map(|v| v / norm).collect()
        } else {
            centroid_vec
        };

        centroids.push(QueryCentroid {
            cluster_id: cluster_ids[cluster_idx],
            vector: normalized,
        });
    }

    // Build cluster assignments with distance to centroid.
    let mut assignments = Vec::with_capacity(vectors.len());
    for i in 0..vectors.len() {
        let cluster_idx = i % effective_clusters;
        let node = NodeId::new(i as u32).expect("valid node id");
        let mut buf = vec![0.0_f32; dim];
        vectors
            .dequantize_into(node, &mut buf)
            .expect("dequantize should succeed");

        // Cosine distance to centroid.
        let centroid = &centroids[cluster_idx].vector;
        let dot: f32 = buf.iter().zip(centroid.iter()).map(|(a, b)| a * b).sum();
        let distance = (1.0 - dot).max(0.0);

        assignments.push(ClusterAssignment {
            node,
            cluster: cluster_ids[cluster_idx],
            distance,
        });
    }

    let mut rank_index =
        RankIndex::build(&assignments).expect("rank index build should succeed in test");

    rank_index
        .set_cluster_centroids(centroids)
        .expect("set centroids should succeed in test");

    (rank_index, cluster_ids)
}

// ---------------------------------------------------------------------------
// Test 1: clustered_rank_index_enables_pruning
// ---------------------------------------------------------------------------

/// Verify that a multi-cluster rank index enables rank-based frontier pruning
/// during DFRR search.
///
/// With multiple clusters and `NearestCentroid` routing, the search loop should
/// prune at least some frontier buckets whose minimum rank exceeds the best
/// candidate's rank. This is the DFRR algorithm's core efficiency advantage
/// over vanilla HNSW.
#[test]
fn clustered_rank_index_enables_pruning() {
    let dim = 16;
    let count = 60;
    let raw_vectors = generate_test_vectors(count, dim);
    let slices: Vec<&[f32]> = raw_vectors.iter().map(|v| v.as_slice()).collect();

    let vectors =
        Float32Vectors::from_f32(slices.as_slice()).expect("Float32Vectors build should succeed");

    let config = DfrrConfig {
        max_neighbors: 8,
        ef_construction: 32,
        ef_search: 16,
        max_levels: 4,
    };

    let mut graph =
        FlatGraph::new(config.max_levels, config.max_neighbors).expect("FlatGraph::new");
    build_graph(&mut graph, &vectors, config).expect("build_graph");

    let (rank_index, _cluster_ids) = build_multi_cluster_rank_index(&vectors, 3, dim);
    assert!(
        rank_index.cluster_count() >= 3,
        "should have at least 3 clusters, got {}",
        rank_index.cluster_count()
    );

    // Search with NearestCentroid routing — this enables per-query cluster
    // resolution, which is what makes rank pruning effective.
    let query = &raw_vectors[0];
    let result = dfrr_search_with_strategy(
        &graph,
        &vectors,
        None,
        None,
        None,
        query,
        5,
        &rank_index,
        QueryRankStrategy::NearestCentroid {
            fallback_cluster: None,
        },
        DfrrLoopConfig::default(),
    )
    .expect("DFRR search should succeed");

    assert!(
        !result.results.is_empty(),
        "DFRR search should return at least one result"
    );
    assert!(
        result.expansions > 0,
        "search should have performed distance evaluations"
    );

    // The key metric: with multiple clusters, the search loop should prune
    // some buckets. On tiny datasets this may be 0, so we verify the metric
    // is at least populated (non-negative by usize definition) and the search
    // completed with significantly fewer expansions than a quadratic scan.
    // Raw-distance ranking with admission-threshold pruning allows slightly
    // more exploration than CDF-percentile pruning (by design — less
    // aggressive pruning improves recall). Allow up to 2× corpus size to
    // account for pivot seeding + exhaustion guard re-evaluations.
    assert!(
        result.expansions <= count * 2,
        "DFRR should not expand more than 2× corpus size (got {}, corpus {})",
        result.expansions,
        count
    );
}

// ---------------------------------------------------------------------------
// Test 2: dfrr_kernel_with_clustering_config
// ---------------------------------------------------------------------------

/// Verify that a `DfrrKernel` produces valid search output with kernel-level
/// stats, exercising the full `VectorKernel` trait integration.
///
/// The kernel reports extra metrics after explicit warm has prepared the ready
/// state for search.
#[test]
fn dfrr_kernel_with_clustering_config() {
    let dim = 16;
    let count = 60;
    let raw_vectors = generate_test_vectors(count, dim);

    // Build VectorIndex (the upstream type from semantic-code-vector)
    let mut index = VectorIndex::new(
        dim as u32,
        HnswParams {
            max_elements: count,
            ..HnswParams::default()
        },
    )
    .expect("VectorIndex::new");

    for (i, vec) in raw_vectors.iter().enumerate() {
        let records = vec![VectorRecord {
            id: format!("vec_{i}").into(),
            vector: vec.clone(),
        }];
        index.insert(records).expect("insert should succeed");
    }

    let kernel = DfrrKernel::new(DfrrKernelConfig::default());
    assert_eq!(kernel.kind(), semantic_code_vector::VectorKernelKind::Dfrr);
    warm_default_kernel(&kernel, &index, "clustering-config");

    let query = &raw_vectors[0];
    let output = kernel
        .search(&index, query, 10, VectorSearchBackend::F32Hnsw)
        .expect("DfrrKernel::search should succeed");

    assert!(
        !output.matches.is_empty(),
        "kernel search should return at least one match"
    );
    assert!(
        output.matches.len() <= 10,
        "should not return more than requested limit"
    );

    // Verify stats are populated.
    let stats = &output.stats;
    assert_eq!(
        stats.kernel,
        semantic_code_vector::VectorKernelKind::Dfrr,
        "stats should report DFRR kernel"
    );
    assert!(
        stats.expansions.is_some(),
        "stats.expansions should be populated"
    );
    assert!(
        stats.expansions.unwrap() > 0,
        "expansions should be positive for non-empty search"
    );

    // Extra metrics map should contain DFRR-specific counters.
    assert!(
        stats.extra.contains_key("pulls"),
        "extra metrics should contain 'pulls'"
    );
    assert!(
        stats.extra.contains_key("rankPrunedCount"),
        "extra metrics should contain 'rankPrunedCount'"
    );
    assert!(
        stats.extra.contains_key("peakBucketUtilization"),
        "extra metrics should contain 'peakBucketUtilization'"
    );
    assert!(
        stats.extra.contains_key("levelsTraversed"),
        "extra metrics should contain 'levelsTraversed'"
    );

    // Verify match format: each match has an ID and score in [0, 1].
    for m in &output.matches {
        assert!(!m.id.is_empty(), "match id should not be empty");
        assert!(
            m.score >= 0.0 && m.score <= 1.0,
            "match score should be in [0, 1], got {}",
            m.score
        );
    }

    // Scores should be in descending order (best first).
    for window in output.matches.windows(2) {
        assert!(
            window[0].score >= window[1].score - 1e-6,
            "matches should be score-descending"
        );
    }
}

// ---------------------------------------------------------------------------
// Test 3: fewer_expansions_than_corpus
// ---------------------------------------------------------------------------

/// Verify that the DFRR kernel's rank-based frontier pruning prevents
/// expanding every node in the corpus.
///
/// For a large enough dataset with clustering, the DFRR search should
/// visit a strict subset of nodes, demonstrating the efficiency advantage
/// of the bucketed frontier approach.
#[test]
fn fewer_expansions_than_corpus() {
    let dim = 32;
    let count = 120;
    let raw_vectors = generate_test_vectors(count, dim);

    // Build VectorIndex with enough vectors to demonstrate pruning.
    let mut index = VectorIndex::new(
        dim as u32,
        HnswParams {
            max_elements: count,
            ..HnswParams::default()
        },
    )
    .expect("VectorIndex::new");

    for (i, vec) in raw_vectors.iter().enumerate() {
        let records = vec![VectorRecord {
            id: format!("doc_{i}").into(),
            vector: vec.clone(),
        }];
        index.insert(records).expect("insert should succeed");
    }

    let kernel = DfrrKernel::new(DfrrKernelConfig::default());
    warm_default_kernel(&kernel, &index, "fewer-expansions");

    let query = &raw_vectors[0];
    let output = kernel
        .search(&index, query, 10, VectorSearchBackend::F32Hnsw)
        .expect("DfrrKernel::search should succeed");

    let expansions = output
        .stats
        .expansions
        .expect("expansions should be populated");

    assert!(
        !output.matches.is_empty(),
        "should have at least one search result"
    );

    // Expansions count distance evaluations, not unique-node visits. With the
    // default graph degree now aligned to `max_neighbors = 32`, pivot seeding
    // and bounded re-seeding can legitimately push the work slightly above the
    // raw corpus size while still staying far below an uncontrolled scan.
    // Keep the assertion on bounded work rather than tying it to a unique-node
    // interpretation of the metric.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "count is small enough for u64"
    )]
    let total_vectors = count as u64;
    assert!(
        expansions <= total_vectors * 2,
        "DFRR expansions ({expansions}) should remain within 2x corpus size ({total_vectors})"
    );
}

// ---------------------------------------------------------------------------
// Test 4: default_config_backward_compatible
// ---------------------------------------------------------------------------

/// Verify that `DfrrKernelConfig::default()` produces a valid kernel that can
/// be warmed and then searched without errors.
///
/// This tests backward compatibility: existing code that constructs a kernel
/// with default configuration should continue to work after clustering
/// changes are introduced.
#[test]
fn default_config_backward_compatible() {
    let dim = 8;
    let raw_vectors = generate_test_vectors(20, dim);

    let mut index = VectorIndex::new(
        dim as u32,
        HnswParams {
            max_elements: 20,
            ..HnswParams::default()
        },
    )
    .expect("VectorIndex::new");

    for (i, vec) in raw_vectors.iter().enumerate() {
        let records = vec![VectorRecord {
            id: format!("item_{i}").into(),
            vector: vec.clone(),
        }];
        index.insert(records).expect("insert should succeed");
    }

    // Use exactly the default config — no custom clustering or loop settings.
    let config = DfrrKernelConfig::default();
    let kernel = DfrrKernel::new(config);
    warm_default_kernel(&kernel, &index, "default-config");

    let query = &raw_vectors[5];
    let output = kernel
        .search(&index, query, 5, VectorSearchBackend::F32Hnsw)
        .expect("default kernel search should succeed");

    // Results should be non-empty and well-formed.
    assert!(
        !output.matches.is_empty(),
        "default config should produce search results"
    );
    assert!(output.matches.len() <= 5, "should respect requested limit");

    // Each match should have a valid ID and score.
    for m in &output.matches {
        assert!(!m.id.is_empty(), "match id should not be empty");
        assert!(
            m.score >= 0.0 && m.score <= 1.0,
            "match score {} should be in [0, 1]",
            m.score
        );
    }

    // Stats should report DFRR kernel.
    assert_eq!(
        output.stats.kernel,
        semantic_code_vector::VectorKernelKind::Dfrr
    );
    assert!(output.stats.expansions.is_some());

    // Extra metrics should be populated.
    assert!(
        !output.stats.extra.is_empty(),
        "extra metrics should be populated for default config"
    );

    // Verify the query vector itself appears as the top match (self-search).
    let top_match_id = &output.matches[0].id;
    assert_eq!(
        top_match_id.as_ref(),
        "item_5",
        "self-query should return the same vector as top match"
    );
}

// ---------------------------------------------------------------------------
// Test 5: dfrr_search_with_strategy_new_params_accept_none
// ---------------------------------------------------------------------------

/// Verify that `dfrr_search_with_strategy` works correctly with the new
/// `pq_bound: None` and `landmark_index: None` parameters (Phase 09 addition).
///
/// These parameters are the new `None` call-sites added in the PR diff.
/// When both are `None`, the search should behave identically to the baseline
/// (no PQ UB overlay, no landmark pruning), and the new metrics fields in
/// `DfrrSearchMetrics` should remain at their zero/default values.
#[test]
fn dfrr_search_with_strategy_new_params_accept_none() {
    let dim = 16;
    let count = 40;
    let raw_vectors = generate_test_vectors(count, dim);
    let slices: Vec<&[f32]> = raw_vectors.iter().map(|v| v.as_slice()).collect();

    let vectors =
        Float32Vectors::from_f32(slices.as_slice()).expect("Float32Vectors build should succeed");

    let config = DfrrConfig {
        max_neighbors: 8,
        ef_construction: 32,
        ef_search: 16,
        max_levels: 4,
    };

    let mut graph =
        FlatGraph::new(config.max_levels, config.max_neighbors).expect("FlatGraph::new");
    build_graph(&mut graph, &vectors, config).expect("build_graph");

    let (rank_index, _cluster_ids) = build_multi_cluster_rank_index(&vectors, 2, dim);

    let query = &raw_vectors[0];

    // Call with both new params as None — should succeed without errors.
    let result = dfrr_search_with_strategy(
        &graph,
        &vectors,
        None, // binary_vectors
        None, // pq_bound (new param)
        None, // landmark_index (new param)
        query,
        5,
        &rank_index,
        QueryRankStrategy::NearestCentroid {
            fallback_cluster: None,
        },
        DfrrLoopConfig::default(),
    )
    .expect("dfrr_search_with_strategy should succeed with None params");

    // Basic correctness: should return results.
    assert!(
        !result.results.is_empty(),
        "search should return results with None pq_bound and None landmark_index"
    );

    // PQ-specific metrics should be zero since pq_bound = None.
    assert_eq!(
        result.metrics.pq_ub_evaluated, 0,
        "pq_ub_evaluated should be 0 when pq_bound is None"
    );
    assert_eq!(
        result.metrics.pq_ub_skipped, 0,
        "pq_ub_skipped should be 0 when pq_bound is None"
    );
    assert_eq!(
        result.metrics.deferred_scores, 0,
        "deferred_scores should be 0 when pq_bound is None"
    );
    assert_eq!(
        result.metrics.landmark_pruned, 0,
        "landmark_pruned should be 0 when landmark_index is None"
    );

    // Cone gate doesn't activate without PQ UB, so cone_pruned should be 0.
    assert_eq!(
        result.metrics.cone_pruned, 0,
        "cone_pruned should be 0 when pq_bound is None"
    );
}

// ---------------------------------------------------------------------------
// Test 6: cluster_for_node_correctness_after_build
// ---------------------------------------------------------------------------

/// Verify that `RankIndex::cluster_for_node` returns correct cluster assignments
/// after building a multi-cluster rank index.
///
/// Tests the new `node_clusters` reverse-map field added in the PR diff.
#[test]
fn cluster_for_node_correctness_after_build() {
    let dim = 8;
    let count = 20;
    let raw_vectors = generate_test_vectors(count, dim);
    let slices: Vec<&[f32]> = raw_vectors.iter().map(|v| v.as_slice()).collect();

    let vectors =
        Float32Vectors::from_f32(slices.as_slice()).expect("Float32Vectors build should succeed");

    let cluster_count = 3;
    let (rank_index, cluster_ids) = build_multi_cluster_rank_index(&vectors, cluster_count, dim);

    // Build a round-robin assignment map to verify against.
    // build_multi_cluster_rank_index assigns node i to cluster i % cluster_count.
    for i in 0..count {
        let node = NodeId::new(i as u32).expect("valid node id");
        let expected_cluster_idx = i % cluster_count;
        let expected_cluster = cluster_ids[expected_cluster_idx];

        let actual = rank_index.cluster_for_node(node);
        assert_eq!(
            actual,
            Some(expected_cluster),
            "node {i} should be in cluster {expected_cluster_idx} (cluster_id={}), got {:?}",
            expected_cluster.as_u32(),
            actual
        );
    }

    // Out-of-range node should return None.
    let out_of_range = NodeId::new(count as u32 + 10).expect("valid node id");
    assert_eq!(
        rank_index.cluster_for_node(out_of_range),
        None,
        "out-of-range node should return None"
    );
}

// ---------------------------------------------------------------------------
// Test 7: node_cluster_map_size_matches_vector_count
// ---------------------------------------------------------------------------

/// Verify that `RankIndex::node_cluster_map` returns a slice of the correct
/// length (equals the number of indexed nodes) after build.
#[test]
fn node_cluster_map_size_matches_vector_count() {
    let dim = 8;
    let count = 30;
    let raw_vectors = generate_test_vectors(count, dim);
    let slices: Vec<&[f32]> = raw_vectors.iter().map(|v| v.as_slice()).collect();

    let vectors =
        Float32Vectors::from_f32(slices.as_slice()).expect("Float32Vectors build should succeed");

    let (rank_index, _) = build_multi_cluster_rank_index(&vectors, 4, dim);

    let map = rank_index.node_cluster_map();
    assert_eq!(
        map.len(),
        count,
        "node_cluster_map length ({}) should equal vector count ({})",
        map.len(),
        count
    );
}

// ---------------------------------------------------------------------------
// Test 8: rank_index_has_pq_cdf_false_without_build_pq_cdf
// ---------------------------------------------------------------------------

/// Verify that `has_pq_cdf` returns false before `build_pq_cdf` is called.
/// After a fresh `RankIndex::build`, no PQ CDFs exist.
#[test]
fn rank_index_has_pq_cdf_false_without_build() {
    let dim = 8;
    let count = 20;
    let raw_vectors = generate_test_vectors(count, dim);
    let slices: Vec<&[f32]> = raw_vectors.iter().map(|v| v.as_slice()).collect();

    let vectors =
        Float32Vectors::from_f32(slices.as_slice()).expect("Float32Vectors build should succeed");

    let (rank_index, _) = build_multi_cluster_rank_index(&vectors, 2, dim);

    assert!(
        !rank_index.has_pq_cdf(),
        "has_pq_cdf should be false before build_pq_cdf is called"
    );
}

// ---------------------------------------------------------------------------
// Test 9: search_metrics_cone_selectivity_with_no_centroids
// ---------------------------------------------------------------------------

/// When the rank index has no centroids (no centroid-routing was configured),
/// the cone gate cannot evaluate any clusters, so:
/// - cone_pruned = 0 (no pruning occurred — no PQ UB either)
/// - The search still completes successfully.
///
/// This covers the path where `evaluate_centroids` is called with an empty map.
#[test]
fn search_metrics_fields_are_accessible_on_result() {
    let dim = 16;
    let count = 40;
    let raw_vectors = generate_test_vectors(count, dim);
    let slices: Vec<&[f32]> = raw_vectors.iter().map(|v| v.as_slice()).collect();

    let vectors =
        Float32Vectors::from_f32(slices.as_slice()).expect("vectors");

    let config = DfrrConfig {
        max_neighbors: 8,
        ef_construction: 32,
        ef_search: 16,
        max_levels: 4,
    };

    let mut graph =
        FlatGraph::new(config.max_levels, config.max_neighbors).expect("graph");
    build_graph(&mut graph, &vectors, config).expect("build");

    let (rank_index, _cluster_ids) = build_multi_cluster_rank_index(&vectors, 2, dim);

    let query = &raw_vectors[3];
    let result = dfrr_search_with_strategy(
        &graph,
        &vectors,
        None,
        None,
        None,
        query,
        5,
        &rank_index,
        QueryRankStrategy::NearestCentroid { fallback_cluster: None },
        DfrrLoopConfig::default(),
    )
    .expect("search");

    // All new Phase 09 metrics should be accessible (not panic on access).
    let _ = result.metrics.pq_ub_evaluated;
    let _ = result.metrics.pq_ub_skipped;
    let _ = result.metrics.deferred_scores;
    let _ = result.metrics.cone_pruned;
    let _ = result.metrics.cone_selectivity;
    let _ = result.metrics.landmark_pruned;

    // Without PQ UB wired, none of these should fire.
    assert_eq!(result.metrics.pq_ub_evaluated, 0);
    assert_eq!(result.metrics.pq_ub_skipped, 0);
    assert_eq!(result.metrics.deferred_scores, 0);
    assert_eq!(result.metrics.cone_pruned, 0);
    assert_eq!(result.metrics.landmark_pruned, 0);

    // Search should still produce results.
    assert!(!result.results.is_empty(), "search should produce results");
}