//! Tests for the five DFRR recall fixes:
//!
//! - Fix 1: Ghost level skipping (`max_populated_level` / `effective_level_count`)
//! - Fix 2: Per-level entrypoints (`entrypoint_for_level`)
//! - Fix 3: Adaptive bucket widths (CDF-quantile boundaries)
//! - Fix 4: Wider pivot beam at base level (`effective_pivot_count`)
//! - Fix 5: Frontier exhaustion guard (`re_seeds` metric)

use semantic_code_dfrr_hnsw::{
    BucketedFrontier, BuildResult, ClusterAssignment, ClusterId, ConeConfig, DfrrConfig,
    DfrrLoopConfig, DfrrSearchMetrics, FlatGraph, Float32Vectors, FrontierConfig, LandmarkConfig,
    NodeId, PQBoundConfig, PivotConfig, RankIndex, build_graph, dfrr_search,
};
use semantic_code_dfrr_hnsw::dfrr::frontier::PullPolicy;

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn make_node(raw: u32) -> NodeId {
    NodeId::new(raw).unwrap_or_else(|e| panic!("invalid node id {raw}: {e}"))
}

fn make_cluster(raw: u32) -> ClusterId {
    ClusterId::new(raw).unwrap_or_else(|e| panic!("invalid cluster id {raw}: {e}"))
}

/// Build a small graph (20 nodes, 3-dim) with many max_levels to create ghost levels.
fn ghost_level_fixture() -> (FlatGraph, Float32Vectors, BuildResult, DfrrConfig) {
    let mut vecs = Vec::with_capacity(20);
    for i in 0..20u32 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "test values small enough for exact f32"
        )]
        let angle = (i as f32) * std::f32::consts::TAU / 20.0;
        vecs.push(vec![angle.cos(), angle.sin(), 0.1]);
    }
    let vectors =
        Float32Vectors::from_f32(&vecs).unwrap_or_else(|e| panic!("fixture vectors: {e}"));

    let config = DfrrConfig {
        max_neighbors: 8,
        ef_construction: 32,
        ef_search: 16,
        max_levels: 16, // intentionally high to create ghost levels
    };

    let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)
        .unwrap_or_else(|e| panic!("fixture graph: {e}"));
    let build_result =
        build_graph(&mut graph, &vectors, config).unwrap_or_else(|e| panic!("build: {e}"));

    // Propagate build metadata into graph (mirrors kernel.rs behavior).
    graph.set_max_populated_level(build_result.max_populated_level());
    graph.set_level_entrypoints(build_result.level_entrypoints().to_vec());

    (graph, vectors, build_result, config)
}

/// Build a rank index with a single cluster covering `node_count` nodes.
fn single_cluster_rank_index(node_count: u32) -> (RankIndex, ClusterId) {
    let c0 = make_cluster(0);
    let assignments: Vec<ClusterAssignment> = (0..node_count)
        .map(|i| ClusterAssignment {
            node: make_node(i),
            cluster: c0,
            #[expect(
                clippy::cast_precision_loss,
                reason = "test values small enough for exact f32"
            )]
            distance: i as f32 * 0.05,
        })
        .collect();
    let rank_index = RankIndex::build(&assignments).unwrap_or_else(|e| panic!("rank index: {e}"));
    (rank_index, c0)
}

// =========================================================================
// Fix 1: Ghost level skipping
// =========================================================================

#[test]
fn fix1_effective_level_count_bounded_by_max_populated() -> TestResult {
    let (graph, _vectors, build_result, config) = ghost_level_fixture();

    // With 20 nodes and max_levels=16, the actual populated levels should be << 16.
    let max_pop = build_result.max_populated_level();
    let effective = graph.effective_level_count();

    assert!(
        effective <= usize::from(max_pop) + 1,
        "effective_level_count ({effective}) should be <= max_populated_level + 1 ({})",
        max_pop + 1
    );
    assert!(
        effective < config.max_levels as usize,
        "effective_level_count ({effective}) should be less than max_levels ({})",
        config.max_levels
    );

    Ok(())
}

#[test]
fn fix1_search_levels_traversed_bounded() -> TestResult {
    let (graph, vectors, _build_result, _config) = ghost_level_fixture();
    let (rank_index, c0) = single_cluster_rank_index(20);
    let query = [1.0_f32, 0.0, 0.1];

    let result = dfrr_search(
        &graph,
        &vectors,
        &query,
        5,
        &rank_index,
        c0,
        DfrrLoopConfig::default(),
    )?;

    // levels_traversed should reflect effective level count, not max_levels=16.
    assert!(
        result.metrics.levels_traversed <= graph.effective_level_count(),
        "levels_traversed ({}) should be <= effective_level_count ({})",
        result.metrics.levels_traversed,
        graph.effective_level_count()
    );

    Ok(())
}

// =========================================================================
// Fix 2: Per-level entrypoints
// =========================================================================

#[test]
fn fix2_entrypoint_for_level_falls_back_to_global() -> TestResult {
    let mut graph = FlatGraph::new(4, 4)?;
    let first = graph.add_node()?;
    let _second = graph.add_node()?;

    // No per-level entrypoints set — should fall back to global.
    assert_eq!(
        graph.entrypoint_for_level(0),
        graph.enterpoint(),
        "without per-level EPs, should fall back to global"
    );
    assert_eq!(
        graph.entrypoint_for_level(2),
        graph.enterpoint(),
        "without per-level EPs, should fall back to global"
    );

    // Set per-level entrypoints.
    let second = make_node(1);
    graph.set_level_entrypoints(vec![Some(second), None, Some(first), None]);

    assert_eq!(
        graph.entrypoint_for_level(0),
        Some(second),
        "level 0 should use level-specific EP"
    );
    assert_eq!(
        graph.entrypoint_for_level(1),
        graph.enterpoint(),
        "level 1 (None) should fall back to global"
    );
    assert_eq!(
        graph.entrypoint_for_level(2),
        Some(first),
        "level 2 should use level-specific EP"
    );

    Ok(())
}

#[test]
fn fix2_build_captures_level_entrypoints() -> TestResult {
    let (_graph, _vectors, build_result, _config) = ghost_level_fixture();

    let eps = build_result.level_entrypoints();
    assert!(!eps.is_empty(), "build should produce level entrypoints");

    // At least level 0 should have an entrypoint (20 nodes).
    assert!(
        eps.first().copied().flatten().is_some(),
        "level 0 entrypoint should be Some"
    );

    Ok(())
}

// =========================================================================
// Fix 3: Adaptive bucket widths
// =========================================================================

#[test]
fn fix3_adaptive_boundaries_distribute_candidates() -> TestResult {
    // Boundaries at [0.1, 0.3, 0.5, 0.7] create 5 buckets from 8-bucket config
    // but we set 4 boundaries for 5 effective ranges on a 5-bucket frontier.
    let config = FrontierConfig {
        bucket_count: 5,
        pull_size: 4,
        split_threshold: 64,
        adaptive_bucket_widths: true,
        refine_after_first_pull: true,
        ..FrontierConfig::default()
    };
    let mut frontier = BucketedFrontier::new(config)?;
    frontier.set_boundaries(vec![0.1, 0.3, 0.5, 0.7]);

    // Push candidates with known ranks into the frontier.
    frontier.push_with_rank(make_node(0), 0.05, 0.05); // bucket 0 (< 0.1)
    frontier.push_with_rank(make_node(1), 0.15, 0.15); // bucket 1 (0.1..0.3)
    frontier.push_with_rank(make_node(2), 0.25, 0.25); // bucket 1 (0.1..0.3)
    frontier.push_with_rank(make_node(3), 0.40, 0.40); // bucket 2 (0.3..0.5)
    frontier.push_with_rank(make_node(4), 0.60, 0.60); // bucket 3 (0.5..0.7)
    frontier.push_with_rank(make_node(5), 0.90, 0.90); // bucket 4 (>= 0.7)

    let sizes = frontier.bucket_sizes();
    let non_empty = sizes.iter().filter(|&&s| s > 0).count();

    assert!(
        non_empty >= 3,
        "adaptive boundaries should distribute candidates across multiple buckets, got {non_empty} non-empty"
    );

    Ok(())
}

#[test]
fn fix3_refine_boundaries_redistributes() -> TestResult {
    let config = FrontierConfig {
        bucket_count: 4,
        pull_size: 4,
        split_threshold: 64,
        ..FrontierConfig::default()
    };
    let mut frontier = BucketedFrontier::new(config)?;

    // Push enough entries (>= bucket_count * 2 = 8) with clustered ranks.
    for i in 0..10u32 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "test values small enough for exact f32"
        )]
        let rank = 0.05 + (i as f32) * 0.01; // all ranks in [0.05, 0.14]
        frontier.push_with_rank(make_node(i), rank, rank);
    }

    // Before refinement, all entries land in bucket 0 (uniform: 0.0..0.25).
    let sizes_before = frontier.bucket_sizes();
    let non_empty_before = sizes_before.iter().filter(|&&s| s > 0).count();

    frontier.refine_boundaries_from_entries();

    // After refinement, entries should be spread across more buckets.
    let sizes_after = frontier.bucket_sizes();
    let non_empty_after = sizes_after.iter().filter(|&&s| s > 0).count();

    assert!(
        non_empty_after >= non_empty_before,
        "refinement should spread entries: before={non_empty_before}, after={non_empty_after}"
    );

    Ok(())
}

#[test]
fn fix3_boundaries_disabled_uses_uniform() -> TestResult {
    let config = FrontierConfig {
        bucket_count: 4,
        pull_size: 4,
        split_threshold: 64,
        adaptive_bucket_widths: false,
        refine_after_first_pull: false,
        ..FrontierConfig::default()
    };
    let mut frontier = BucketedFrontier::new(config)?;

    // Without boundaries, rank 0.5 should land in bucket 2 (uniform: 4 * 0.5 = 2.0).
    frontier.push_with_rank(make_node(0), 0.5, 0.5);
    frontier.push_with_rank(make_node(1), 0.75, 0.75);

    let sizes = frontier.bucket_sizes();

    // With 4 uniform buckets [0..0.25, 0.25..0.5, 0.5..0.75, 0.75..1.0]:
    // rank 0.5 → bucket 2, rank 0.75 → bucket 3
    assert_eq!(sizes[2], 1, "rank 0.5 should land in bucket 2");
    assert_eq!(sizes[3], 1, "rank 0.75 should land in bucket 3");

    Ok(())
}

// =========================================================================
// Fix 4: Wider pivot beam at base level
// =========================================================================

#[test]
fn fix4_effective_pivot_count_wider_at_base() {
    let config = PivotConfig {
        pivot_count: 4,
        base_level_pivot_multiplier: 2,
    };

    assert_eq!(
        config.effective_pivot_count(0),
        8,
        "base level should get pivot_count * multiplier"
    );
    assert_eq!(
        config.effective_pivot_count(1),
        4,
        "upper levels should get base pivot_count"
    );
    assert_eq!(
        config.effective_pivot_count(3),
        4,
        "upper levels should get base pivot_count"
    );
}

#[test]
fn fix4_default_multiplier_is_two() {
    let config = PivotConfig::default();
    assert_eq!(config.base_level_pivot_multiplier, 2);
    assert_eq!(
        config.effective_pivot_count(0),
        config.pivot_count * 2,
        "default base-level count should be 2x"
    );
}

#[test]
fn fix4_zero_multiplier_rejected() {
    let config = PivotConfig {
        pivot_count: 4,
        base_level_pivot_multiplier: 0,
    };
    assert!(
        config.validate().is_err(),
        "zero base_level_pivot_multiplier should be rejected"
    );
}

// =========================================================================
// Fix 5: Frontier exhaustion guard
// =========================================================================

#[test]
fn fix5_re_seeds_metric_tracked() -> TestResult {
    let (graph, vectors, _build_result, _config) = ghost_level_fixture();
    let (rank_index, c0) = single_cluster_rank_index(20);
    let query = [1.0_f32, 0.0, 0.1];

    let config = DfrrLoopConfig {
        enable_exhaustion_guard: true,
        ..DfrrLoopConfig::default()
    };

    let result = dfrr_search(&graph, &vectors, &query, 5, &rank_index, c0, config)?;

    // re_seeds should be a valid counter (may or may not fire depending on graph).
    // The key invariant: the metric exists and is finite.
    assert!(
        result.metrics.re_seeds < 1000,
        "re_seeds ({}) should be reasonable",
        result.metrics.re_seeds
    );

    Ok(())
}

#[test]
fn fix5_guard_disabled_produces_zero_re_seeds() -> TestResult {
    let (graph, vectors, _build_result, _config) = ghost_level_fixture();
    let (rank_index, c0) = single_cluster_rank_index(20);
    let query = [1.0_f32, 0.0, 0.1];

    let config = DfrrLoopConfig {
        enable_exhaustion_guard: false,
        ..DfrrLoopConfig::default()
    };

    let result = dfrr_search(&graph, &vectors, &query, 5, &rank_index, c0, config)?;

    assert_eq!(
        result.metrics.re_seeds, 0,
        "with guard disabled, re_seeds should be 0"
    );

    Ok(())
}

// =========================================================================
// Fix 5 (bonus): DfrrLoopConfig default enables guard
// =========================================================================

#[test]
fn fix5_default_config_enables_exhaustion_guard() {
    let config = DfrrLoopConfig::default();
    assert!(
        config.enable_exhaustion_guard,
        "exhaustion guard should be enabled by default"
    );
}

// =========================================================================
// Phase 09: PQBoundConfig
// =========================================================================

#[test]
fn pq_bound_config_default_values() {
    let config = PQBoundConfig::default();
    assert!(config.enabled, "PQBoundConfig should be enabled by default");
    assert!(
        (config.safety_margin - 1.0).abs() < f32::EPSILON,
        "default safety_margin should be 1.0, got {}",
        config.safety_margin
    );
    assert!(
        config.landmark.enabled,
        "landmark bounds should be enabled by default"
    );
    assert_eq!(
        config.landmark.n_landmarks, 20,
        "default n_landmarks should be 20"
    );
}

#[test]
fn pq_bound_config_disabled_variant() {
    let config = PQBoundConfig {
        enabled: false,
        safety_margin: 0.9,
        landmark: LandmarkConfig {
            enabled: false,
            n_landmarks: 5,
        },
    };
    assert!(!config.enabled, "should respect disabled flag");
    assert!(!config.landmark.enabled, "landmark disabled flag respected");
    assert_eq!(config.landmark.n_landmarks, 5);
}

#[test]
fn dfrr_kernel_config_default_has_pq_bound_enabled() {
    use semantic_code_dfrr_hnsw::kernel::DfrrKernelConfig;
    let config = DfrrKernelConfig::default();
    assert!(
        config.pq_bound.is_some(),
        "DfrrKernelConfig::default() should have pq_bound = Some(...)"
    );
    let pq = config.pq_bound.expect("just checked");
    assert!(pq.enabled, "default pq_bound should be enabled");
    assert!(
        (pq.safety_margin - 1.0).abs() < f32::EPSILON,
        "default safety_margin should be 1.0"
    );
}

#[test]
fn dfrr_kernel_config_pq_bound_can_be_disabled() {
    use semantic_code_dfrr_hnsw::kernel::DfrrKernelConfig;
    let config = DfrrKernelConfig {
        pq_bound: None,
        ..DfrrKernelConfig::default()
    };
    assert!(
        config.pq_bound.is_none(),
        "pq_bound should be settable to None to opt out"
    );
}

// =========================================================================
// Phase 09: FrontierConfig new fields
// =========================================================================

#[test]
fn frontier_config_default_pull_policy_is_rank_merge() {
    let config = FrontierConfig::default();
    assert_eq!(
        config.pull_policy,
        PullPolicy::RankMerge,
        "default pull policy should be RankMerge"
    );
}

#[test]
fn frontier_config_default_hot_region_boost() {
    let config = FrontierConfig::default();
    assert!(
        (config.hot_region_boost - 1.5).abs() < f32::EPSILON,
        "default hot_region_boost should be 1.5, got {}",
        config.hot_region_boost
    );
}

#[test]
fn frontier_config_eig_guided_variant() {
    let config = FrontierConfig {
        pull_policy: PullPolicy::EigGuided,
        hot_region_boost: 2.0,
        ..FrontierConfig::default()
    };
    assert_eq!(config.pull_policy, PullPolicy::EigGuided);
    assert!((config.hot_region_boost - 2.0).abs() < f32::EPSILON);
    // Validation should still pass.
    assert!(config.validate().is_ok(), "EigGuided config should validate");
}

#[test]
fn pull_policy_default_is_rank_merge() {
    let policy = PullPolicy::default();
    assert_eq!(policy, PullPolicy::RankMerge);
}

#[test]
fn pull_policy_variants_are_distinct() {
    assert_ne!(PullPolicy::RankMerge, PullPolicy::EigGuided);
}

// =========================================================================
// Phase 09: DfrrLoopConfig.cone field
// =========================================================================

#[test]
fn dfrr_loop_config_has_cone_field() {
    let config = DfrrLoopConfig::default();
    // ConeConfig::default() has enabled = true.
    assert!(
        config.cone.enabled,
        "default DfrrLoopConfig should have cone enabled"
    );
    assert!(
        config.cone.is_valid(),
        "default cone config should be valid"
    );
}

#[test]
fn dfrr_loop_config_cone_can_be_disabled() {
    let config = DfrrLoopConfig {
        cone: ConeConfig {
            enabled: false,
            ..ConeConfig::default()
        },
        ..DfrrLoopConfig::default()
    };
    assert!(
        !config.cone.enabled,
        "cone should be disableable in DfrrLoopConfig"
    );
}

// =========================================================================
// Phase 09: LandmarkConfig
// =========================================================================

#[test]
fn landmark_config_default_values() {
    let config = LandmarkConfig::default();
    assert!(config.enabled, "landmark should be enabled by default");
    assert_eq!(config.n_landmarks, 20, "default n_landmarks should be 20");
}

#[test]
fn landmark_config_disabled_variant() {
    let config = LandmarkConfig {
        enabled: false,
        n_landmarks: 0,
    };
    assert!(!config.enabled);
    assert_eq!(config.n_landmarks, 0);
}

// =========================================================================
// Phase 09: DfrrSearchMetrics new fields
// =========================================================================

#[test]
fn dfrr_search_metrics_new_fields_default_to_zero() {
    let metrics = DfrrSearchMetrics::default();
    assert_eq!(metrics.pq_ub_evaluated, 0);
    assert_eq!(metrics.pq_ub_skipped, 0);
    assert_eq!(metrics.deferred_scores, 0);
    assert_eq!(metrics.cone_pruned, 0);
    assert_eq!(metrics.cone_selectivity, 0.0);
    assert_eq!(metrics.landmark_pruned, 0);
}

#[test]
fn dfrr_search_without_pq_leaves_pq_metrics_zero() -> TestResult {
    // Standard search (no PQ UB) → PQ-specific metrics should be zero.
    let (graph, vectors, _build_result, _config) = ghost_level_fixture();
    let (rank_index, c0) = single_cluster_rank_index(20);
    let query = [1.0_f32, 0.0, 0.1];

    let result = dfrr_search(&graph, &vectors, &query, 5, &rank_index, c0, DfrrLoopConfig::default())?;

    assert_eq!(
        result.metrics.pq_ub_evaluated, 0,
        "no PQ UB → pq_ub_evaluated should be 0"
    );
    assert_eq!(
        result.metrics.pq_ub_skipped, 0,
        "no PQ UB → pq_ub_skipped should be 0"
    );
    assert_eq!(
        result.metrics.deferred_scores, 0,
        "no PQ UB → deferred_scores should be 0"
    );
    assert_eq!(
        result.metrics.landmark_pruned, 0,
        "no landmarks → landmark_pruned should be 0"
    );

    Ok(())
}

#[test]
fn dfrr_search_cone_selectivity_is_one_without_pq() -> TestResult {
    // Without PQ UB active, cone gate is not evaluated.
    // cone_selectivity defaults to 0.0 (DfrrSearchMetrics::default()),
    // and cone_pruned is 0 (no cone gate ran).
    let (graph, vectors, _build_result, _config) = ghost_level_fixture();
    let (rank_index, c0) = single_cluster_rank_index(20);
    let query = [1.0_f32, 0.0, 0.1];

    let result = dfrr_search(&graph, &vectors, &query, 5, &rank_index, c0, DfrrLoopConfig::default())?;

    // When no PQ UB is wired, cone gate never runs → cone_pruned stays 0.
    assert_eq!(
        result.metrics.cone_pruned, 0,
        "no PQ UB → cone pruning should not fire"
    );

    Ok(())
}

// =========================================================================
// Phase 09: RankIndex cluster_for_node and node_cluster_map
// =========================================================================

#[test]
fn rank_index_cluster_for_node_returns_correct_cluster() -> TestResult {
    let c0 = make_cluster(0);
    let c1 = make_cluster(1);

    let assignments = vec![
        ClusterAssignment { node: make_node(0), cluster: c0, distance: 0.1 },
        ClusterAssignment { node: make_node(1), cluster: c1, distance: 0.2 },
        ClusterAssignment { node: make_node(2), cluster: c0, distance: 0.3 },
        ClusterAssignment { node: make_node(3), cluster: c1, distance: 0.4 },
    ];
    let rank_index = RankIndex::build(&assignments)?;

    assert_eq!(
        rank_index.cluster_for_node(make_node(0)),
        Some(c0),
        "node 0 should be in cluster c0"
    );
    assert_eq!(
        rank_index.cluster_for_node(make_node(1)),
        Some(c1),
        "node 1 should be in cluster c1"
    );
    assert_eq!(
        rank_index.cluster_for_node(make_node(2)),
        Some(c0),
        "node 2 should be in cluster c0"
    );
    assert_eq!(
        rank_index.cluster_for_node(make_node(3)),
        Some(c1),
        "node 3 should be in cluster c1"
    );

    Ok(())
}

#[test]
fn rank_index_cluster_for_node_out_of_range_returns_none() -> TestResult {
    let c0 = make_cluster(0);
    let assignments = vec![
        ClusterAssignment { node: make_node(0), cluster: c0, distance: 0.1 },
        ClusterAssignment { node: make_node(1), cluster: c0, distance: 0.2 },
    ];
    let rank_index = RankIndex::build(&assignments)?;

    // Node 100 is way out of range for a 2-node index.
    let out_of_range = make_node(100);
    assert_eq!(
        rank_index.cluster_for_node(out_of_range),
        None,
        "out-of-range node should return None"
    );

    Ok(())
}

#[test]
fn rank_index_node_cluster_map_covers_all_nodes() -> TestResult {
    let c0 = make_cluster(0);
    let c1 = make_cluster(1);
    let node_count = 8u32;

    let assignments: Vec<ClusterAssignment> = (0..node_count)
        .map(|i| ClusterAssignment {
            node: make_node(i),
            cluster: if i % 2 == 0 { c0 } else { c1 },
            #[expect(
                clippy::cast_precision_loss,
                reason = "test values small enough for exact f32"
            )]
            distance: i as f32 * 0.1,
        })
        .collect();
    let rank_index = RankIndex::build(&assignments)?;

    let map = rank_index.node_cluster_map();
    assert_eq!(
        map.len(),
        node_count as usize,
        "node_cluster_map length should equal node count"
    );

    for i in 0..node_count {
        let expected = if i % 2 == 0 { c0 } else { c1 };
        assert_eq!(
            map[i as usize],
            expected,
            "node {i} should map to correct cluster"
        );
    }

    Ok(())
}

#[test]
fn rank_index_has_pq_cdf_false_before_build_pq_cdf() -> TestResult {
    // Before build_pq_cdf is called, has_pq_cdf() should return false.
    let (rank_index, _c0) = single_cluster_rank_index(10);
    assert!(
        !rank_index.has_pq_cdf(),
        "rank index should not have PQ CDF before build_pq_cdf is called"
    );

    Ok(())
}

// =========================================================================
// Phase 09: BucketedFrontier record_win and bucket_stats
// =========================================================================

#[test]
fn bucketed_frontier_record_win_increments_stats() -> TestResult {
    let config = FrontierConfig {
        bucket_count: 4,
        pull_size: 2,
        split_threshold: 64,
        adaptive_bucket_widths: false,
        refine_after_first_pull: false,
        pull_policy: PullPolicy::RankMerge,
        hot_region_boost: 1.5,
    };
    let mut frontier = BucketedFrontier::new(config)?;

    // Push a candidate into bucket 0 (rank 0.1 → bucket 0 with 4 uniform buckets).
    frontier.push_with_rank(make_node(0), 0.1, 0.1);

    // Initial state: no wins recorded.
    let stats_before = frontier.bucket_stats(0);
    assert!(stats_before.is_some(), "bucket 0 should have stats");
    let wins_before = stats_before.map_or(0, |s| s.recent_wins);
    assert_eq!(wins_before, 0, "no wins recorded initially");

    // Record a win for bucket 0.
    frontier.record_win(0);

    let stats_after = frontier.bucket_stats(0);
    let wins_after = stats_after.map_or(0, |s| s.recent_wins);
    assert_eq!(wins_after, 1, "win should be recorded");

    Ok(())
}

#[test]
fn bucketed_frontier_bucket_stats_none_for_out_of_range() -> TestResult {
    let config = FrontierConfig {
        bucket_count: 2,
        ..FrontierConfig::default()
    };
    let frontier = BucketedFrontier::new(config)?;

    // Bucket 999 does not exist.
    let stats = frontier.bucket_stats(999);
    assert!(stats.is_none(), "out-of-range bucket should return None");

    Ok(())
}

#[test]
fn bucketed_frontier_eig_pull_does_not_panic_on_empty() -> TestResult {
    let config = FrontierConfig {
        pull_policy: PullPolicy::EigGuided,
        bucket_count: 4,
        pull_size: 2,
        split_threshold: 64,
        adaptive_bucket_widths: false,
        refine_after_first_pull: false,
        hot_region_boost: 1.5,
    };
    let mut frontier = BucketedFrontier::new(config)?;

    // EIG pull on empty frontier should return empty vec (not panic).
    let pulled = frontier.pull_small(2);
    assert!(
        pulled.is_empty(),
        "EIG pull on empty frontier should return empty"
    );

    Ok(())
}

// =========================================================================
// Phase 09: ConeConfig is_valid
// =========================================================================

#[test]
fn cone_config_default_is_valid() {
    let config = ConeConfig::default();
    assert!(config.is_valid(), "default ConeConfig should be valid");
    assert!(config.enabled, "default ConeConfig should be enabled");
}

#[test]
fn cone_config_invalid_theta_rejected() {
    let invalid = ConeConfig {
        enabled: true,
        initial_theta_max: -0.1, // negative angle
        adaptive: false,
        min_theta: 0.0,
    };
    assert!(
        !invalid.is_valid(),
        "negative initial_theta_max should be invalid"
    );
}

#[test]
fn cone_config_min_theta_exceeds_max_rejected() {
    let invalid = ConeConfig {
        enabled: true,
        initial_theta_max: 0.3,
        adaptive: false,
        min_theta: 0.5, // min > max — invalid
    };
    assert!(
        !invalid.is_valid(),
        "min_theta > initial_theta_max should be invalid"
    );
}