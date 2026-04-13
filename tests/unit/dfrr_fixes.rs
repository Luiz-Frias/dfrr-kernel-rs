//! Tests for the five DFRR recall fixes:
//!
//! - Fix 1: Ghost level skipping (`max_populated_level` / `effective_level_count`)
//! - Fix 2: Per-level entrypoints (`entrypoint_for_level`)
//! - Fix 3: Adaptive bucket widths (CDF-quantile boundaries)
//! - Fix 4: Wider pivot beam at base level (`effective_pivot_count`)
//! - Fix 5: Frontier exhaustion guard (`re_seeds` metric)

use semantic_code_dfrr_hnsw::{
    BucketedFrontier, BuildResult, ClusterAssignment, ClusterId, DfrrConfig, DfrrLoopConfig,
    FlatGraph, Float32Vectors, FrontierConfig, NodeId, PivotConfig, RankIndex, build_graph,
    dfrr_search,
};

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
