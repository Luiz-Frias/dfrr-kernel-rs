//! Integration tests for P05 Milestone 4 — Pivot Selection.

use semantic_code_dfrr_hnsw::{
    BucketedFrontier, ClusterAssignment, ClusterId, DfrrConfig, FlatGraph, Float32Vectors,
    FrontierConfig, NodeId, PivotConfig, RankIndex, build_graph, choose_pivots, seed_frontier,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn make_node(raw: u32) -> NodeId {
    NodeId::new(raw).unwrap_or_else(|e| panic!("invalid node id {raw}: {e}"))
}

fn make_cluster(raw: u32) -> ClusterId {
    ClusterId::new(raw).unwrap_or_else(|e| panic!("invalid cluster id {raw}: {e}"))
}

fn fixture() -> (FlatGraph, Float32Vectors, DfrrConfig) {
    let vectors = Float32Vectors::from_f32(&[
        vec![1.0_f32, 0.0, 0.0],
        vec![0.95, 0.20, 0.10],
        vec![0.0, 1.0, 0.0],
        vec![0.10, 0.90, 0.20],
        vec![0.0, 0.0, 1.0],
        vec![0.20, 0.10, 0.95],
    ])
    .unwrap_or_else(|e| panic!("fixture vectors: {e}"));

    let config = DfrrConfig {
        max_neighbors: 8,
        ef_construction: 32,
        ef_search: 12,
        max_levels: 4,
    };

    let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)
        .unwrap_or_else(|e| panic!("graph: {e}"));
    build_graph(&mut graph, &vectors, config).unwrap_or_else(|e| panic!("build: {e}"));

    (graph, vectors, config)
}

// P05.M4.08 — Integration test: pivots influence descent
#[test]
fn p05_m4_08_pivots_influence_descent() -> TestResult {
    let (graph, vectors, _) = fixture();
    let query = [0.95_f32, 0.05, 0.0];

    // Choose pivots for the base level
    let config = PivotConfig {
        pivot_count: 3,
        ..PivotConfig::default()
    };
    let pivots = choose_pivots(&query, &graph, &vectors, 0, config)?;

    assert!(!pivots.is_empty(), "should find at least one pivot");

    // The first pivot should be the node closest to the query.
    // Query is near [1.0, 0.0, 0.0] (node 0) or [0.95, 0.20, 0.10] (node 1).
    let first_pivot = pivots.first().map(|n| n.as_u32());
    assert!(
        first_pivot == Some(0) || first_pivot == Some(1),
        "first pivot should be near the query, got {first_pivot:?}"
    );

    // Different query should yield different pivots
    let query2 = [0.0_f32, 0.0, 1.0];
    let pivots2 = choose_pivots(&query2, &graph, &vectors, 0, config)?;
    let first_pivot2 = pivots2.first().map(|n| n.as_u32());

    // For Z-axis query, closest should be node 4 or 5
    assert!(
        first_pivot2 == Some(4) || first_pivot2 == Some(5),
        "Z-axis query pivot should be node 4 or 5, got {first_pivot2:?}"
    );

    Ok(())
}

// P05.M4.08 additional — pivots seed frontier correctly
#[test]
fn p05_m4_08_pivots_seed_frontier() -> TestResult {
    let (graph, vectors, _) = fixture();
    let query = [0.95_f32, 0.05, 0.0];

    let pivot_config = PivotConfig {
        pivot_count: 3,
        ..PivotConfig::default()
    };
    let pivots = choose_pivots(&query, &graph, &vectors, 0, pivot_config)?;

    // Build a rank index
    let c0 = make_cluster(0);
    let assignments: Vec<ClusterAssignment> = (0..6u32)
        .map(|i| ClusterAssignment {
            node: make_node(i),
            cluster: c0,
            #[allow(
                clippy::cast_precision_loss,
                reason = "test values small enough for exact f32"
            )]
            distance: i as f32 * 0.1,
        })
        .collect();
    let rank_index = RankIndex::build(&assignments)?;

    // Seed frontier from pivots
    let mut frontier = BucketedFrontier::new(FrontierConfig::default())?;
    seed_frontier(&mut frontier, &pivots, &query, &vectors, c0, &rank_index)?;

    // Frontier should have entries
    assert!(
        !frontier.is_empty(),
        "frontier should have entries after seeding"
    );
    assert!(
        frontier.len() <= pivots.len(),
        "frontier should have at most one entry per pivot"
    );

    Ok(())
}

// P05.M4.08 — pivots across multiple levels
#[test]
fn p05_m4_08_pivots_across_levels() -> TestResult {
    let (graph, vectors, config) = fixture();
    let query = [0.5_f32, 0.3, 0.2];
    let pivot_config = PivotConfig {
        pivot_count: 4,
        ..PivotConfig::default()
    };

    // Select pivots at each level
    for level in 0..config.max_levels {
        let pivots = choose_pivots(&query, &graph, &vectors, level, pivot_config)?;
        assert!(!pivots.is_empty(), "should find pivots at level {level}");
        assert!(
            pivots.len() <= pivot_config.pivot_count,
            "should not exceed pivot_count at level {level}"
        );
    }

    Ok(())
}
