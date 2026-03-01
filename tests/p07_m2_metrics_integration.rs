//! Integration tests for P07 Milestone 2 — DFRR search metrics.

use semantic_code_dfrr_hnsw::{
    ClusterAssignment, ClusterId, DfrrConfig, DfrrLoopConfig, DfrrSearchMetrics, FlatGraph,
    Float32Vectors, MaxIterations, NodeId, RankIndex, VectorStore, build_graph, dfrr_search,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn make_node(raw: u32) -> NodeId {
    NodeId::new(raw).unwrap_or_else(|e| panic!("invalid node id {raw}: {e}"))
}

fn make_cluster(raw: u32) -> ClusterId {
    ClusterId::new(raw).unwrap_or_else(|e| panic!("invalid cluster id {raw}: {e}"))
}

fn larger_fixture() -> (FlatGraph, Float32Vectors, DfrrConfig, RankIndex, ClusterId) {
    let vectors = Float32Vectors::from_f32(&[
        vec![1.0_f32, 0.0, 0.0],
        vec![0.95, 0.15, 0.10],
        vec![0.85, 0.25, 0.10],
        vec![0.80, 0.30, 0.15],
        vec![0.0, 1.0, 0.0],
        vec![0.10, 0.90, 0.15],
        vec![0.15, 0.85, 0.20],
        vec![0.20, 0.80, 0.10],
        vec![0.0, 0.0, 1.0],
        vec![0.10, 0.10, 0.90],
        vec![0.15, 0.15, 0.85],
        vec![0.10, 0.20, 0.80],
    ])
    .unwrap_or_else(|e| panic!("vectors: {e}"));

    let config = DfrrConfig {
        max_neighbors: 8,
        ef_construction: 32,
        ef_search: 16,
        max_levels: 4,
    };

    let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)
        .unwrap_or_else(|e| panic!("graph: {e}"));
    build_graph(&mut graph, &vectors, config).unwrap_or_else(|e| panic!("build: {e}"));

    let c0 = make_cluster(0);
    let assignments: Vec<ClusterAssignment> = (0..12u32)
        .map(|i| ClusterAssignment {
            node: make_node(i),
            cluster: c0,
            #[allow(
                clippy::cast_precision_loss,
                reason = "test values small enough for exact f32"
            )]
            distance: (i % 4) as f32 * 0.1,
        })
        .collect();
    let rank_index = RankIndex::build(&assignments).unwrap_or_else(|e| panic!("rank index: {e}"));

    (graph, vectors, config, rank_index, c0)
}

// P07.M2.07 — Metrics are included in results from a larger fixture
#[test]
fn p07_m2_07_metrics_included_in_results() -> TestResult {
    let (graph, vectors, _, rank_index, c0) = larger_fixture();
    let query = [0.9_f32, 0.1, 0.05];
    let config = DfrrLoopConfig::default();

    let result = dfrr_search(&graph, &vectors, &query, 4, &rank_index, c0, config)?;

    assert!(!result.results.is_empty(), "should produce results");
    let m = &result.metrics;
    assert!(m.expansions > 0, "expansions should be positive");
    assert!(m.levels_traversed > 0, "should traverse at least one level");
    assert_eq!(
        result.expansions, m.expansions,
        "legacy expansions field must mirror metrics.expansions"
    );
    assert!(
        m.peak_bucket_utilization >= 0.0 && m.peak_bucket_utilization <= 1.0,
        "utilization ratio should be in [0,1], got {}",
        m.peak_bucket_utilization
    );

    // With 12 vectors, the search should have meaningful work to do
    assert!(
        m.expansions >= vectors.len().min(4),
        "should expand at least as many nodes as top_k in a 12-node graph, got {}",
        m.expansions
    );

    Ok(())
}

// P07.M2.08 — Metrics are deterministic across repeated searches
#[test]
fn p07_m2_08_metrics_deterministic_across_runs() -> TestResult {
    let (graph, vectors, _, rank_index, c0) = larger_fixture();
    let config = DfrrLoopConfig::default();
    let queries: Vec<[f32; 3]> = vec![[0.95, 0.05, 0.05], [0.05, 0.95, 0.05], [0.33, 0.33, 0.33]];

    for query in &queries {
        let r1 = dfrr_search(&graph, &vectors, query, 4, &rank_index, c0, config)?;
        let r2 = dfrr_search(&graph, &vectors, query, 4, &rank_index, c0, config)?;

        assert_eq!(
            r1.metrics, r2.metrics,
            "metrics should be identical across runs for query {query:?}"
        );
        assert_eq!(
            r1.results.len(),
            r2.results.len(),
            "result count should be stable for query {query:?}"
        );
    }

    Ok(())
}

// P07.M2.13 — Metrics are always populated regardless of config
#[test]
fn p07_m2_13_metrics_always_populated() -> TestResult {
    let (graph, vectors, _, rank_index, c0) = larger_fixture();
    let query = [0.5_f32, 0.3, 0.2];

    let configs = vec![
        DfrrLoopConfig::default(),
        DfrrLoopConfig {
            max_iterations: MaxIterations::new_unchecked(1),
            ..DfrrLoopConfig::default()
        },
        DfrrLoopConfig {
            max_iterations: MaxIterations::new_unchecked(100),
            ..DfrrLoopConfig::default()
        },
    ];

    for config in configs {
        let result = dfrr_search(&graph, &vectors, &query, 4, &rank_index, c0, config)?;

        // Metrics struct should never be default when results exist
        if !result.results.is_empty() {
            assert_ne!(
                result.metrics,
                DfrrSearchMetrics::default(),
                "non-empty results must have non-default metrics (config: {config:?})"
            );
        }
        // expansions are always synced
        assert_eq!(result.expansions, result.metrics.expansions);
    }

    Ok(())
}
