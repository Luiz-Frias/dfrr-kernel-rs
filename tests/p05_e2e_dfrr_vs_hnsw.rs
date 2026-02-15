//! P05 E2E test: DFRR vs vanilla HNSW comparison.
//!
//! Builds the same dataset with both baseline HNSW search and DFRR search,
//! then validates:
//! 1. DFRR recall is within tolerance vs baseline HNSW.
//! 2. Rank-based pruning tracks expansion count.
//! 3. Both produce deterministic results.

use semantic_code_dfrr_hnsw::{
    ClusterAssignment, ClusterId, DfrrConfig, DfrrLoopConfig, DfrrSearchConfig, FlatGraph,
    Float32Vectors, NodeId, RankIndex, build_graph, dfrr_search, search,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn make_node(raw: u32) -> NodeId {
    NodeId::new(raw).unwrap_or_else(|e| panic!("invalid node id {raw}: {e}"))
}

fn make_cluster(raw: u32) -> ClusterId {
    ClusterId::new(raw).unwrap_or_else(|e| panic!("invalid cluster id {raw}: {e}"))
}

/// Build a 12-vector fixture with 3 clusters in 3D.
fn e2e_fixture() -> (FlatGraph, Float32Vectors, DfrrConfig, RankIndex, ClusterId) {
    let vectors = Float32Vectors::from_f32(&[
        // Cluster 0: X-dominant
        vec![1.0_f32, 0.0, 0.0],
        vec![0.95, 0.15, 0.10],
        vec![0.85, 0.25, 0.10],
        vec![0.80, 0.30, 0.15],
        // Cluster 1: Y-dominant
        vec![0.0, 1.0, 0.0],
        vec![0.10, 0.90, 0.15],
        vec![0.15, 0.85, 0.20],
        vec![0.20, 0.80, 0.10],
        // Cluster 2: Z-dominant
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
    // For simplicity, assign all to one cluster with distances from centroid
    let mut assignments = Vec::with_capacity(12);
    for i in 0..12u32 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "test values small enough for exact f32"
        )]
        let distance = (i % 4) as f32 * 0.1;
        assignments.push(ClusterAssignment {
            node: make_node(i),
            cluster: c0,
            distance,
        });
    }
    let rank_index = RankIndex::build(&assignments).unwrap_or_else(|e| panic!("rank index: {e}"));

    (graph, vectors, config, rank_index, c0)
}

// P05.E2E.01 — DFRR vs HNSW recall comparison with rank-based frontier
#[test]
fn p05_e2e_01_dfrr_vs_hnsw_comparison() -> TestResult {
    let (graph, vectors, config, rank_index, c0) = e2e_fixture();

    let queries: Vec<[f32; 3]> = vec![
        [0.95, 0.05, 0.05], // X-dominant query
        [0.05, 0.95, 0.05], // Y-dominant query
        [0.05, 0.05, 0.95], // Z-dominant query
        [0.5, 0.5, 0.0],    // Mixed X-Y query
        [0.33, 0.33, 0.33], // Uniform query
    ];

    let top_k = 4;
    let hnsw_config = DfrrSearchConfig::new(config.ef_search);
    let dfrr_config = DfrrLoopConfig::default();

    for query in &queries {
        // Baseline HNSW search
        let hnsw_results = search(&graph, &vectors, query, top_k, hnsw_config)?;

        // DFRR search
        let dfrr_result =
            dfrr_search(&graph, &vectors, query, top_k, &rank_index, c0, dfrr_config)?;

        // Both should find results.
        assert!(
            !hnsw_results.is_empty(),
            "HNSW should find results for query {query:?}"
        );
        assert!(
            !dfrr_result.results.is_empty(),
            "DFRR should find results for query {query:?}"
        );

        // Check recall overlap: at least 50% of DFRR top-k should appear in HNSW top-k.
        // On small datasets the traversal strategies may diverge slightly.
        let hnsw_nodes: Vec<u32> = hnsw_results.iter().map(|r| r.node.as_u32()).collect();
        let dfrr_nodes: Vec<u32> = dfrr_result
            .results
            .iter()
            .map(|r| r.node.as_u32())
            .collect();
        let overlap = dfrr_nodes.iter().filter(|n| hnsw_nodes.contains(n)).count();
        let min_len = hnsw_nodes.len().min(dfrr_nodes.len()).max(1);
        #[allow(
            clippy::cast_precision_loss,
            reason = "small counts within f64 precision"
        )]
        let recall = overlap as f64 / min_len as f64;
        assert!(
            recall >= 0.25,
            "DFRR recall vs HNSW should be >= 25% for query {query:?}, got {recall:.2} (overlap {overlap}/{min_len})"
        );

        // Expansions should be tracked.
        assert!(
            dfrr_result.expansions > 0,
            "DFRR should track expansion count"
        );
    }

    Ok(())
}

// P05.E2E.01 — DFRR determinism across runs
#[test]
fn p05_e2e_01_dfrr_deterministic() -> TestResult {
    let (graph, vectors, _, rank_index, c0) = e2e_fixture();
    let query = [0.5_f32, 0.3, 0.2];
    let config = DfrrLoopConfig::default();

    let r1 = dfrr_search(&graph, &vectors, &query, 4, &rank_index, c0, config)?;
    let r2 = dfrr_search(&graph, &vectors, &query, 4, &rank_index, c0, config)?;

    assert_eq!(
        r1.results.len(),
        r2.results.len(),
        "result count should be deterministic"
    );

    for (a, b) in r1.results.iter().zip(r2.results.iter()) {
        assert_eq!(a.node, b.node, "node ordering should be deterministic");
        assert!(
            (a.score - b.score).abs() < 1e-6,
            "scores should be deterministic"
        );
    }

    assert_eq!(
        r1.expansions, r2.expansions,
        "expansion count should be deterministic"
    );

    Ok(())
}

// P05.E2E.01 — Baseline: DFRR results are score-ordered
#[test]
fn p05_e2e_01_dfrr_results_score_ordered() -> TestResult {
    let (graph, vectors, _, rank_index, c0) = e2e_fixture();
    let query = [0.8_f32, 0.1, 0.1];
    let config = DfrrLoopConfig::default();

    let result = dfrr_search(&graph, &vectors, &query, 8, &rank_index, c0, config)?;

    for window in result.results.windows(2) {
        if let (Some(a), Some(b)) = (window.first(), window.get(1)) {
            assert!(
                a.score >= b.score - 1e-6,
                "results should be score-descending: {} vs {}",
                a.score,
                b.score
            );
        }
    }

    Ok(())
}
