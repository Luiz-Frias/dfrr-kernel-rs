//! Bridge tests validating Phase 04 outputs before Phase 05.

use semantic_code_dfrr_hnsw::{
    BuildResult, DfrrConfig, DfrrSearchConfig, FlatGraph, Float32Vectors, NodeId, VectorStore,
    build_graph, search,
};
type TestResult = Result<(), Box<dyn std::error::Error>>;

fn fixture_vectors() -> Float32Vectors {
    Float32Vectors::from_f32(&[
        vec![1.0_f32, 0.0, 0.0],
        vec![0.95, 0.20, 0.10],
        vec![0.0, 1.0, 0.0],
        vec![0.10, 0.90, 0.20],
        vec![0.0, 0.0, 1.0],
        vec![0.20, 0.10, 0.95],
    ])
    .unwrap_or_else(|e| panic!("fixture vectors: {e}"))
}

fn fixture_config() -> DfrrConfig {
    DfrrConfig {
        max_neighbors: 8,
        ef_construction: 32,
        ef_search: 12,
        max_levels: 4,
    }
}

fn build_fixture_graph() -> (FlatGraph, Float32Vectors, DfrrConfig, BuildResult) {
    let vectors = fixture_vectors();
    let config = fixture_config();
    let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)
        .unwrap_or_else(|e| panic!("graph: {e}"));
    let build = build_graph(&mut graph, &vectors, config).unwrap_or_else(|e| panic!("build: {e}"));
    (graph, vectors, config, build)
}

// P05.BT.01 — Validate Phase 04 HNSW build produces valid graph
#[test]
fn p05_bt01_hnsw_build_produces_valid_graph() -> TestResult {
    let (graph, vectors, config, build) = build_fixture_graph();
    let base = graph.level(0)?;

    assert_eq!(base.node_count(), vectors.len());
    assert_eq!(graph.level_count(), usize::from(config.max_levels));
    assert!(graph.enterpoint().is_some());

    let max_n = config.max_neighbors as usize;
    for node_idx in 0..base.node_count() {
        let node = NodeId::try_from_usize(node_idx)?;
        let degree = base.degree(node)?;
        assert!(
            degree <= max_n,
            "node {node_idx} degree {degree} exceeds max {max_n}"
        );
    }

    assert_eq!(build.node_levels().len(), vectors.len());

    for from_idx in 0..base.node_count() {
        let from = NodeId::try_from_usize(from_idx)?;
        for to in base.active_neighbors(from)? {
            let reverse = base.active_neighbors(to)?;
            assert!(
                reverse.contains(&from),
                "missing reverse edge: {from:?} -> {to:?}"
            );
        }
    }

    Ok(())
}

// P05.BT.02 — Validate Phase 04 baseline search returns correct results
#[test]
fn p05_bt02_baseline_search_returns_correct_results() -> TestResult {
    let (graph, vectors, config, _) = build_fixture_graph();

    let query = [1.0_f32, 0.0, 0.0];
    let results = search(
        &graph,
        &vectors,
        &query,
        3,
        DfrrSearchConfig::new(config.ef_search),
    )?;

    assert!(!results.is_empty());
    let top = results.first().map(|r| r.node.as_u32());
    assert_eq!(top, Some(0), "top result should be exact match node 0");

    for window in results.windows(2) {
        let a = &window[0];
        let b = &window[1];
        assert!(
            a.score >= b.score - 1e-6,
            "results should be score-descending"
        );
    }

    let query2 = [0.0_f32, 1.0, 0.0];
    let results2 = search(
        &graph,
        &vectors,
        &query2,
        2,
        DfrrSearchConfig::new(config.ef_search),
    )?;
    let top2 = results2.first().map(|r| r.node.as_u32());
    assert_eq!(
        top2,
        Some(2),
        "top result should be node 2 for Y-axis query"
    );

    Ok(())
}

// P05.BT.03 — Validate Phase 04 memory safety hardening is in place
#[test]
fn p05_bt03_memory_safety_hardening() -> TestResult {
    let (graph, vectors, config, _) = build_fixture_graph();

    let temp = tempfile::Builder::new().prefix("p05-bt03").tempdir()?;
    let manifest = semantic_code_dfrr_hnsw::write_f32_snapshot(temp.path(), &graph, &vectors)?;

    #[allow(
        clippy::cast_possible_truncation,
        reason = "fixture vector count fits in u32"
    )]
    let expected_node_count = vectors.len() as u32;
    assert_eq!(manifest.node_count, expected_node_count);
    assert_eq!(manifest.level_count, u32::from(config.max_levels));
    assert_eq!(manifest.max_neighbors, config.max_neighbors);
    assert_eq!(
        manifest.version,
        semantic_code_dfrr_hnsw::DFRR_SNAPSHOT_VERSION
    );

    let snapshot = semantic_code_dfrr_hnsw::SnapshotFiles::open(temp.path())?;
    assert_eq!(snapshot.manifest, manifest);

    let expected_slots = u64::from(manifest.node_count)
        * u64::from(manifest.level_count)
        * u64::from(manifest.max_neighbors);
    let graph_u32s = snapshot.graph_as_u32s()?;
    assert_eq!(graph_u32s.len(), expected_slots as usize);

    // Boundary checks: typed errors on invalid access.
    let invalid_node = NodeId::new(99)?;
    let base = graph.level(0)?;
    assert!(base.neighbor_slice(invalid_node).is_err());
    assert!(graph.level(config.max_levels).is_err());

    Ok(())
}
