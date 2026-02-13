//! Integration tests for `P04.M1` deterministic HNSW build behavior.

use semantic_code_dfrr_hnsw::{
    DfrrConfig, FlatGraph, Float32Vectors, NodeId, SnapshotFiles, VectorStore, build_graph,
    write_f32_snapshot,
};
use std::path::PathBuf;

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn temp_root() -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0_u128, |duration| duration.as_nanos());
    std::env::temp_dir().join(format!("dfrr_hnsw_p04_m1_integration_{nanos}"))
}

#[test]
fn p04_m1_11_build_graph_on_fixture_vectors() -> TestResult {
    let vectors = Float32Vectors::from_f32(&[
        vec![0.1_f32, 0.2_f32],
        vec![0.4_f32, 0.3_f32],
        vec![0.6_f32, 0.8_f32],
        vec![0.3_f32, 0.5_f32],
        vec![0.2_f32, 0.9_f32],
    ])?;
    let config = DfrrConfig {
        max_neighbors: 4,
        ef_construction: 16,
        ef_search: 10,
        max_levels: 4,
    };
    let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)?;
    let result = build_graph(&mut graph, &vectors, config)?;
    let vectors_len = vectors.len();

    assert_eq!(graph.level_count(), usize::from(config.max_levels));
    assert_eq!(result.node_levels().len(), vectors_len);

    let expected_degree_limit = config.max_neighbors as usize;
    for level in 0..config.max_levels {
        let layer = graph.level(level)?;
        assert_eq!(layer.node_count(), vectors_len);
        for node_index in 0..vectors_len {
            let node = NodeId::try_from_usize(node_index)?;
            assert!(layer.degree(node)? <= expected_degree_limit);
            assert_eq!(layer.neighbor_slice(node)?.len(), expected_degree_limit);
        }
    }

    let enterpoint = graph
        .enterpoint()
        .expect("build should initialize enterpoint");
    let max_level = config.max_levels.saturating_sub(1);
    assert!(usize::from(result.node_level(enterpoint)?) <= usize::from(max_level));

    Ok(())
}

#[test]
fn p04_m1_12_snapshot_after_build() -> TestResult {
    let vectors = Float32Vectors::from_f32(&[
        vec![0.1_f32, 0.2_f32, 0.3_f32],
        vec![0.4_f32, 0.5_f32, 0.6_f32],
        vec![0.7_f32, 0.8_f32, 0.9_f32],
    ])?;
    let config = DfrrConfig {
        max_neighbors: 4,
        ef_construction: 8,
        ef_search: 10,
        max_levels: 3,
    };
    let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)?;
    build_graph(&mut graph, &vectors, config)?;
    let root = temp_root();

    let manifest = write_f32_snapshot(&root, &graph, &vectors)?;
    let snapshot = SnapshotFiles::open(&root)?;
    let expected_graph_slots = u64::from(manifest.node_count)
        .saturating_mul(u64::from(manifest.level_count))
        .saturating_mul(u64::from(manifest.max_neighbors));
    let expected_graph_bytes = expected_graph_slots.saturating_mul(4);

    assert_eq!(manifest.version, snapshot.manifest.version);
    assert_eq!(snapshot.manifest.graph_bytes, expected_graph_bytes);
    assert_eq!(snapshot.manifest.vector_bytes, manifest.vector_bytes);
    assert_eq!(snapshot.manifest.node_count, manifest.node_count);
    assert_eq!(snapshot.manifest.level_count, manifest.level_count);

    let _ = snapshot.graph_as_u32s()?;
    std::fs::remove_dir_all(root)?;

    Ok(())
}
