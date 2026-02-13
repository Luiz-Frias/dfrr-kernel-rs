//! Integration tests for `P03.M4` snapshot behavior.

use semantic_code_dfrr_hnsw::snapshot::{
    GRAPH_FILE_NAME, SnapshotFiles, VECTORS_FILE_NAME, write_f32_snapshot, write_quantized_snapshot,
};
use semantic_code_dfrr_hnsw::{FlatGraph, Float32Vectors, QuantizedVectors, SnapshotError};
use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

type TestResult = Result<(), Box<dyn std::error::Error>>;

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_root() -> PathBuf {
    let mut path = std::env::temp_dir();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0_u128, |d| d.as_nanos());
    let process_id = std::process::id();
    let sequence = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    path.push(format!(
        "dfrr_hnsw_m4_integration_{process_id}_{nanos}_{sequence}"
    ));
    path
}

#[test]
fn p03_m4_11_snapshot_roundtrip_small_graph_quantized() -> TestResult {
    let mut graph = FlatGraph::new(2, 4)?;
    let node0 = graph.add_node()?;
    let node1 = graph.add_node()?;
    graph.level_mut(0)?.set_neighbor(node0, 0, Some(node1))?;
    graph.level_mut(1)?.set_neighbor(node1, 0, Some(node0))?;

    let vectors = QuantizedVectors::from_f32(&[
        vec![0.1_f32, 0.2_f32, 0.3_f32],
        vec![0.4_f32, 0.5_f32, 0.6_f32],
    ])?;
    let root = temp_root();

    let manifest = write_quantized_snapshot(&root, &graph, &vectors)?;
    let snapshot = SnapshotFiles::open(&root)?;
    let encoded = snapshot.graph_as_u32s()?;

    assert_eq!(manifest.version, 1);
    assert_eq!(manifest.node_count, 2);
    assert_eq!(encoded[0], node1.as_u32());
    assert_eq!(encoded[12], node0.as_u32());
    assert_eq!(
        snapshot.vector_payload().len(),
        manifest.vector_bytes as usize
    );

    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn p03_m4_12_snapshot_open_reports_checksum_mismatch_for_corrupt_payload() -> TestResult {
    let mut graph = FlatGraph::new(1, 4)?;
    let _node = graph.add_node()?;
    let vectors = Float32Vectors::from_f32(&[vec![0.1_f32, 0.2_f32, 0.3_f32]])?;
    let root = temp_root();

    write_f32_snapshot(&root, &graph, &vectors)?;

    let graph_path = root.join(GRAPH_FILE_NAME);
    let mut graph_bytes = fs::read(&graph_path)?;
    if let Some(first) = graph_bytes.first_mut() {
        *first = first.wrapping_add(1);
    }
    File::create(&graph_path)?.write_all(&graph_bytes)?;

    let result = SnapshotFiles::open(&root);
    assert!(matches!(
        result,
        Err(SnapshotError::ChecksumMismatch { .. })
    ));

    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn p03_m4_12_snapshot_open_reports_checksum_mismatch_for_vector_corruption() -> TestResult {
    let mut graph = FlatGraph::new(1, 4)?;
    let _node = graph.add_node()?;
    let vectors = Float32Vectors::from_f32(&[vec![0.1_f32, 0.2_f32, 0.3_f32]])?;
    let root = temp_root();

    write_f32_snapshot(&root, &graph, &vectors)?;
    let vectors_path = root.join(VECTORS_FILE_NAME);
    let mut vector_bytes = fs::read(&vectors_path)?;
    if let Some(first) = vector_bytes.first_mut() {
        *first = first.wrapping_add(1);
    }
    File::create(&vectors_path)?.write_all(&vector_bytes)?;

    let result = SnapshotFiles::open(&root);
    assert!(matches!(
        result,
        Err(SnapshotError::ChecksumMismatch { .. })
    ));

    fs::remove_dir_all(root)?;
    Ok(())
}
