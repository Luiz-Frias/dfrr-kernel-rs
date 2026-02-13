//! Integration tests for `P04.M3` memory-safety milestones.

use semantic_code_dfrr_hnsw::{
    FlatGraph, Float32Vectors, GraphError, NodeId, SnapshotError, SnapshotFiles, write_f32_snapshot,
};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn temp_root() -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0_u128, |duration| duration.as_nanos());
    let process_id = std::process::id();
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "dfrr_hnsw_p04_m3_integration_{process_id}_{nanos}_{sequence}"
    ))
}

#[test]
fn p04_m3_08_snapshot_open_reports_graph_size_mismatch() -> TestResult {
    let mut graph = FlatGraph::new(1, 4)?;
    let _ = graph.add_node()?;
    let vectors = Float32Vectors::from_f32(&[vec![0.1_f32, 0.2_f32, 0.3_f32]])?;
    let root = temp_root();

    write_f32_snapshot(&root, &graph, &vectors)?;
    let graph_path = root.join("graph.bin");

    let mut file = OpenOptions::new()
        .write(true)
        .truncate(true)
        .open(&graph_path)?;
    file.write_all(b"bad")?;

    let result = SnapshotFiles::open(&root);
    assert!(matches!(result, Err(SnapshotError::SizeMismatch { .. })));

    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn p04_m3_11_large_m_param_keeps_row_shape() -> TestResult {
    let max_neighbors = 64_u32;
    let levels = 3_u8;
    let mut graph = FlatGraph::new(levels, max_neighbors)?;
    let max_neighbors_usize = usize::try_from(max_neighbors)?;
    let node0 = graph.add_node()?;
    let node1 = graph.add_node()?;

    graph
        .level_mut(0)?
        .set_neighbor(node0, max_neighbors - 1, Some(node1))?;
    assert_eq!(
        graph.level(0)?.neighbor(node0, max_neighbors - 1)?,
        Some(node1)
    );

    for level in 0..levels {
        let row = graph.level(level)?.neighbor_slice(node0)?;
        assert_eq!(row.len(), max_neighbors_usize);
        assert_eq!(row[0], NodeId::SENTINEL_RAW);
        assert_eq!(row[1], NodeId::SENTINEL_RAW);

        if level == 0 {
            assert_eq!(row[usize::try_from(max_neighbors - 1)?], node1.as_u32());
        } else {
            assert_eq!(
                row[usize::try_from(max_neighbors - 1)?],
                NodeId::SENTINEL_RAW
            );
        }
    }

    Ok(())
}

#[test]
fn p04_m3_13_mmap_graph_rejects_invalid_level_and_slot_access() -> TestResult {
    let mut graph = FlatGraph::new(1, 4)?;
    let _ = graph.add_node()?;
    let vectors = Float32Vectors::from_f32(&[vec![0.1_f32, 0.2_f32]])?;

    let root = temp_root();
    write_f32_snapshot(&root, &graph, &vectors)?;
    let snapshot = SnapshotFiles::open(&root)?;
    let view = snapshot.graph_view(snapshot.manifest.node_count)?;

    assert!(matches!(
        view.neighbor(view.level_count(), NodeId::new(0)?, 0),
        Err(GraphError::InvalidLevel { .. })
    ));

    assert!(matches!(
        view.neighbor(0, NodeId::new(0)?, view.max_neighbors()),
        Err(GraphError::InvalidSlotIndex {
            slot,
            ..
        }) if slot == view.max_neighbors()
    ));

    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn p04_m3_12_mmap_graph_respects_max_elements_boundary() -> TestResult {
    let max_neighbors = 4_u32;
    let mut graph = FlatGraph::new(2, max_neighbors)?;
    let _ = graph.add_node()?;
    let _ = graph.add_node()?;
    let _ = graph.add_node()?;
    let vectors = Float32Vectors::from_f32(&[
        vec![0.1_f32, 0.2_f32],
        vec![0.3_f32, 0.4_f32],
        vec![0.5_f32, 0.6_f32],
    ])?;

    let root = temp_root();
    let manifest = write_f32_snapshot(&root, &graph, &vectors)?;
    let snapshot = SnapshotFiles::open(&root)?;

    assert_eq!(snapshot.manifest.node_count, manifest.node_count);
    let max_nodes = snapshot.manifest.node_count.saturating_sub(1);
    let result = snapshot.graph_view(max_nodes);
    assert!(matches!(result, Err(GraphError::MaxNodesExceeded { .. })));

    let view = snapshot.graph_view(manifest.node_count)?;
    let row = view.neighbor_row(0, NodeId::new(0)?)?;
    assert_eq!(row.len(), usize::try_from(max_neighbors)?);

    fs::remove_dir_all(root)?;
    Ok(())
}
