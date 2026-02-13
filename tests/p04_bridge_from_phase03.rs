//! Bridge tests validating Phase 03 DFRR outputs before Phase 04.

use semantic_code_dfrr_hnsw::{
    DFRR_SNAPSHOT_VERSION, FlatGraph, Float32Vectors, GraphError, SnapshotFiles, write_f32_snapshot,
};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

type TestResult = Result<(), Box<dyn std::error::Error>>;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn create(prefix: &str) -> std::io::Result<Self> {
        let path = unique_temp_path(prefix);
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        self.path.as_path()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn unique_temp_path(prefix: &str) -> PathBuf {
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("{prefix}-{pid}-{nanos}-{seq}"))
}

#[test]
fn p04_bt01_dfrr_hnsw_compiles_with_experimental_feature() -> TestResult {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| String::from("cargo"));
    let output = Command::new(&cargo)
        .arg("check")
        .arg("-p")
        .arg("semantic-code-dfrr-hnsw")
        .arg("--all-features")
        .arg("--quiet")
        .output()?;

    if output.status.success() {
        return Ok(());
    }

    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    Err(format!(
        "cargo check -p semantic-code-dfrr-hnsw --all-features failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    )
    .into())
}

#[test]
fn p04_bt02_flat_graph_storage_operates_correctly() -> Result<(), GraphError> {
    let mut graph = FlatGraph::new(3, 4)?;

    let node0 = graph.add_node()?;
    let node1 = graph.add_node()?;
    let node2 = graph.add_node()?;

    graph.level_mut(0)?.set_neighbor(node0, 0, Some(node1))?;
    graph.level_mut(0)?.set_neighbor(node0, 1, Some(node2))?;
    graph.level_mut(1)?.set_neighbor(node1, 0, Some(node2))?;
    graph.level_mut(2)?.set_neighbor(node2, 0, Some(node0))?;

    assert_eq!(graph.level_count(), 3);
    assert_eq!(graph.enterpoint(), Some(node0));
    assert_eq!(graph.level(0)?.node_count(), 3);
    assert_eq!(graph.level(1)?.node_count(), 3);
    assert_eq!(graph.level(2)?.node_count(), 3);
    assert_eq!(graph.level(0)?.neighbor(node0, 0)?, Some(node1));
    assert_eq!(graph.level(0)?.neighbor(node0, 1)?, Some(node2));
    assert_eq!(graph.level(1)?.neighbor(node1, 0)?, Some(node2));
    assert_eq!(graph.level(2)?.degree(node2)?, 1);
    assert_eq!(graph.level(2)?.degree(node0)?, 0);
    assert_eq!(node0.as_u32(), 0);
    assert_eq!(node1.as_u32(), 1);
    assert_eq!(node2.as_u32(), 2);
    assert!(graph.level(2)?.neighbor(node0, 0)?.is_none());
    Ok(())
}

#[test]
fn p04_bt03_snapshot_roundtrip_bridge() -> TestResult {
    let temp = TempDir::create("phase04-bridge-dfrr-snapshot")?;

    let mut graph = FlatGraph::new(2, 4)?;
    let node0 = graph.add_node()?;
    let node1 = graph.add_node()?;
    graph.level_mut(0)?.set_neighbor(node0, 0, Some(node1))?;

    let vectors = Float32Vectors::from_f32(&[
        vec![0.1_f32, 0.2_f32, 0.3_f32],
        vec![0.4_f32, 0.5_f32, 0.6_f32],
    ])?;
    let vector_metadata = vectors.metadata()?;
    let manifest = write_f32_snapshot(temp.path(), &graph, &vectors)?;
    let snapshot = SnapshotFiles::open(temp.path())?;
    let expected_graph_slots = manifest.node_count * manifest.level_count * manifest.max_neighbors;
    let expected_graph_bytes = u64::from(expected_graph_slots).saturating_mul(4);
    let expected_vector_bytes = u64::from(vector_metadata.vector_count)
        .saturating_mul(4)
        .saturating_mul(u64::from(manifest.dimension));

    assert_eq!(manifest.version, DFRR_SNAPSHOT_VERSION);
    assert_eq!(manifest.graph_bytes, expected_graph_bytes);
    assert_eq!(manifest.vector_bytes, expected_vector_bytes);
    assert_eq!(manifest.vector_bytes, vector_metadata.payload_bytes);
    assert_eq!(manifest.vector_count, vector_metadata.vector_count);
    assert_eq!(snapshot.manifest.graph_bytes, manifest.graph_bytes);
    assert_eq!(snapshot.manifest.vector_bytes, manifest.vector_bytes);
    assert_eq!(snapshot.manifest.version, manifest.version);
    assert_eq!(
        snapshot.graph_as_u32s()?.len(),
        usize::try_from(expected_graph_slots)?
    );

    assert_eq!(snapshot.manifest, manifest);
    Ok(())
}
