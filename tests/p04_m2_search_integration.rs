//! Integration tests for `P04.M2` baseline search behavior.

use hnsw_rs::prelude::{DistCosine, Hnsw};
use semantic_code_dfrr_hnsw::{
    DfrrConfig, DfrrSearchConfig, FlatGraph, Float32Vectors, LevelGraph, NodeId, SearchResult,
    SnapshotFiles, VectorStoreFormat, build_graph, search, write_f32_snapshot,
};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

type TestResult = Result<(), Box<dyn std::error::Error>>;

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn fixture() -> Result<(FlatGraph, Vec<Vec<f32>>, Float32Vectors), Box<dyn std::error::Error>> {
    let vectors = vec![
        vec![1.0_f32, 0.0_f32, 0.0_f32],
        vec![0.0_f32, 1.0_f32, 0.0_f32],
        vec![0.0_f32, 0.0_f32, 1.0_f32],
        vec![0.71_f32, 0.70_f32, 0.05_f32],
    ];
    let storage = Float32Vectors::from_f32(&vectors)?;
    let config = DfrrConfig {
        max_neighbors: 8,
        ef_construction: 32,
        ef_search: 12,
        max_levels: 4,
    };
    let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)?;
    build_graph(&mut graph, &storage, config)?;
    Ok((graph, vectors, storage))
}

fn temp_root() -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0_u128, |duration| duration.as_nanos());
    let process_id = std::process::id();
    let sequence = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "dfrr_hnsw_p04_m2_integration_{process_id}_{nanos}_{sequence}"
    ))
}

fn hnsw_rs_top_nodes(
    vectors: &[Vec<f32>],
    query: &[f32],
    top_k: usize,
    max_neighbors: u32,
    ef_search: u32,
) -> Result<Vec<NodeId>, Box<dyn std::error::Error>> {
    let index = Hnsw::new(
        usize::try_from(max_neighbors)?,
        vectors.len().max(1),
        4,
        usize::try_from(ef_search)?,
        DistCosine,
    );
    for (node, vector) in vectors.iter().enumerate() {
        index.insert((vector.as_slice(), node));
    }

    let requested = top_k.max(1);
    let mut ids = Vec::new();
    for neighbour in index.search(query, requested, usize::try_from(ef_search)?) {
        ids.push(NodeId::try_from(neighbour.d_id)?);
        if ids.len() == top_k {
            break;
        }
    }
    Ok(ids)
}

fn graph_from_snapshot(snapshot: &SnapshotFiles) -> Result<FlatGraph, Box<dyn std::error::Error>> {
    let slots = snapshot.graph_as_u32s()?;
    let level_count = usize::try_from(snapshot.manifest.level_count)?;
    let node_count = usize::try_from(snapshot.manifest.node_count)?;
    let max_neighbors = usize::try_from(snapshot.manifest.max_neighbors)?;
    let slots_per_level = node_count
        .checked_mul(max_neighbors)
        .ok_or("snapshot graph slots overflow")?;
    let expected_slots = level_count
        .checked_mul(slots_per_level)
        .ok_or("snapshot graph layout overflow")?;
    if slots.len() != expected_slots {
        return Err("snapshot graph slot count mismatch".into());
    }

    let mut levels = Vec::with_capacity(level_count);
    for level in 0..level_count {
        let start = level
            .checked_mul(slots_per_level)
            .ok_or("snapshot level start overflow")?;
        let end = start
            .checked_add(slots_per_level)
            .ok_or("snapshot level end overflow")?;
        let adjacency = slots
            .get(start..end)
            .ok_or("snapshot level slice missing")?
            .to_vec();
        levels.push(LevelGraph {
            level: u8::try_from(level)?,
            max_neighbors: snapshot.manifest.max_neighbors,
            adjacency,
        });
    }

    Ok(FlatGraph {
        levels,
        enterpoint: None,
    })
}

fn float_vectors_from_snapshot(
    snapshot: &SnapshotFiles,
) -> Result<Float32Vectors, Box<dyn std::error::Error>> {
    if snapshot.manifest.vector_format != VectorStoreFormat::F32 {
        return Err("snapshot is not F32 vector format".into());
    }

    let vector_count = usize::try_from(snapshot.manifest.vector_count)?;
    let dimension = usize::try_from(snapshot.manifest.dimension)?;
    let stride = dimension
        .checked_mul(4)
        .ok_or("snapshot vector stride overflow")?;
    let expected = vector_count
        .checked_mul(stride)
        .ok_or("snapshot vector payload size overflow")?;
    let payload = snapshot.vector_payload();
    if payload.len() != expected {
        return Err("snapshot vector payload size mismatch".into());
    }

    let mut rows = Vec::with_capacity(vector_count);
    for chunk in payload.chunks_exact(stride) {
        let mut row = Vec::with_capacity(dimension);
        for raw in chunk.chunks_exact(4) {
            row.push(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]));
        }
        rows.push(row);
    }

    Float32Vectors::from_f32(&rows).map_err(Into::into)
}

fn result_nodes(results: &[SearchResult]) -> Vec<NodeId> {
    results.iter().map(|result| result.node).collect()
}

#[test]
fn p04_m2_10_search_matches_hnsw_rs_baseline() -> TestResult {
    let (graph, vectors, storage) = fixture()?;
    let query = [0.95_f32, 0.06_f32, 0.04_f32];
    let search_config = DfrrSearchConfig::new(12);
    let top_k = 2_usize;

    let expected = hnsw_rs_top_nodes(&vectors, &query, top_k, 8, 12)?;
    let actual = result_nodes(&search(&graph, &storage, &query, top_k, search_config)?);

    assert_eq!(actual, expected, "hnsw_rs baseline mismatch");
    Ok(())
}

#[test]
fn p04_m2_11_search_after_snapshot_reload() -> TestResult {
    let (graph, _vector_rows, storage) = fixture()?;
    let query = [0.95_f32, 0.06_f32, 0.04_f32];
    let search_config = DfrrSearchConfig::new(12);
    let top_k = 3_usize;

    let pre = result_nodes(&search(&graph, &storage, &query, top_k, search_config)?);

    let root = temp_root();
    write_f32_snapshot(&root, &graph, &storage)?;
    let snapshot = SnapshotFiles::open(&root)?;
    let mut restored = graph_from_snapshot(&snapshot)?;
    if let Some(entrypoint) = graph.enterpoint() {
        restored.set_enterpoint(entrypoint)?;
    }
    let restored_vectors = float_vectors_from_snapshot(&snapshot)?;
    let post = result_nodes(&search(
        &restored,
        &restored_vectors,
        &query,
        top_k,
        search_config,
    )?);

    assert_eq!(post, pre, "search results changed after snapshot reload");

    fs::remove_dir_all(root)?;
    Ok(())
}
