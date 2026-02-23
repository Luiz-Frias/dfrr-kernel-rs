//! Integration tests for `P04.M4` coverage milestone.

use semantic_code_dfrr_hnsw::{
    BuildResult, DfrrConfig, DfrrSearchConfig, FlatGraph, Float32Vectors, HnswBuilder, LevelGraph,
    NodeId, SearchError, SearchResult, SnapshotFiles, search, write_f32_snapshot,
};
use semantic_code_testkit::dfrr_fixtures::{
    DFRR_FIXTURE_DEFAULT_SEED, DFRR_FIXTURE_EF_CONSTRUCTION, DFRR_FIXTURE_EF_SEARCH,
    DFRR_FIXTURE_MAX_LEVELS, DFRR_FIXTURE_MAX_NEIGHBORS, DFRR_FIXTURE_SEED_LABEL,
    deterministic_seed, fixture_vectors,
};
use std::fs;
use std::io::Error;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

type TestResult = Result<(), Box<dyn std::error::Error>>;

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_root() -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0_u128, |duration| duration.as_nanos());
    let process_id = std::process::id();
    let sequence = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);

    std::env::temp_dir().join(format!(
        "dfrr_hnsw_p04_m4_integration_{process_id}_{nanos}_{sequence}"
    ))
}

fn fixture_config() -> DfrrConfig {
    DfrrConfig {
        max_neighbors: DFRR_FIXTURE_MAX_NEIGHBORS,
        ef_construction: DFRR_FIXTURE_EF_CONSTRUCTION,
        ef_search: DFRR_FIXTURE_EF_SEARCH,
        max_levels: DFRR_FIXTURE_MAX_LEVELS,
    }
}

fn build_fixture_graph(
    seed: u64,
) -> Result<(FlatGraph, Float32Vectors, BuildResult), Box<dyn std::error::Error>> {
    let config = fixture_config();
    let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)?;
    let vectors = Float32Vectors::from_f32(fixture_vectors())?;
    let builder = HnswBuilder::with_seed(config, seed)?;
    let result = builder.build(&mut graph, &vectors)?;
    Ok((graph, vectors, result))
}

fn result_nodes(results: &[SearchResult]) -> Vec<NodeId> {
    results.iter().map(|result| result.node).collect()
}

fn assert_graph_topology_matches(left: &FlatGraph, right: &FlatGraph) -> TestResult {
    assert_eq!(left.level_count(), right.level_count());
    for level in 0..left.level_count() {
        let level_u8 = u8::try_from(level)?;
        let left_level = left.level(level_u8)?;
        let right_level = right.level(level_u8)?;

        assert_eq!(left_level.node_count(), right_level.node_count());
        assert_eq!(left_level.max_neighbors(), right_level.max_neighbors());

        for node_index in 0..left_level.node_count() {
            let node = NodeId::try_from_usize(node_index)?;
            let left_row = left_level.neighbor_slice(node)?;
            let right_row = right_level.neighbor_slice(node)?;
            assert_eq!(left_row, right_row);
        }
    }

    Ok(())
}

fn graph_from_snapshot(snapshot: &SnapshotFiles) -> Result<FlatGraph, Box<dyn std::error::Error>> {
    let slots = snapshot.graph_as_u32s()?;
    let level_count = usize::try_from(snapshot.manifest.level_count)?;
    let node_count = usize::try_from(snapshot.manifest.node_count)?;
    let max_neighbors = usize::try_from(snapshot.manifest.max_neighbors)?;
    let slots_per_level = node_count.checked_mul(max_neighbors).ok_or_else(|| {
        Error::other("snapshot graph slot arithmetic overflow while reconstructing graph")
    })?;
    let expected_slots = level_count
        .checked_mul(slots_per_level)
        .ok_or_else(|| Error::other("snapshot graph total slot arithmetic overflow"))?;

    if slots.len() != expected_slots {
        return Err(Error::other(
            "snapshot graph payload slot count does not match manifest geometry",
        )
        .into());
    }

    let mut levels = Vec::with_capacity(level_count);
    for level in 0..level_count {
        let start = level
            .checked_mul(slots_per_level)
            .ok_or_else(|| Error::other("snapshot graph level-start overflow"))?;
        let end = start
            .checked_add(slots_per_level)
            .ok_or_else(|| Error::other("snapshot graph level-end overflow"))?;
        let adjacency = slots
            .get(start..end)
            .ok_or_else(|| Error::other("snapshot graph level slice missing"))?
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
        max_populated_level: None,
        level_entrypoints: None,
    })
}

#[test]
fn p04_m4_02_build_and_search_determinism() -> TestResult {
    let seed = deterministic_seed(DFRR_FIXTURE_SEED_LABEL);

    let (first_graph, first_vectors, first_result) = build_fixture_graph(seed)?;
    let (second_graph, second_vectors, second_result) = build_fixture_graph(seed)?;
    let query = fixture_vectors()[0].as_slice();
    let search_config = DfrrSearchConfig::new(DFRR_FIXTURE_EF_SEARCH);

    assert_eq!(first_result.node_levels(), second_result.node_levels());
    assert_graph_topology_matches(&first_graph, &second_graph)?;

    let first = search(&first_graph, &first_vectors, query, 3, search_config)?;
    let second = search(&second_graph, &second_vectors, query, 3, search_config)?;
    assert_eq!(result_nodes(&first), result_nodes(&second));
    Ok(())
}

#[test]
fn p04_m4_03_snapshot_roundtrip_and_search() -> TestResult {
    let (graph, vectors, _) = build_fixture_graph(DFRR_FIXTURE_DEFAULT_SEED)?;
    let query = fixture_vectors()[1].as_slice();
    let search_config = DfrrSearchConfig::new(DFRR_FIXTURE_EF_SEARCH);
    let pre = search(&graph, &vectors, query, 3, search_config)?;
    let root = temp_root();

    let manifest = write_f32_snapshot(&root, &graph, &vectors)?;
    let snapshot = SnapshotFiles::open(&root)?;
    let mut restored = graph_from_snapshot(&snapshot)?;

    if let Some(enterpoint) = graph.enterpoint() {
        restored.set_enterpoint(enterpoint)?;
    }

    let post = search(&restored, &vectors, query, 3, search_config)?;
    assert_eq!(
        manifest.node_count,
        u32::try_from(graph.level(0)?.node_count())?
    );
    assert_eq!(pre, post);

    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn p04_m4_04_degree_invariants_hold() -> TestResult {
    let (graph, _, _) = build_fixture_graph(DFRR_FIXTURE_DEFAULT_SEED)?;
    let max_neighbors = usize::try_from(DFRR_FIXTURE_MAX_NEIGHBORS)?;

    for level in 0..graph.level_count() {
        let level_graph = graph.level(u8::try_from(level)?)?;
        for raw in 0..level_graph.node_count() {
            let node = NodeId::try_from_usize(raw)?;
            assert!(level_graph.degree(node)? <= max_neighbors);
            assert_eq!(level_graph.neighbor_slice(node)?.len(), max_neighbors);
        }
    }

    Ok(())
}

#[test]
fn p04_m4_05_memmap_reload_works() -> TestResult {
    let (graph, vectors, _) = build_fixture_graph(DFRR_FIXTURE_DEFAULT_SEED)?;
    let root = temp_root();

    write_f32_snapshot(&root, &graph, &vectors)?;
    let snapshot = SnapshotFiles::open(&root)?;
    let view = snapshot.graph_view(snapshot.manifest.node_count)?;
    let expected_level_count = usize::try_from(snapshot.manifest.level_count)?;

    assert_eq!(view.level_count() as usize, expected_level_count);
    for level in 0..expected_level_count {
        let level_graph = graph.level(u8::try_from(level)?)?;
        for raw in 0..level_graph.node_count() {
            let node = NodeId::try_from_usize(raw)?;
            assert_eq!(
                view.neighbor_row(u8::try_from(level)?, node)?,
                level_graph.neighbor_slice(node)?.to_vec()
            );
        }
    }

    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn p04_m4_11_feature_gating_works() -> TestResult {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| String::from("cargo"));
    let output = Command::new(&cargo)
        .arg("check")
        .arg("-p")
        .arg("semantic-code-dfrr-hnsw")
        .arg("--features")
        .arg("semantic-code-vector/experimental")
        .arg("--quiet")
        .output()?;

    if output.status.success() {
        return Ok(());
    }

    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    Err(format!(
        "cargo check -p semantic-code-dfrr-hnsw --features semantic-code-vector/experimental failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    )
    .into())
}

#[test]
fn p04_m4_12_vector_length_mismatch_error() -> TestResult {
    let mut graph = FlatGraph::new(DFRR_FIXTURE_MAX_LEVELS, DFRR_FIXTURE_MAX_NEIGHBORS)?;
    let _ = graph.add_node()?;
    let vectors = Float32Vectors::from_f32(&[vec![0.1_f32, 0.2_f32, 0.3_f32]])?;
    let query = [0.1_f32, 0.2_f32];
    let error = search(
        &graph,
        &vectors,
        &query,
        1,
        DfrrSearchConfig::new(DFRR_FIXTURE_EF_SEARCH),
    )
    .expect_err("search must fail when query length differs from vector dimension");

    assert!(matches!(
        error,
        SearchError::DimensionMismatch {
            expected,
            found
        } if expected == 3 && found == 2
    ));
    Ok(())
}

#[test]
fn p04_m4_13_empty_graph_search() -> TestResult {
    let graph = FlatGraph::new(DFRR_FIXTURE_MAX_LEVELS, DFRR_FIXTURE_MAX_NEIGHBORS)?;
    let vectors = Float32Vectors::from_f32(&Vec::<Vec<f32>>::new())?;
    let query = [];
    let results = search(
        &graph,
        &vectors,
        &query,
        3,
        DfrrSearchConfig::new(DFRR_FIXTURE_EF_SEARCH),
    )?;

    assert!(results.is_empty());
    Ok(())
}

#[test]
fn p04_m4_14_insert_order_stability() -> TestResult {
    let mut graph = FlatGraph::new(DFRR_FIXTURE_MAX_LEVELS, DFRR_FIXTURE_MAX_NEIGHBORS)?;
    let expected_len = fixture_vectors().len();

    for index in 0..expected_len {
        let node = graph.add_node()?;
        assert_eq!(node, NodeId::try_from_usize(index)?);
    }

    let level = graph.level(0)?;
    assert_eq!(level.node_count(), expected_len);
    Ok(())
}
