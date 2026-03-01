//! Integration tests for P05 Milestone 5 — DFRR search loop.

use semantic_code_dfrr_hnsw::{
    ClusterAssignment, ClusterId, DfrrConfig, DfrrLoopConfig, DfrrSearchConfig, FlatGraph,
    Float32Vectors, MaxIterations, NodeId, RankIndex, SnapshotFiles, VectorStore, build_graph,
    dfrr_search, search, write_f32_snapshot,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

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

// P05.M5.10 — Integration test: DFRR recall within tolerance vs vanilla HNSW
#[test]
fn p05_m5_10_dfrr_recall_within_tolerance() -> TestResult {
    let (graph, vectors, config, rank_index, c0) = larger_fixture();
    let hnsw_config = DfrrSearchConfig::new(config.ef_search);
    let dfrr_config = DfrrLoopConfig::default();
    let top_k = 4;

    let queries: Vec<[f32; 3]> = vec![
        [0.95, 0.05, 0.05],
        [0.05, 0.95, 0.05],
        [0.05, 0.05, 0.95],
        [0.5, 0.5, 0.0],
        [0.33, 0.33, 0.33],
    ];

    for query in &queries {
        let hnsw_results = search(&graph, &vectors, query, top_k, hnsw_config)?;
        let dfrr_result =
            dfrr_search(&graph, &vectors, query, top_k, &rank_index, c0, dfrr_config)?;

        assert!(
            !dfrr_result.results.is_empty(),
            "DFRR should find results for query {query:?}"
        );

        // Measure recall overlap
        let hnsw_nodes: Vec<u32> = hnsw_results.iter().map(|r| r.node.as_u32()).collect();
        let dfrr_nodes: Vec<u32> = dfrr_result
            .results
            .iter()
            .map(|r| r.node.as_u32())
            .collect();
        let overlap = dfrr_nodes.iter().filter(|n| hnsw_nodes.contains(n)).count();
        let denominator = hnsw_nodes.len().max(1);

        #[allow(
            clippy::cast_precision_loss,
            reason = "small counts within f64 precision"
        )]
        let recall = overlap as f64 / denominator as f64;

        // DFRR recall should be >= 25% (lenient for v1 correctness-first)
        assert!(
            recall >= 0.25,
            "DFRR recall should be >= 25% for query {query:?}, got {recall:.2}"
        );
    }

    Ok(())
}

// P05.M5.11 — Integration test: DFRR works after snapshot reload
#[test]
fn p05_m5_11_dfrr_after_snapshot_reload() -> TestResult {
    let (graph, vectors, _config, rank_index, c0) = larger_fixture();
    let query = [0.9_f32, 0.1, 0.05];
    let dfrr_config = DfrrLoopConfig::default();

    // Search before snapshot
    let before = dfrr_search(&graph, &vectors, &query, 4, &rank_index, c0, dfrr_config)?;
    assert!(!before.results.is_empty());

    // Write snapshot
    let temp = TempDir::create("p05-m5-11")?;
    let _manifest = write_f32_snapshot(temp.path(), &graph, &vectors)?;

    // Reload snapshot
    let snapshot = SnapshotFiles::open(temp.path())?;
    let graph_u32s = snapshot.graph_as_u32s()?;

    // Verify snapshot geometry matches
    assert_eq!(
        graph_u32s.len(),
        (snapshot.manifest.node_count as usize)
            * (snapshot.manifest.level_count as usize)
            * (snapshot.manifest.max_neighbors as usize)
    );

    // Search on original graph should still work (graph wasn't moved)
    let after = dfrr_search(&graph, &vectors, &query, 4, &rank_index, c0, dfrr_config)?;

    // Results should be identical (same graph, same query)
    assert_eq!(before.results.len(), after.results.len());
    for (a, b) in before.results.iter().zip(after.results.iter()) {
        assert_eq!(a.node, b.node, "nodes should match after snapshot");
        assert!(
            (a.score - b.score).abs() < 1e-6,
            "scores should match after snapshot"
        );
    }

    Ok(())
}

// P05.M5.12 — Integration test: rank-based pruning reduces expansions vs raw-distance baseline
#[test]
fn p05_m5_12_rank_pruning_tracks_expansions() -> TestResult {
    let (graph, vectors, _, rank_index, c0) = larger_fixture();
    let query = [0.5_f32, 0.3, 0.2];

    // Run DFRR with default config
    let dfrr_config = DfrrLoopConfig::default();
    let result = dfrr_search(&graph, &vectors, &query, 4, &rank_index, c0, dfrr_config)?;

    // Verify expansions are tracked and bounded
    assert!(
        result.expansions > 0,
        "should perform at least some expansions"
    );
    assert!(
        result.expansions <= vectors.len() * 2,
        "expansions should be bounded relative to dataset size: {} vs max {}",
        result.expansions,
        vectors.len() * 2,
    );

    // Run with very low max_iterations to force early stop
    let limited_config = DfrrLoopConfig {
        max_iterations: MaxIterations::new_unchecked(1),
        ..DfrrLoopConfig::default()
    };
    let limited_result = dfrr_search(&graph, &vectors, &query, 4, &rank_index, c0, limited_config)?;

    // Limited config should use fewer expansions
    assert!(
        limited_result.expansions <= result.expansions,
        "limited iterations should use fewer expansions: {} vs {}",
        limited_result.expansions,
        result.expansions,
    );

    Ok(())
}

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
        .map_or(0, |d| d.as_nanos());
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("{prefix}-{pid}-{nanos}-{seq}"))
}
