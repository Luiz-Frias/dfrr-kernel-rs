//! Bridge tests validating Phase 05 outputs before Phase 06.
//!
//! P06.BT.01 — Rank-based frontier operates correctly.
//! P06.BT.02 — IndexState staging/ready transitions work.
//! P06.BT.03 — DFRR loop search results meet recall tolerance.

use semantic_code_dfrr_hnsw::{
    BucketedFrontier, ClusterAssignment, ClusterId, DfrrConfig, DfrrLoopConfig, DfrrSearchConfig,
    FlatGraph, Float32Vectors, FrontierConfig, IndexState, NodeId, PromoteConfig, RankIndex,
    build_graph, dfrr_search, search,
};
use std::collections::HashSet;
use tokio::time::{Duration, sleep};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn make_node(raw: u32) -> NodeId {
    NodeId::new(raw).unwrap_or_else(|e| panic!("invalid node id {raw}: {e}"))
}

fn make_cluster(raw: u32) -> ClusterId {
    ClusterId::new(raw).unwrap_or_else(|e| panic!("invalid cluster id {raw}: {e}"))
}

/// 12-vector fixture with 3 clusters in 3D.
fn fixture_vectors() -> Float32Vectors {
    Float32Vectors::from_f32(&[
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
    .unwrap_or_else(|e| panic!("fixture vectors: {e}"))
}

fn fixture_config() -> DfrrConfig {
    DfrrConfig {
        max_neighbors: 8,
        ef_construction: 32,
        ef_search: 16,
        max_levels: 4,
    }
}

/// Build a rank index with 3 clusters (4 nodes each), distances derived from
/// node position within each cluster.
fn fixture_rank_index() -> (RankIndex, ClusterId) {
    let c0 = make_cluster(0);
    let c1 = make_cluster(1);
    let c2 = make_cluster(2);

    let mut assignments = Vec::with_capacity(12);
    for i in 0..4u32 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "test values small enough for exact f32"
        )]
        let distance = i as f32 * 0.1;
        assignments.push(ClusterAssignment {
            node: make_node(i),
            cluster: c0,
            distance,
        });
    }
    for i in 4..8u32 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "test values small enough for exact f32"
        )]
        let distance = (i - 4) as f32 * 0.12;
        assignments.push(ClusterAssignment {
            node: make_node(i),
            cluster: c1,
            distance,
        });
    }
    for i in 8..12u32 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "test values small enough for exact f32"
        )]
        let distance = (i - 8) as f32 * 0.08;
        assignments.push(ClusterAssignment {
            node: make_node(i),
            cluster: c2,
            distance,
        });
    }

    let rank_index =
        RankIndex::build(&assignments).unwrap_or_else(|e| panic!("rank index build: {e}"));
    (rank_index, c0)
}

fn build_fixture_graph() -> (FlatGraph, Float32Vectors, DfrrConfig) {
    let vectors = fixture_vectors();
    let config = fixture_config();
    let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)
        .unwrap_or_else(|e| panic!("graph: {e}"));
    build_graph(&mut graph, &vectors, config).unwrap_or_else(|e| panic!("build: {e}"));
    (graph, vectors, config)
}

// ─── P06.BT.01 — Rank-based frontier operates correctly ──────────────

#[test]
fn p06_bt01_rank_frontier_push_pull_respects_rank_ordering() -> TestResult {
    let (rank_index, c0) = fixture_rank_index();
    let frontier_config = FrontierConfig::default();
    let mut frontier = BucketedFrontier::new(frontier_config)?;

    // Push nodes from cluster 0 with varying raw distances.
    let distances = [0.05_f32, 0.25, 0.15, 0.30];
    for (i, &dist) in distances.iter().enumerate() {
        #[allow(clippy::cast_possible_truncation, reason = "test index fits in u32")]
        let node = make_node(i as u32);
        frontier.push(node, dist, c0, &rank_index)?;
    }

    assert!(!frontier.is_empty());
    assert_eq!(frontier.len(), 4);

    // Pull all entries sequentially. Each pull drains from one bucket at a time,
    // so we collect everything and verify global ordering.
    let mut all_pulled = Vec::new();
    while !frontier.is_empty() {
        let batch = frontier.pull_small(4);
        assert!(
            !batch.is_empty(),
            "should drain at least one entry per pull"
        );
        all_pulled.extend(batch);
    }
    assert_eq!(all_pulled.len(), 4);

    // Entries should be in non-decreasing rank order (best = lowest rank first).
    for window in all_pulled.windows(2) {
        assert!(
            window[0].rank <= window[1].rank + 1e-6,
            "pulled entries should be rank-ordered: {:.4} vs {:.4}",
            window[0].rank,
            window[1].rank,
        );
    }

    Ok(())
}

#[test]
fn p06_bt01_rank_index_percentiles_are_bounded() -> TestResult {
    let (rank_index, c0) = fixture_rank_index();

    // Test a range of distances — all percentiles should be in [0.0, 1.0].
    let test_distances = [0.0_f32, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0];
    for &dist in &test_distances {
        let rank = rank_index.percentile_rank(c0, dist)?;
        assert!(
            (0.0..=1.0).contains(&rank),
            "percentile rank for distance {dist} should be in [0.0, 1.0], got {rank}"
        );
    }

    Ok(())
}

#[test]
fn p06_bt01_rank_index_multi_cluster_counts() -> TestResult {
    let (rank_index, _) = fixture_rank_index();

    assert_eq!(rank_index.cluster_count(), 3);
    assert_eq!(rank_index.nodes_in_cluster(make_cluster(0))?, 4);
    assert_eq!(rank_index.nodes_in_cluster(make_cluster(1))?, 4);
    assert_eq!(rank_index.nodes_in_cluster(make_cluster(2))?, 4);

    Ok(())
}

// ─── P06.BT.02 — IndexState staging/ready transitions work ──────────

#[tokio::test]
async fn p06_bt02_staging_to_ready_lifecycle() -> TestResult {
    let vectors = fixture_vectors();
    let config = fixture_config();
    let promote = PromoteConfig {
        completeness_threshold: 0.5,
        recall_threshold: 0.25,
        recall_k: 3,
        sample_count: 3,
    };

    // Staging: flat index serves queries.
    let state = IndexState::staging(vectors);
    assert!(state.is_staging());
    let staging_results = state.query(&[1.0, 0.0, 0.0], 3)?;
    assert!(!staging_results.is_empty());
    let staging_top = staging_results.first().map(|r| r.node.as_u32());
    assert_eq!(staging_top, Some(0));

    // Initiate promotion → Building.
    let mut state = state
        .try_promote(config, promote)
        .await
        .map_err(|(_, e)| e)?;
    assert!(state.is_building());

    // Queries remain available during build.
    let building_results = state.query(&[1.0, 0.0, 0.0], 3)?;
    assert!(!building_results.is_empty());

    // Poll until Ready.
    let mut polls = 0u32;
    let ready = loop {
        polls += 1;
        if polls > 256 {
            return Err("promotion did not complete within polling budget".into());
        }
        match state.try_promote(config, promote).await {
            Ok(s) => break s,
            Err((next, semantic_code_dfrr_hnsw::IndexStateError::QueryDuringTransition)) => {
                state = next;
                sleep(Duration::from_millis(1)).await;
            },
            Err((_, err)) => return Err(err.into()),
        }
    };

    assert!(ready.is_ready());
    assert!((ready.completeness() - 1.0).abs() < f32::EPSILON);

    // Ready: HNSW serves queries, agrees on top-1.
    let ready_results = ready.query(&[1.0, 0.0, 0.0], 3)?;
    let ready_top = ready_results.first().map(|r| r.node.as_u32());
    assert_eq!(ready_top, staging_top);

    Ok(())
}

#[test]
fn p06_bt02_staging_completeness_starts_at_one() -> TestResult {
    let vectors = fixture_vectors();
    let state = IndexState::staging(vectors);
    assert!((state.completeness() - 1.0).abs() < f32::EPSILON);
    Ok(())
}

// ─── P06.BT.03 — DFRR loop search results meet recall tolerance ─────

#[test]
fn p06_bt03_dfrr_recall_within_tolerance_vs_hnsw() -> TestResult {
    let (graph, vectors, config) = build_fixture_graph();
    let (rank_index, c0) = fixture_rank_index();

    let queries: Vec<[f32; 3]> = vec![
        [0.95, 0.05, 0.05],
        [0.05, 0.95, 0.05],
        [0.05, 0.05, 0.95],
        [0.50, 0.50, 0.00],
        [0.33, 0.33, 0.33],
    ];

    let top_k = 4;
    let hnsw_config = DfrrSearchConfig::new(config.ef_search);
    let dfrr_config = DfrrLoopConfig::default();
    let mut total_overlap = 0usize;
    let mut total_possible = 0usize;

    for query in &queries {
        let hnsw_results = search(&graph, &vectors, query, top_k, hnsw_config)?;
        let dfrr_result =
            dfrr_search(&graph, &vectors, query, top_k, &rank_index, c0, dfrr_config)?;

        assert!(!hnsw_results.is_empty(), "HNSW should find results");
        assert!(!dfrr_result.results.is_empty(), "DFRR should find results");

        let hnsw_set: HashSet<u32> = hnsw_results.iter().map(|r| r.node.as_u32()).collect();
        let dfrr_nodes: Vec<u32> = dfrr_result
            .results
            .iter()
            .map(|r| r.node.as_u32())
            .collect();

        let overlap = dfrr_nodes.iter().filter(|n| hnsw_set.contains(n)).count();
        total_overlap += overlap;
        total_possible += hnsw_set.len().min(dfrr_nodes.len());

        // DFRR should track expansions.
        assert!(dfrr_result.expansions > 0);
    }

    // Aggregate recall across all queries should be >= 25%.
    #[allow(
        clippy::cast_precision_loss,
        reason = "small counts within f64 precision"
    )]
    let aggregate_recall = total_overlap as f64 / total_possible.max(1) as f64;
    assert!(
        aggregate_recall >= 0.25,
        "DFRR aggregate recall vs HNSW should be >= 25%, got {aggregate_recall:.3}"
    );

    Ok(())
}

#[test]
fn p06_bt03_dfrr_results_are_score_ordered() -> TestResult {
    let (graph, vectors, _config) = build_fixture_graph();
    let (rank_index, c0) = fixture_rank_index();
    let dfrr_config = DfrrLoopConfig::default();

    let queries: Vec<[f32; 3]> = vec![[0.9, 0.1, 0.0], [0.0, 0.9, 0.1], [0.1, 0.0, 0.9]];

    for query in &queries {
        let result = dfrr_search(&graph, &vectors, query, 6, &rank_index, c0, dfrr_config)?;
        for window in result.results.windows(2) {
            assert!(
                window[0].score >= window[1].score - 1e-6,
                "DFRR results should be score-descending for query {query:?}: {:.6} vs {:.6}",
                window[0].score,
                window[1].score,
            );
        }
    }

    Ok(())
}

#[test]
fn p06_bt03_dfrr_is_deterministic() -> TestResult {
    let (graph, vectors, _config) = build_fixture_graph();
    let (rank_index, c0) = fixture_rank_index();
    let dfrr_config = DfrrLoopConfig::default();
    let query = [0.5_f32, 0.3, 0.2];

    let r1 = dfrr_search(&graph, &vectors, &query, 4, &rank_index, c0, dfrr_config)?;
    let r2 = dfrr_search(&graph, &vectors, &query, 4, &rank_index, c0, dfrr_config)?;

    assert_eq!(r1.results.len(), r2.results.len());
    assert_eq!(r1.expansions, r2.expansions);

    for (a, b) in r1.results.iter().zip(r2.results.iter()) {
        assert_eq!(a.node, b.node);
        assert!((a.score - b.score).abs() < 1e-6);
    }

    Ok(())
}
