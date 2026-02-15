//! Integration tests for P05 Milestone 2 — `BucketedFrontier`.

use semantic_code_dfrr_hnsw::{
    BucketedFrontier, ClusterAssignment, ClusterId, FrontierConfig, NodeId, RankIndex,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn make_node(raw: u32) -> NodeId {
    NodeId::new(raw).unwrap_or_else(|e| panic!("invalid test node id {raw}: {e}"))
}

fn make_cluster(raw: u32) -> ClusterId {
    ClusterId::new(raw).unwrap_or_else(|e| panic!("invalid test cluster id {raw}: {e}"))
}

fn multi_cluster_rank_index() -> RankIndex {
    let c0 = make_cluster(0);
    let c1 = make_cluster(1);
    let c2 = make_cluster(2);
    let mut assignments = Vec::new();
    // Cluster 0: 5 nodes, distances 0.0..0.4
    for i in 0..5u32 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "test values small enough for exact f32"
        )]
        let d = i as f32 * 0.1;
        assignments.push(ClusterAssignment {
            node: make_node(i),
            cluster: c0,
            distance: d,
        });
    }
    // Cluster 1: 5 nodes, distances 0.0..0.4
    for i in 0..5u32 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "test values small enough for exact f32"
        )]
        let d = i as f32 * 0.1;
        assignments.push(ClusterAssignment {
            node: make_node(10 + i),
            cluster: c1,
            distance: d,
        });
    }
    // Cluster 2: 3 nodes
    for i in 0..3u32 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "test values small enough for exact f32"
        )]
        let d = i as f32 * 0.2;
        assignments.push(ClusterAssignment {
            node: make_node(20 + i),
            cluster: c2,
            distance: d,
        });
    }
    RankIndex::build(&assignments).unwrap_or_else(|e| panic!("failed: {e}"))
}

// P05.M2.13 — Integration test: frontier operations on multi-cluster sample data
#[test]
fn p05_m2_13_multi_cluster_frontier_operations() -> TestResult {
    let rank_index = multi_cluster_rank_index();
    let config = FrontierConfig {
        bucket_count: 8,
        pull_size: 2,
        split_threshold: 4,
    };
    let mut frontier = BucketedFrontier::new(config)?;

    let c0 = make_cluster(0);
    let c1 = make_cluster(1);
    let c2 = make_cluster(2);

    // Push from multiple clusters
    frontier.push(make_node(100), 0.0, c0, &rank_index)?; // rank 0.0 in c0
    frontier.push(make_node(101), 0.2, c0, &rank_index)?; // rank 0.4 in c0
    frontier.push(make_node(102), 0.0, c1, &rank_index)?; // rank 0.0 in c1
    frontier.push(make_node(103), 0.3, c1, &rank_index)?; // rank 0.6 in c1
    frontier.push(make_node(104), 0.0, c2, &rank_index)?; // rank 0.0 in c2
    frontier.push(make_node(105), 0.4, c2, &rank_index)?; // rank ~0.67 in c2

    assert_eq!(frontier.len(), 6);
    assert!(!frontier.is_empty());

    // Pull should get lowest-rank entries
    let pulled = frontier.pull_small(2);
    assert_eq!(pulled.len(), 2);
    // These should be rank-0.0 entries (from bucket 0)
    for entry in &pulled {
        assert!(
            entry.rank < 0.1,
            "pulled entry should have low rank, got {}",
            entry.rank
        );
    }

    // After pull, frontier should have 4 entries
    assert_eq!(frontier.len(), 4);

    // Completeness: mark buckets whose min_rank >= 0.6 as complete
    frontier.prune_complete(0.6);

    // Verify some buckets are now complete
    let mut has_complete = false;
    for idx in 0..frontier.bucket_count() {
        if frontier.is_bucket_complete(idx) {
            has_complete = true;
        }
    }
    // At least the high-rank buckets should be pruned
    assert!(
        has_complete,
        "at least one bucket should be marked complete"
    );

    Ok(())
}

// Larger stress test: many entries, split, verify
#[test]
fn p05_m2_13_stress_split_and_drain() -> TestResult {
    let config = FrontierConfig {
        bucket_count: 4,
        pull_size: 10,
        split_threshold: 8,
    };
    let mut frontier = BucketedFrontier::new(config)?;

    // Push 20 entries into bucket 0
    for i in 0..20u32 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "test values small enough for exact f32"
        )]
        let rank = i as f32 * 0.005; // all rank < 0.10, so all in bucket 0
        frontier.push_with_rank(make_node(i), 0.1, rank);
    }

    assert!(frontier.too_big());
    frontier.median_split();

    // After split, bucket 0 should be smaller
    let sizes = frontier.bucket_sizes();
    let bucket_0_size = sizes.first().copied().unwrap_or(0);
    assert!(bucket_0_size <= 10, "split should reduce bucket 0");

    // Drain all entries
    let mut all_pulled = Vec::new();
    while !frontier.is_empty() {
        let batch = frontier.pull_small(5);
        if batch.is_empty() {
            break;
        }
        all_pulled.extend(batch);
    }

    // Should have pulled all 20 entries
    assert_eq!(all_pulled.len(), 20);

    // Verify ordering: pulled entries should be in rank order
    for window in all_pulled.windows(2) {
        let (a, b) = (window.first(), window.get(1));
        if let (Some(a), Some(b)) = (a, b) {
            assert!(
                a.rank <= b.rank || (a.rank - b.rank).abs() < f32::EPSILON,
                "pulled entries should be rank-ordered: {} vs {}",
                a.rank,
                b.rank
            );
        }
    }

    Ok(())
}
