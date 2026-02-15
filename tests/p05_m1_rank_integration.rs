//! Integration tests for P05 Milestone 1 — `RankIndex`.

use semantic_code_dfrr_hnsw::{ClusterAssignment, ClusterId, NodeId, RankIndex};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn make_node(raw: u32) -> NodeId {
    NodeId::new(raw).unwrap_or_else(|e| panic!("invalid test node id {raw}: {e}"))
}

fn make_cluster(raw: u32) -> ClusterId {
    ClusterId::new(raw).unwrap_or_else(|e| panic!("invalid test cluster id {raw}: {e}"))
}

/// Build cluster assignments from the shared fixture vectors, assigning to
/// 2 clusters based on which axis dominates.
fn fixture_assignments() -> Vec<ClusterAssignment> {
    // Using testkit fixture vectors: 6 vectors in 3D
    // [1,0,0], [0.95,0.2,0.1], [0,1,0], [0.1,0.9,0.2], [0,0,1], [0.2,0.1,0.95]
    // Cluster 0: X-dominant (nodes 0,1)
    // Cluster 1: Y-dominant (nodes 2,3)
    // Cluster 2: Z-dominant (nodes 4,5)
    let c0 = make_cluster(0);
    let c1 = make_cluster(1);
    let c2 = make_cluster(2);

    vec![
        ClusterAssignment {
            node: make_node(0),
            cluster: c0,
            distance: 0.0,
        },
        ClusterAssignment {
            node: make_node(1),
            cluster: c0,
            distance: 0.15,
        },
        ClusterAssignment {
            node: make_node(2),
            cluster: c1,
            distance: 0.0,
        },
        ClusterAssignment {
            node: make_node(3),
            cluster: c1,
            distance: 0.22,
        },
        ClusterAssignment {
            node: make_node(4),
            cluster: c2,
            distance: 0.0,
        },
        ClusterAssignment {
            node: make_node(5),
            cluster: c2,
            distance: 0.18,
        },
    ]
}

// P05.M1.12 — Integration test: build rank index from fixture dataset
#[test]
fn p05_m1_12_build_from_fixture() -> TestResult {
    let assignments = fixture_assignments();
    let index = RankIndex::build(&assignments)?;

    assert_eq!(index.cluster_count(), 3);
    assert_eq!(index.nodes_in_cluster(make_cluster(0))?, 2);
    assert_eq!(index.nodes_in_cluster(make_cluster(1))?, 2);
    assert_eq!(index.nodes_in_cluster(make_cluster(2))?, 2);

    // Rank for the closest node in each cluster should be 0.0
    let rank_c0 = index.percentile_rank(make_cluster(0), 0.0)?;
    let rank_c1 = index.percentile_rank(make_cluster(1), 0.0)?;
    let rank_c2 = index.percentile_rank(make_cluster(2), 0.0)?;
    assert!((rank_c0 - 0.0).abs() < f32::EPSILON);
    assert!((rank_c1 - 0.0).abs() < f32::EPSILON);
    assert!((rank_c2 - 0.0).abs() < f32::EPSILON);

    // Rank for the farther node should be 0.5 (1 out of 2)
    let rank_c0_far = index.percentile_rank(make_cluster(0), 0.15)?;
    assert!((rank_c0_far - 0.5).abs() < f32::EPSILON);

    Ok(())
}

// P05.M1.13 — Integration test: rank index survives snapshot roundtrip
#[test]
fn p05_m1_13_snapshot_roundtrip() -> TestResult {
    let assignments = fixture_assignments();
    let index = RankIndex::build(&assignments)?;

    // Serialize
    let json = serde_json::to_string(&index)?;

    // Deserialize
    let restored: RankIndex = serde_json::from_str(&json)?;

    // Verify structural equality
    assert_eq!(restored.cluster_count(), index.cluster_count());
    for cid in [0, 1, 2] {
        let c = make_cluster(cid);
        assert_eq!(restored.nodes_in_cluster(c)?, index.nodes_in_cluster(c)?);
    }

    // Verify rank equality across multiple distances
    for &dist in &[0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0] {
        for cid in [0, 1, 2] {
            let c = make_cluster(cid);
            let original = index.percentile_rank(c, dist)?;
            let roundtripped = restored.percentile_rank(c, dist)?;
            assert!(
                (original - roundtripped).abs() < f32::EPSILON,
                "rank mismatch for cluster {cid} distance {dist}: {original} vs {roundtripped}"
            );
        }
    }

    Ok(())
}

// P05.M1.12 additional — larger dataset
#[test]
fn p05_m1_12_larger_dataset() -> TestResult {
    // Build a larger assignment set with 3 clusters of 10 nodes each
    let mut assignments = Vec::with_capacity(30);
    for cluster_raw in 0..3u32 {
        let c = make_cluster(cluster_raw);
        for node_offset in 0..10u32 {
            let node = make_node(cluster_raw * 10 + node_offset);
            #[allow(
                clippy::cast_precision_loss,
                reason = "test values are small enough for exact f32 representation"
            )]
            let distance = node_offset as f32 * 0.1;
            assignments.push(ClusterAssignment {
                node,
                cluster: c,
                distance,
            });
        }
    }

    let index = RankIndex::build(&assignments)?;
    assert_eq!(index.cluster_count(), 3);

    for cid in 0..3u32 {
        let c = make_cluster(cid);
        assert_eq!(index.nodes_in_cluster(c)?, 10);

        // Rank ordering: closer distance → lower percentile
        let mut prev_rank = -1.0_f32;
        for i in 0..10u32 {
            #[allow(
                clippy::cast_precision_loss,
                reason = "test values are small enough for exact f32 representation"
            )]
            let dist = i as f32 * 0.1;
            let rank = index.percentile_rank(c, dist)?;
            assert!(
                rank >= prev_rank,
                "rank should be monotonically non-decreasing: {prev_rank} -> {rank}"
            );
            prev_rank = rank;
        }
    }

    Ok(())
}
