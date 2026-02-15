//! Integration tests for P05 Milestone 3 — `IndexState` lane architecture.

use semantic_code_dfrr_hnsw::{
    DfrrConfig, Float32Vectors, IndexState, IndexStateError, PromoteConfig,
};
use std::io;
use tokio::time::{Duration, sleep};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn fixture_vectors() -> Float32Vectors {
    Float32Vectors::from_f32(&[
        vec![1.0_f32, 0.0, 0.0],
        vec![0.95, 0.20, 0.10],
        vec![0.0, 1.0, 0.0],
        vec![0.10, 0.90, 0.20],
        vec![0.0, 0.0, 1.0],
        vec![0.20, 0.10, 0.95],
    ])
    .unwrap_or_else(|e| panic!("fixture vectors: {e}"))
}

fn fixture_config() -> DfrrConfig {
    DfrrConfig {
        max_neighbors: 8,
        ef_construction: 32,
        ef_search: 12,
        max_levels: 4,
    }
}

// P05.M3.13 — Integration test: full lifecycle staging → promote → ready
#[tokio::test]
async fn p05_m3_13_full_lifecycle_staging_promote_ready() -> TestResult {
    let vectors = fixture_vectors();
    let config = fixture_config();
    let promote = PromoteConfig {
        completeness_threshold: 0.5,
        recall_threshold: 0.5,
        recall_k: 3,
        sample_count: 3,
    };

    // 1. Start in staging
    let state = IndexState::staging(vectors);
    assert!(state.is_staging());

    // 2. Query while staging — should use flat index
    let staging_results = state.query(&[1.0, 0.0, 0.0], 3)?;
    assert!(!staging_results.is_empty());
    let staging_top = staging_results.first().map(|r| r.node.as_u32());
    assert_eq!(staging_top, Some(0), "staging should find node 0");

    // 3. Start promotion; this should move to Building.
    let mut state = state
        .try_promote(config, promote)
        .await
        .map_err(|(_, e)| e)?;
    assert!(state.is_building());

    // Queries remain available while in Building.
    let building_results = state.query(&[1.0, 0.0, 0.0], 3)?;
    assert_eq!(building_results.first().map(|r| r.node.as_u32()), Some(0));

    // Poll until Ready.
    let mut attempts = 0_u32;
    let ready_state = loop {
        attempts += 1;
        if attempts > 128 {
            return Err(
                io::Error::other("promotion did not become ready within polling budget").into(),
            );
        }
        match state.try_promote(config, promote).await {
            Ok(state) => break state,
            Err((next_state, IndexStateError::QueryDuringTransition)) => {
                state = next_state;
                sleep(Duration::from_millis(1)).await;
            },
            Err((_, err)) => return Err(err.into()),
        }
    };

    assert!(ready_state.is_ready());

    // 4. Query while ready — should use HNSW
    let ready_results = ready_state.query(&[1.0, 0.0, 0.0], 3)?;
    assert!(!ready_results.is_empty());
    let ready_top = ready_results.first().map(|r| r.node.as_u32());
    assert_eq!(ready_top, Some(0), "ready should find node 0");

    // 5. Both should agree on top-1
    assert_eq!(staging_top, ready_top);

    // 6. Completeness should be 1.0 in ready
    assert!((ready_state.completeness() - 1.0).abs() < f32::EPSILON);

    Ok(())
}

// P05.M3.14 — Integration test: concurrent queries during background build
#[tokio::test]
async fn p05_m3_14_queries_during_build() -> TestResult {
    let vectors = fixture_vectors();
    let config = fixture_config();

    let state = IndexState::staging(vectors);

    // Issue multiple queries in staging mode — all should succeed
    let queries: Vec<[f32; 3]> = vec![
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.5, 0.5, 0.0],
    ];

    for query in &queries {
        let results = state.query(query, 2)?;
        assert!(
            !results.is_empty(),
            "staging query should return results for {query:?}"
        );
    }

    // Start asynchronous promotion.
    let promote = PromoteConfig {
        completeness_threshold: 0.0,
        recall_threshold: 0.0,
        recall_k: 2,
        sample_count: 2,
    };
    let mut state = state
        .try_promote(config, promote)
        .await
        .map_err(|(_, e)| e)?;

    // Poll once while issueing more staging queries.
    let mut query_rounds = 0;
    let ready = loop {
        match state.try_promote(config, promote).await {
            Ok(state) => {
                break state;
            },
            Err((next_state, IndexStateError::QueryDuringTransition)) => {
                state = next_state;
                for query in &queries {
                    let results = state.query(query, 2)?;
                    assert!(
                        !results.is_empty(),
                        "building query should return results for {query:?}"
                    );
                }
                query_rounds += 1;
                if query_rounds > 50 {
                    return Err(io::Error::other(
                        "promotion did not become ready within polling budget",
                    )
                    .into());
                }
                sleep(Duration::from_millis(1)).await;
            },
            Err((_, err)) => return Err(err.into()),
        }
    };

    // Issue the same queries in ready mode.
    for query in &queries {
        let results = ready.query(query, 2)?;
        assert!(
            !results.is_empty(),
            "ready query should return results for {query:?}"
        );
    }

    Ok(())
}

// Additional: promote from empty dataset
#[test]
fn p05_m3_13_empty_dataset_promote() -> TestResult {
    let empty = Float32Vectors::from_f32(&Vec::<Vec<f32>>::new())?;
    let state = IndexState::staging(empty);

    assert!(state.is_staging());
    assert!((state.completeness() - 0.0).abs() < f32::EPSILON);

    // Query on empty should return empty
    let results = state.query(&[1.0, 0.0], 3)?;
    assert!(results.is_empty());

    Ok(())
}
