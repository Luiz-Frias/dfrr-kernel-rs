use semantic_code_dfrr_hnsw::DfrrKernel;
use semantic_code_vector::{
    HnswParams, VectorIndex, VectorKernel, VectorKernelKind, VectorKernelWarmContext, VectorRecord,
    VectorSearchBackend,
};
use tempfile::TempDir;

fn warm_default_kernel(
    kernel: &DfrrKernel,
    index: &VectorIndex,
    collection_identity: &str,
) -> semantic_code_shared::Result<()> {
    kernel.warm(
        index,
        &VectorKernelWarmContext::new(collection_identity, None, false),
        None,
    )
}

#[test]
fn dfrr_kernel_reports_correct_kind() {
    let kernel = DfrrKernel::with_defaults();
    assert_eq!(kernel.kind(), VectorKernelKind::Dfrr);
}

#[test]
fn dfrr_kernel_empty_index_returns_empty() -> semantic_code_shared::Result<()> {
    let kernel = DfrrKernel::with_defaults();
    let index = VectorIndex::new(2, HnswParams::default())?;
    warm_default_kernel(&kernel, &index, "unit-empty")?;
    let results = kernel.search(&index, &[1.0, 0.0], 5, VectorSearchBackend::F32Hnsw)?;
    assert!(results.matches.is_empty());
    Ok(())
}

#[test]
fn dfrr_kernel_finds_nearest_neighbor() -> semantic_code_shared::Result<()> {
    let kernel = DfrrKernel::with_defaults();
    let mut index = VectorIndex::new(2, HnswParams::default())?;
    index.insert(vec![
        VectorRecord {
            id: "a".into(),
            vector: vec![1.0, 0.0],
        },
        VectorRecord {
            id: "b".into(),
            vector: vec![0.0, 1.0],
        },
        VectorRecord {
            id: "c".into(),
            vector: vec![0.9, 0.1],
        },
        VectorRecord {
            id: "d".into(),
            vector: vec![0.3, 0.7],
        },
    ])?;

    warm_default_kernel(&kernel, &index, "unit-nearest")?;

    let results = kernel.search(&index, &[0.95, 0.05], 2, VectorSearchBackend::F32Hnsw)?;

    assert!(
        !results.matches.is_empty(),
        "DFRR kernel should return results"
    );
    // Node closest to [0.95, 0.05] should be "a" (1.0, 0.0) or "c" (0.9, 0.1).
    let top_id = results.matches[0].id.as_ref();
    assert!(
        top_id == "a" || top_id == "c",
        "expected 'a' or 'c' as top result, got '{top_id}'"
    );

    assert_eq!(results.stats.kernel, VectorKernelKind::Dfrr);
    assert!(
        results.stats.expansions.is_some(),
        "DFRR kernel should populate expansion count"
    );
    assert!(
        results.stats.expansions > Some(0),
        "DFRR kernel should report non-zero expansions for non-empty index"
    );
    Ok(())
}

#[test]
fn dfrr_kernel_search_requires_ready_state() -> semantic_code_shared::Result<()> {
    let kernel = DfrrKernel::with_defaults();
    let mut index = VectorIndex::new(2, HnswParams::default())?;
    index.insert(vec![
        VectorRecord {
            id: "x".into(),
            vector: vec![1.0, 0.0],
        },
        VectorRecord {
            id: "y".into(),
            vector: vec![0.0, 1.0],
        },
    ])?;

    let error = kernel
        .search(&index, &[1.0, 0.0], 2, VectorSearchBackend::F32Hnsw)
        .expect_err("search should fail before warm or restore");
    assert_eq!(error.code.to_string(), "vector:dfrr_ready_state_missing");
    assert!(error.metadata.contains_key("configFingerprint"));
    Ok(())
}

#[test]
fn dfrr_kernel_search_requires_explicit_warm_even_with_snapshot_dir()
-> semantic_code_shared::Result<()> {
    let kernel = DfrrKernel::with_defaults();
    let mut index = VectorIndex::new(2, HnswParams::default())?;
    index.insert(vec![
        VectorRecord {
            id: "x".into(),
            vector: vec![1.0, 0.0],
        },
        VectorRecord {
            id: "y".into(),
            vector: vec![0.0, 1.0],
        },
    ])?;
    let temp = TempDir::new().map_err(semantic_code_shared::ErrorEnvelope::from)?;
    kernel.set_snapshot_dir(temp.path());

    let error = kernel
        .search(&index, &[1.0, 0.0], 2, VectorSearchBackend::F32Hnsw)
        .expect_err("search should still require an explicit warm binding");
    assert_eq!(error.code.to_string(), "vector:dfrr_ready_state_missing");
    let expected_snapshot_dir = temp.path().display().to_string();
    assert_eq!(
        error.metadata.get("snapshotDir").map(String::as_str),
        Some(expected_snapshot_dir.as_str())
    );
    Ok(())
}

#[test]
fn dfrr_kernel_populates_extra_metrics() -> semantic_code_shared::Result<()> {
    let kernel = DfrrKernel::with_defaults();
    let mut index = VectorIndex::new(2, HnswParams::default())?;
    index.insert(vec![
        VectorRecord {
            id: "a".into(),
            vector: vec![1.0, 0.0],
        },
        VectorRecord {
            id: "b".into(),
            vector: vec![0.0, 1.0],
        },
        VectorRecord {
            id: "c".into(),
            vector: vec![0.9, 0.1],
        },
        VectorRecord {
            id: "d".into(),
            vector: vec![0.3, 0.7],
        },
    ])?;

    warm_default_kernel(&kernel, &index, "unit-metrics")?;

    let results = kernel.search(&index, &[0.95, 0.05], 2, VectorSearchBackend::F32Hnsw)?;
    let extra = &results.stats.extra;

    // Core DFRR metric keys must be present.
    let expected_keys = [
        "pulls",
        "rankPrunedCount",
        "peakBucketUtilization",
        "totalSplits",
        "levelsTraversed",
        "conePruned",
        "coneSelectivity",
        "landmarkPruned",
        "clusterRoutingPruned",
        "clusterRoutingSelectivity",
        "globalFilterPassRate",
        "globalWitnessRate",
        "globalRecentWinRate",
        "globalAlphaRate",
    ];
    for key in &expected_keys {
        assert!(
            extra.contains_key(*key),
            "extra metrics missing key '{key}'"
        );
    }

    // No NaN values — DFRR metrics are always finite.
    for (key, value) in extra {
        assert!(value.is_finite(), "extra['{key}'] is not finite: {value}");
    }

    // Pulls must be positive for a non-empty index search.
    assert!(
        extra["pulls"] > 0.0,
        "pulls should be positive for non-empty search"
    );

    Ok(())
}
