//! Integration tests for `P04.M2` baseline search behavior.

use semantic_code_dfrr_hnsw::{
    DfrrConfig, DfrrSearchConfig, FlatGraph, Float32Vectors, LevelGraph, NodeId, SearchPolicy,
    SearchResult, SearchSignalSeverity, SearchState, SnapshotFiles, VectorStoreFormat, build_graph,
    search, search_with_deleted_and_signal, search_with_deleted_and_state,
    search_with_deleted_and_state_and_signal, write_f32_snapshot,
};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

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
        max_populated_level: None,
        level_entrypoints: None,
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

fn exact_top_nodes(
    vectors: &[Vec<f32>],
    query: &[f32],
    top_k: usize,
) -> Result<Vec<NodeId>, Box<dyn std::error::Error>> {
    if vectors.is_empty() || query.is_empty() {
        return Ok(Vec::new());
    }

    let query_norm = query
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>();
    if !query_norm.is_finite() || query_norm == 0.0 {
        return Err("query vector is invalid for cosine distance".into());
    }

    let mut scored = Vec::with_capacity(vectors.len());
    for (raw, vector) in vectors.iter().enumerate() {
        if vector.len() != query.len() {
            return Err("vector and query dimension mismatch".into());
        }

        let mut denominator = 0.0_f64;
        let mut numerator = 0.0_f64;
        for (left, right) in query.iter().copied().zip(vector.iter().copied()) {
            numerator += f64::from(left) * f64::from(right);
            denominator += f64::from(right) * f64::from(right);
        }
        if !denominator.is_finite() || denominator == 0.0 {
            scored.push((NodeId::try_from_usize(raw)?, 1.0_f64));
            continue;
        }

        let mut cosine = numerator / (query_norm.sqrt() * denominator.sqrt());
        cosine = cosine.clamp(-1.0, 1.0);
        scored.push((NodeId::try_from_usize(raw)?, 1.0 - cosine));
    }

    scored.sort_by(|left, right| {
        match left
            .1
            .partial_cmp(&right.1)
            .unwrap_or_else(|| left.1.to_bits().cmp(&right.1.to_bits()))
        {
            std::cmp::Ordering::Equal => left.0.as_u32().cmp(&right.0.as_u32()),
            ordering => ordering,
        }
    });

    scored.truncate(top_k.max(1));
    Ok(scored.into_iter().map(|(node, _)| node).collect())
}

#[test]
fn p04_m2_10_search_matches_cosine_exact_top_k() -> TestResult {
    let (graph, vectors, storage) = fixture()?;
    let query = [0.95_f32, 0.06_f32, 0.04_f32];
    let search_config = DfrrSearchConfig::new(12);
    let top_k = 2_usize;

    let exact_expected = exact_top_nodes(&vectors, &query, top_k)?;
    let actual = result_nodes(&search(&graph, &storage, &query, top_k, search_config)?);

    assert_eq!(
        actual, exact_expected,
        "search should match cosine exact top-k"
    );
    Ok(())
}

#[test]
fn p04_m2_11_search_policy_fast_no_retry() -> TestResult {
    let (graph, _vectors, storage) = fixture()?;
    let query = [0.95_f32, 0.06_f32, 0.04_f32];
    let top_k = 3_usize;
    let mut state = SearchState::new();
    let fast = DfrrSearchConfig::new(12).with_policy(SearchPolicy::fast());
    let fast_first = result_nodes(&search_with_deleted_and_state(
        &graph, &storage, &query, top_k, fast, None, &mut state,
    )?);
    assert_eq!(
        state.attempts_used(),
        1,
        "fast mode should complete exactly one attempt"
    );
    assert_eq!(fast_first.len(), top_k);

    let fast_cached = result_nodes(&search_with_deleted_and_state(
        &graph, &storage, &query, top_k, fast, None, &mut state,
    )?);
    assert_eq!(
        fast_cached, fast_first,
        "cache should preserve prior query signature"
    );
    assert_eq!(
        state.attempts_used(),
        0,
        "cache hit should bypass additional search attempts"
    );
    Ok(())
}

#[test]
fn p04_m2_12_search_signature_cache_is_session_scoped() -> TestResult {
    let (graph, _vectors, storage) = fixture()?;
    let query = [0.95_f32, 0.06_f32, 0.04_f32];
    let top_k = 2_usize;
    let mut state = SearchState::with_signature_cache(16, Duration::from_secs(60));
    let search_config = DfrrSearchConfig::new(12).with_policy(SearchPolicy::fast());

    let first = result_nodes(&search_with_deleted_and_state(
        &graph,
        &storage,
        &query,
        top_k,
        search_config,
        None,
        &mut state,
    )?);
    assert_eq!(state.attempts_used(), 1);

    let second = result_nodes(&search_with_deleted_and_state(
        &graph,
        &storage,
        &query,
        top_k,
        search_config,
        None,
        &mut state,
    )?);
    assert_eq!(second, first);
    assert_eq!(
        state.attempts_used(),
        0,
        "session cache should reuse signature"
    );
    Ok(())
}

#[test]
fn p04_m2_13_search_retry_path_is_engaged_for_ambiguous_query() -> TestResult {
    let vectors = Float32Vectors::from_f32(&[
        vec![1.0_f32, 0.0_f32],
        vec![1.0_f32, 0.0_f32],
        vec![0.999_f32, 0.001_f32],
        vec![0.990_f32, 0.010_f32],
        vec![0.0_f32, 1.0_f32],
        vec![0.5_f32, 0.5_f32],
        vec![0.2_f32, 0.8_f32],
        vec![0.6_f32, 0.6_f32],
    ])?;
    let config = DfrrConfig {
        max_neighbors: 4,
        ef_construction: 8,
        ef_search: 2,
        max_levels: 4,
    };
    let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)?;
    let _ = build_graph(&mut graph, &vectors, config)?;
    let query = [1.0_f32, 0.0_f32];
    let top_k = 2_usize;

    let mut adaptive_policy = SearchPolicy::adaptive();
    adaptive_policy.ambiguity_margin = 0.999;
    let ambiguous = DfrrSearchConfig::new(2).with_policy(adaptive_policy);
    let mut adaptive_state = SearchState::new();
    let _ = search_with_deleted_and_state(
        &graph,
        &vectors,
        &query,
        top_k,
        ambiguous,
        None,
        &mut adaptive_state,
    )?;
    assert!(
        adaptive_state.attempts_used() >= 2,
        "adaptive mode should escalate beyond first attempt on ambiguous query"
    );
    assert!(
        adaptive_state.attempts_used() <= adaptive_policy.max_attempts,
        "adaptive mode should not exceed configured attempt budget"
    );
    Ok(())
}

#[test]
fn p04_m2_14_search_policy_mode_budgets_are_respected() -> TestResult {
    let vectors = Float32Vectors::from_f32(&[
        vec![1.0_f32, 0.0_f32],
        vec![1.0_f32, 0.0_f32],
        vec![0.999_f32, 0.001_f32],
        vec![0.990_f32, 0.010_f32],
        vec![0.0_f32, 1.0_f32],
        vec![0.5_f32, 0.5_f32],
        vec![0.2_f32, 0.8_f32],
        vec![0.6_f32, 0.6_f32],
    ])?;
    let config = DfrrConfig {
        max_neighbors: 4,
        ef_construction: 8,
        ef_search: 2,
        max_levels: 4,
    };
    let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)?;
    let _ = build_graph(&mut graph, &vectors, config)?;
    let query = [1.0_f32, 0.0_f32];
    let top_k = 2_usize;

    let mut fast_state = SearchState::new();
    let fast = DfrrSearchConfig::new(2).with_policy(SearchPolicy::fast());
    let _ = search_with_deleted_and_state(
        &graph,
        &vectors,
        &query,
        top_k,
        fast,
        None,
        &mut fast_state,
    )?;
    assert_eq!(
        fast_state.attempts_used(),
        SearchPolicy::fast().max_attempts
    );

    let mut balanced = SearchPolicy::balanced();
    balanced.ambiguity_margin = 0.999;
    let mut balanced_state = SearchState::new();
    let balanced_config = DfrrSearchConfig::new(2).with_policy(balanced);
    let _ = search_with_deleted_and_state(
        &graph,
        &vectors,
        &query,
        top_k,
        balanced_config,
        None,
        &mut balanced_state,
    )?;
    assert!(balanced_state.attempts_used() >= 2);
    assert!(balanced_state.attempts_used() <= balanced.max_attempts);

    let mut adaptive = SearchPolicy::adaptive();
    adaptive.ambiguity_margin = 0.999;
    let mut adaptive_state = SearchState::new();
    let adaptive_config = DfrrSearchConfig::new(2).with_policy(adaptive);
    let _ = search_with_deleted_and_state(
        &graph,
        &vectors,
        &query,
        top_k,
        adaptive_config,
        None,
        &mut adaptive_state,
    )?;
    assert!(adaptive_state.attempts_used() >= 2);
    assert!(adaptive_state.attempts_used() <= adaptive.max_attempts);

    let mut exact = SearchPolicy::exact();
    exact.ambiguity_margin = 0.0;
    let mut exact_state = SearchState::new();
    let exact_config = DfrrSearchConfig::new(2).with_policy(exact);
    let _ = search_with_deleted_and_state(
        &graph,
        &vectors,
        &query,
        top_k,
        exact_config,
        None,
        &mut exact_state,
    )?;
    assert!(exact_state.attempts_used() >= 2);
    assert!(exact_state.attempts_used() <= exact.max_attempts);

    Ok(())
}

#[test]
fn p04_m2_15_search_after_snapshot_reload() -> TestResult {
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

#[test]
fn p04_m2_18_search_with_signal_uses_exact_baseline_and_state_cache() -> TestResult {
    let (graph, vectors, storage) = fixture()?;
    let query = [0.95_f32, 0.06_f32, 0.04_f32];
    let top_k = 2_usize;
    let search_config = DfrrSearchConfig::new(12);
    let expected = exact_top_nodes(&vectors, &query, top_k)?;

    let (fresh_results, fresh_signal) = search_with_deleted_and_signal(
        &graph,
        &storage,
        &query,
        top_k,
        search_config,
        None,
        Some(&expected),
    )?;
    assert_eq!(result_nodes(&fresh_results), expected);
    assert!(fresh_signal.severity <= SearchSignalSeverity::Medium);

    let mut state = SearchState::new();
    let (cached_first, first_signal) = search_with_deleted_and_state_and_signal(
        &graph,
        &storage,
        &query,
        top_k,
        search_config,
        None,
        Some(&expected),
        &mut state,
    )?;
    assert!(state.attempts_used() >= 1);
    assert_eq!(result_nodes(&cached_first), expected);
    assert!(first_signal.overlap_loss_norm <= 40);

    let (cached_second, second_signal) = search_with_deleted_and_state_and_signal(
        &graph,
        &storage,
        &query,
        top_k,
        search_config,
        None,
        Some(&expected),
        &mut state,
    )?;
    assert_eq!(result_nodes(&cached_second), expected);
    assert_eq!(
        state.attempts_used(),
        0,
        "stateful cache hit should be reflected in attempts"
    );
    assert_eq!(
        second_signal.cache_miss_norm, 0,
        "cache-hit should produce zero cache-miss pressure"
    );

    Ok(())
}
