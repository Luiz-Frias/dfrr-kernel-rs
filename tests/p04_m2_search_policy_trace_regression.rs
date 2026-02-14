//! Small regression-oriented trace benchmark for search policy behavior.

use semantic_code_dfrr_hnsw::{
    DfrrConfig, DfrrSearchConfig, FlatGraph, Float32Vectors, NodeId, SearchPolicy,
    SearchPolicyPreset, SearchSignalCode, SearchSignalSeverity, SearchState, SearchTraceMetrics,
    SearchTraceSignal, build_graph, search_with_deleted_and_state,
};
use std::error::Error;
use std::f32::consts::PI;
use std::time::{Duration, Instant};

type TestResult = Result<(), Box<dyn Error>>;

#[derive(Debug, Clone)]
struct TraceReport {
    queries: usize,
    attempts_total: u64,
    cache_hits: u64,
    overlap_count: u64,
    top_k: usize,
    elapsed: Duration,
}

impl TraceReport {
    fn avg_attempts(&self) -> f64 {
        if self.queries == 0 {
            return 0.0;
        }
        self.attempts_total as f64 / (self.queries as f64)
    }

    fn cache_hit_rate(&self) -> f64 {
        if self.queries == 0 {
            return 0.0;
        }
        self.cache_hits as f64 / (self.queries as f64)
    }

    fn avg_overlap(&self) -> f64 {
        if self.queries == 0 || self.top_k == 0 {
            return 0.0;
        }
        self.overlap_count as f64 / ((self.queries * self.top_k) as f64)
    }

    fn avg_ms_per_query(&self) -> f64 {
        if self.queries == 0 {
            return 0.0;
        }
        self.elapsed.as_secs_f64() * 1000.0 / self.queries as f64
    }
}

fn fixture() -> Result<(FlatGraph, Vec<Vec<f32>>, Float32Vectors), Box<dyn Error>> {
    let mut vectors = Vec::with_capacity(64);
    for step in 0_usize..64_usize {
        let angle = (step as f32) * (2.0_f32 * PI / 64.0_f32);
        vectors.push(vec![angle.cos(), angle.sin()]);
    }

    let storage = Float32Vectors::from_f32(&vectors)?;
    let config = DfrrConfig {
        max_neighbors: 8,
        ef_construction: 24,
        ef_search: 4,
        max_levels: 4,
    };
    let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)?;
    build_graph(&mut graph, &storage, config)?;

    Ok((graph, vectors, storage))
}

fn exact_top_nodes(
    vectors: &[Vec<f32>],
    query: &[f32],
    top_k: usize,
) -> Result<Vec<NodeId>, Box<dyn Error>> {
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

fn overlap_at_k(result: &[NodeId], expected: &[NodeId]) -> usize {
    let mut count = 0usize;
    for node in result {
        if expected.contains(node) {
            count = count.saturating_add(1);
        }
    }
    count
}

fn signal_from_report(report: &TraceReport, max_attempts: u8) -> SearchTraceSignal {
    SearchTraceMetrics {
        avg_attempts: report.avg_attempts(),
        cache_hit_rate: report.cache_hit_rate(),
        avg_overlap: Some(report.avg_overlap()),
        max_attempts,
    }
    .classify()
}

fn run_trace(
    graph: &FlatGraph,
    vectors: &Float32Vectors,
    raw_vectors: &[Vec<f32>],
    queries: &[Vec<f32>],
    top_k: usize,
    config: DfrrSearchConfig,
    cache_capacity: usize,
) -> Result<TraceReport, Box<dyn Error>> {
    let started = Instant::now();
    let mut state = SearchState::with_signature_cache(cache_capacity, Duration::from_secs(60));
    let mut report = TraceReport {
        queries: queries.len(),
        attempts_total: 0,
        cache_hits: 0,
        overlap_count: 0,
        top_k,
        elapsed: Duration::from_secs(0),
    };

    for query in queries {
        let results =
            search_with_deleted_and_state(graph, vectors, query, top_k, config, None, &mut state)?;
        report.attempts_total = report
            .attempts_total
            .saturating_add(u64::from(state.attempts_used()));
        if state.attempts_used() == 0 {
            report.cache_hits = report.cache_hits.saturating_add(1);
        }

        let result_nodes: Vec<NodeId> = results.into_iter().map(|result| result.node).collect();
        let exact = exact_top_nodes(raw_vectors, query, top_k)?;
        report.overlap_count = report
            .overlap_count
            .saturating_add(overlap_at_k(&result_nodes, &exact) as u64);
    }
    report.elapsed = started.elapsed();

    Ok(report)
}

fn sparse_hot_queries() -> Vec<Vec<f32>> {
    let base = vec![
        vec![1.0_f32, 0.0_f32],
        vec![0.90_f32, 0.45_f32],
        vec![0.45_f32, 0.90_f32],
    ];

    let mut queries = Vec::with_capacity(18);
    for index in 0_usize..18_usize {
        queries.push(base[index % base.len()].clone());
    }

    queries
}

fn dense_shifted_queries() -> Vec<Vec<f32>> {
    let mut queries = Vec::with_capacity(18);
    for step in 0_usize..18_usize {
        let angle = (step as f32) * (2.0_f32 * PI / 18.0_f32);
        queries.push(vec![angle.cos(), angle.sin()]);
    }
    queries
}

#[test]
fn p04_m2_16_search_trace_regression_sparse_vs_dense_shifted_queries() -> TestResult {
    let (graph, raw_vectors, storage) = fixture()?;
    let search_config =
        DfrrSearchConfig::new(4).with_policy(SearchPolicy::from_preset(SearchPolicyPreset::Exact));
    let top_k = 3_usize;

    let sparse = run_trace(
        &graph,
        &storage,
        &raw_vectors,
        &sparse_hot_queries(),
        top_k,
        search_config,
        12,
    )?;
    let dense = run_trace(
        &graph,
        &storage,
        &raw_vectors,
        &dense_shifted_queries(),
        top_k,
        search_config,
        12,
    )?;

    println!(
        "[p04_m2_16] sparse hot: avg_attempts {:.2} cache_hit_rate {:.2} avg_overlap {:.2}",
        sparse.avg_attempts(),
        sparse.cache_hit_rate(),
        sparse.avg_overlap(),
    );
    println!(
        "[p04_m2_16] sparse hot: avg_ms_per_query {:.4}",
        sparse.avg_ms_per_query()
    );
    println!(
        "[p04_m2_16] dense shift: avg_attempts {:.2} cache_hit_rate {:.2} avg_overlap {:.2}",
        dense.avg_attempts(),
        dense.cache_hit_rate(),
        dense.avg_overlap()
    );
    println!(
        "[p04_m2_16] dense shift: avg_ms_per_query {:.4}",
        dense.avg_ms_per_query()
    );

    assert!(
        sparse.cache_hit_rate() > 0.70,
        "sparse-hot trace should benefit from session cache and repeated queries"
    );
    assert!(
        dense.cache_hit_rate() < 0.05,
        "dense-shifted trace should avoid signature cache hits"
    );
    assert!(
        dense.avg_attempts() >= sparse.avg_attempts() + 3.5,
        "dense-shifted trace should generally require more attempts due retries"
    );
    assert!(
        sparse.avg_overlap() >= 0.50,
        "sparse-hot overlap should remain stable"
    );
    assert!(
        dense.avg_overlap() >= 0.50,
        "dense-shifted overlap should remain usable"
    );

    Ok(())
}

#[test]
fn p04_m2_17_trace_signal_classifies_sparse_vs_dense_workloads() -> TestResult {
    let (graph, raw_vectors, storage) = fixture()?;
    let max_attempts = SearchPolicy::from_preset(SearchPolicyPreset::Exact).max_attempts;
    let top_k = 3_usize;
    let search_config =
        DfrrSearchConfig::new(4).with_policy(SearchPolicy::from_preset(SearchPolicyPreset::Exact));

    let sparse = run_trace(
        &graph,
        &storage,
        &raw_vectors,
        &sparse_hot_queries(),
        top_k,
        search_config,
        12,
    )?;
    let dense = run_trace(
        &graph,
        &storage,
        &raw_vectors,
        &dense_shifted_queries(),
        top_k,
        search_config,
        12,
    )?;

    let sparse_signal = signal_from_report(&sparse, max_attempts);
    let dense_signal = signal_from_report(&dense, max_attempts);

    println!(
        "[p04_m2_17] sparse trace signal: {:?} score={} attempts_norm={} cache_miss_norm={} overlap_loss_norm={}",
        sparse_signal,
        sparse_signal.score,
        sparse_signal.attempt_pressure_norm,
        sparse_signal.cache_miss_norm,
        sparse_signal.overlap_loss_norm,
    );
    println!(
        "[p04_m2_17] dense trace signal: {:?} score={} attempts_norm={} cache_miss_norm={} overlap_loss_norm={}",
        dense_signal,
        dense_signal.score,
        dense_signal.attempt_pressure_norm,
        dense_signal.cache_miss_norm,
        dense_signal.overlap_loss_norm,
    );

    assert!(
        sparse_signal.severity == SearchSignalSeverity::Small
            || sparse_signal.severity == SearchSignalSeverity::Medium,
        "sparse workload should stay low/moderate"
    );
    assert!(
        sparse_signal.severity <= SearchSignalSeverity::Medium,
        "sparse signal should not exceed medium"
    );
    assert!(
        dense_signal.severity == SearchSignalSeverity::Large,
        "dense-shifted workload should classify as a larger delta with current policy/limits"
    );
    assert!(
        dense_signal.score > sparse_signal.score,
        "dense-shifted trace should score materially harder than sparse-hot trace"
    );
    assert!(
        matches!(
            dense_signal.code,
            SearchSignalCode::CombinedDrift
                | SearchSignalCode::RetryAmplification
                | SearchSignalCode::RecallDrift
        ),
        "dense workload should expose drift and retry-locality effects"
    );
    assert!(
        sparse_signal.code == SearchSignalCode::Stable,
        "sparse-hot workload should typically be healthy in this fixture"
    );

    Ok(())
}
