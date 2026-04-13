//! DFRR vs baseline benchmark on a real codebase corpus.
//!
//! This benchmark intentionally uses public, user-facing APIs for each path:
//! - `semantic_code_vector::VectorIndex::search` (main crate baseline)
//! - `semantic_code_dfrr_hnsw::search` (kernel HNSW baseline)
//! - `semantic_code_dfrr_hnsw::dfrr_search_with_strategy` (DFRR static/query-aware)
//!
//! It reads source code from `tmp/dspy/dspy` by default, embeds up to 1,000
//! chunks deterministically, and sweeps a small DFRR tuning grid.
//!
//! Embedding modes:
//! - `onnx`: Uses the production ONNX model (all-MiniLM-L6-v2, 384-dim) for
//!   neural embeddings that produce smooth manifolds. This is the default when
//!   the model directory exists.
//! - `hash`: Uses a deterministic hash-based bag-of-words projector (192-dim).
//!   Fast but produces scattered point clouds that systematically disadvantage
//!   HNSW's greedy descent.

use semantic_code_adapters::{OnnxEmbedding, OnnxEmbeddingConfig, TreeSitterSplitter};
use semantic_code_dfrr_hnsw::{
    ClusterAssignment, ClusterId, DfrrConfig, DfrrLoopConfig, DfrrSearchConfig, FlatGraph,
    Float32Vectors, FrontierConfig, MaxIterations, NodeId, PivotConfig, QueryCentroid,
    QueryRankStrategy, RankIndex, SearchResult, StoredVectorSlice, VectorStore, build_graph,
    dfrr_search_with_strategy, search_with_stats,
};
use semantic_code_domain::Language;
use semantic_code_ports::{EmbedBatchRequest, EmbeddingPort, SplitOptions, SplitterPort};
use semantic_code_shared::RequestContext;
use semantic_code_vector::{HnswParams, VectorIndex, VectorMatch, VectorRecord};
use serde::Serialize;
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::Instant;
use std::{env, fs};

type BenchResult<T> = Result<T, String>;

const DEFAULT_MAX_CHUNKS: usize = 1_000;
const CLUSTER_COUNT: usize = 8;
const DEFAULT_DIMENSION: usize = 192;
const DEFAULT_QUERY_COUNT: usize = 200;
const DEFAULT_TOP_K: usize = 10;
const DEFAULT_QUERY_NOISE: f32 = 0.0;
const DEFAULT_SEED: u64 = 0xD5A9_24F1_72B3_6C8D;
const DEFAULT_REPO_PATH: &str = "tmp/dspy/dspy";
const DEFAULT_ONNX_MODEL_DIR: &str = ".context/models/onnx/Xenova-all-MiniLM-L6-v2";
const DEFAULT_EMBED_BATCH_SIZE: usize = 64;
const DEFAULT_GOLDEN_QUERIES_PATH: &str = "benchmarks/golden_queries.json";

/// A source chunk with provenance for golden-query evaluation.
#[derive(Debug, Clone)]
struct Chunk {
    text: String,
    /// Relative file path within the repo, e.g. "predict/predict.py".
    file_path: String,
}

/// A golden query loaded from `benchmarks/golden_queries.json`.
#[derive(Debug, Clone)]
struct GoldenQuery {
    query: String,
    expected_file: String,
    #[expect(dead_code, reason = "used in diagnostic eprintln during load")]
    repo: String,
}

/// Per-algo golden query evaluation results.
#[derive(Debug, Clone, Serialize)]
struct GoldenResults {
    /// Number of golden queries evaluated.
    total: usize,
    /// Fraction of golden queries where any chunk from expected_file is in top-K.
    golden_hit_at_1: f64,
    golden_hit_at_3: f64,
    golden_hit_at_5: f64,
    golden_hit_at_10: f64,
    /// Mean reciprocal rank of first chunk from expected_file in results.
    golden_mrr: f64,
    /// recall@K vs brute-force ground-truth for golden queries (algo fidelity).
    recall_at_k: f64,
}

/// Additional K values for multi-K recall tracking (recall@1, @3, @5).
/// These are computed alongside the primary `top_k` recall, capped at `top_k`.
const MULTI_K: [usize; 3] = [1, 3, 5];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmbedMode {
    Onnx,
    Hash,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChunkMode {
    /// Each non-empty trimmed line = 1 chunk (original behavior).
    Line,
    /// AST-aware tree-sitter splitting (matches production `SplitterPort`).
    Ast,
}

#[derive(Debug, Clone)]
struct BenchArgs {
    repo_paths: Vec<PathBuf>,
    max_chunks: usize,
    dimension: usize,
    query_count: usize,
    top_k: usize,
    query_noise: f32,
    cluster_count: usize,
    centroid_mode: CentroidMode,
    fallback_mode: FallbackMode,
    qa_mode: QueryAwareMode,
    qa_probe_count: usize,
    qa_min_cluster_size: usize,
    seed: u64,
    json: bool,
    onnx_model_dir: Option<PathBuf>,
    embed_mode: EmbedMode,
    embed_batch_size: usize,
    golden_queries_path: Option<PathBuf>,
    chunk_mode: ChunkMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FallbackMode {
    Fixed,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CentroidMode {
    Stride,
    RandomSample,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QueryAwareMode {
    Nearest,
    MultiProbe,
}

#[derive(Debug, Clone, Copy, Serialize)]
struct SweepConfig {
    name: &'static str,
    ef_search: u32,
    pivot_count: usize,
    pull_size: usize,
    max_iterations: usize,
}

const SWEEP_CONFIGS: [SweepConfig; 5] = [
    SweepConfig {
        name: "s1_conservative",
        ef_search: 32,
        pivot_count: 4,
        pull_size: 4,
        max_iterations: 128,
    },
    SweepConfig {
        name: "s2_balanced",
        ef_search: 64,
        pivot_count: 4,
        pull_size: 4,
        max_iterations: 256,
    },
    SweepConfig {
        name: "s3_wider_pivots",
        ef_search: 64,
        pivot_count: 8,
        pull_size: 4,
        max_iterations: 256,
    },
    SweepConfig {
        name: "s4_wider_pull",
        ef_search: 64,
        pivot_count: 8,
        pull_size: 8,
        max_iterations: 256,
    },
    SweepConfig {
        name: "s5_high_recall",
        ef_search: 96,
        pivot_count: 8,
        pull_size: 8,
        max_iterations: 512,
    },
];

#[derive(Debug, Clone, Serialize)]
struct CorpusStats {
    files_seen: usize,
    files_ignored: usize,
    chunks_used: usize,
    lines_used: usize,
    words_used: usize,
    chars_used: usize,
}

#[derive(Debug, Default, Clone)]
struct AlgoAccumulator {
    latency_ms: Vec<f64>,
    recall_samples: Vec<f64>,
    expansion_samples: Vec<usize>,
    recall_sum: f64,
    expansion_sum: usize,
    samples: usize,
    /// Per-query recall at K=1, 3, 5 (parallel arrays, same length as recall_samples).
    recall_at_1_samples: Vec<f64>,
    recall_at_3_samples: Vec<f64>,
    recall_at_5_samples: Vec<f64>,
    recall_at_1_sum: f64,
    recall_at_3_sum: f64,
    recall_at_5_sum: f64,
    /// Per-query reciprocal rank: 1/position of first relevant result.
    rr_samples: Vec<f64>,
    rr_sum: f64,
}

impl AlgoAccumulator {
    fn push(&mut self, latency_ms: f64, recall: f64, expansions: usize) {
        self.latency_ms.push(latency_ms);
        self.recall_samples.push(recall);
        self.expansion_samples.push(expansions);
        self.recall_sum += recall;
        self.expansion_sum = self.expansion_sum.saturating_add(expansions);
        self.samples = self.samples.saturating_add(1);
    }

    fn push_multi_k_recall(&mut self, recall_at_1: f64, recall_at_3: f64, recall_at_5: f64) {
        self.recall_at_1_samples.push(recall_at_1);
        self.recall_at_3_samples.push(recall_at_3);
        self.recall_at_5_samples.push(recall_at_5);
        self.recall_at_1_sum += recall_at_1;
        self.recall_at_3_sum += recall_at_3;
        self.recall_at_5_sum += recall_at_5;
    }

    fn push_rr(&mut self, rr: f64) {
        self.rr_samples.push(rr);
        self.rr_sum += rr;
    }

    fn summarize(&self) -> AlgoSummary {
        let sample_count = self.samples.max(1);
        let sample_count_f = usize_to_f64(sample_count);

        let mean_ms = if self.latency_ms.is_empty() {
            0.0
        } else {
            let sum = self.latency_ms.iter().sum::<f64>();
            sum / usize_to_f64(self.latency_ms.len())
        };

        let p50_ms = percentile_ms(&self.latency_ms, 50);
        let p95_ms = percentile_ms(&self.latency_ms, 95);

        AlgoSummary {
            p50_ms,
            p95_ms,
            mean_ms,
            mean_recall: self.recall_sum / sample_count_f,
            mean_recall_at_1: self.recall_at_1_sum / sample_count_f,
            mean_recall_at_3: self.recall_at_3_sum / sample_count_f,
            mean_recall_at_5: self.recall_at_5_sum / sample_count_f,
            mrr: self.rr_sum / sample_count_f,
            mean_expansions: usize_to_f64(self.expansion_sum) / sample_count_f,
            recall_samples: self.recall_samples.clone(),
            recall_at_1_samples: self.recall_at_1_samples.clone(),
            recall_at_3_samples: self.recall_at_3_samples.clone(),
            recall_at_5_samples: self.recall_at_5_samples.clone(),
            rr_samples: self.rr_samples.clone(),
            expansion_samples: self.expansion_samples.clone(),
            latency_samples_ms: self.latency_ms.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct AlgoSummary {
    p50_ms: f64,
    p95_ms: f64,
    mean_ms: f64,
    mean_recall: f64,
    mean_recall_at_1: f64,
    mean_recall_at_3: f64,
    mean_recall_at_5: f64,
    /// Mean Reciprocal Rank: 1/position of first brute-force top-K result in
    /// the algo's ranked output.  MRR=1.0 means rank-1 is always correct.
    mrr: f64,
    mean_expansions: f64,
    recall_samples: Vec<f64>,
    recall_at_1_samples: Vec<f64>,
    recall_at_3_samples: Vec<f64>,
    recall_at_5_samples: Vec<f64>,
    rr_samples: Vec<f64>,
    expansion_samples: Vec<usize>,
    latency_samples_ms: Vec<f64>,
}

#[derive(Debug, Clone, Serialize)]
struct ConfigSummary {
    config: SweepConfig,
    build_ms: f64,
    exact: AlgoSummary,
    vector_main: AlgoSummary,
    hnsw_kernel: AlgoSummary,
    dfrr_static: AlgoSummary,
    dfrr_query_aware: AlgoSummary,
    /// Golden query results per algo (None if no golden queries loaded).
    #[serde(skip_serializing_if = "Option::is_none")]
    golden: Option<GoldenConfigResults>,
}

#[derive(Debug, Clone, Serialize)]
struct GoldenConfigResults {
    exact: GoldenResults,
    vector_main: GoldenResults,
    hnsw_kernel: GoldenResults,
    dfrr_static: GoldenResults,
    dfrr_query_aware: GoldenResults,
}

#[derive(Debug, Serialize)]
struct JsonReport {
    repos: Vec<String>,
    max_chunks: usize,
    dimension: usize,
    embed_mode: String,
    chunk_mode: String,
    query_count: usize,
    top_k: usize,
    query_noise: f32,
    cluster_count: usize,
    centroid_mode: String,
    fallback_mode: String,
    qa_mode: String,
    qa_probe_count: usize,
    qa_min_cluster_size: usize,
    seed: u64,
    corpus: CorpusStats,
    build_ms: f64,
    configs: Vec<ConfigSummary>,
    best_query_aware_config: String,
    lift_min: f64,
    lift_max: f64,
}

#[derive(Debug)]
struct Splitmix64 {
    state: u64,
}

impl Splitmix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        let bytes = self.next_u64().to_le_bytes();
        let numerator = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let ratio = f64::from(numerator) / f64::from(u32::MAX);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "f64→f32 intentional for RNG output"
        )]
        {
            ratio.mul_add(2.0, -1.0) as f32
        }
    }

    fn next_index(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        let bound_u64 = u64::try_from(bound).unwrap_or(u64::MAX);
        let raw = self.next_u64() % bound_u64;
        usize::try_from(raw).unwrap_or(0)
    }
}

fn main() {
    match run() {
        Ok(()) => {},
        Err(error) => {
            eprintln!("dfrr_bench_compare failed: {error}");
            std::process::exit(1);
        },
    }
}

fn run() -> BenchResult<()> {
    let mut args = parse_args()?;

    // Create shared runtime for async operations (splitter + embedding).
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| format!("tokio runtime init failed: {error}"))?;

    eprintln!(
        "chunk_mode: {} | embed_mode: {} | model_dir: {}",
        chunk_mode_label(args.chunk_mode),
        embed_mode_label(args.embed_mode),
        args.onnx_model_dir
            .as_deref()
            .map_or("<none>".to_string(), |p| p.display().to_string()),
    );

    // Phase 1: Read ALL chunks from every repo (no per-repo cap).
    let splitter = TreeSitterSplitter::default();
    let mut repo_pools: Vec<(String, Vec<Chunk>, CorpusStats)> = Vec::new();
    let mut grand_total_chunks = 0usize;
    let mut total_files_seen = 0usize;
    let mut total_files_ignored = 0usize;
    let mut total_lines = 0usize;
    let mut total_words = 0usize;
    let mut total_chars = 0usize;

    for repo_path in &args.repo_paths {
        let (chunks, stats) = match args.chunk_mode {
            ChunkMode::Line => read_repo_chunks_line(repo_path),
            ChunkMode::Ast => read_repo_chunks_ast(repo_path, &splitter, &runtime),
        };
        let repo_name = repo_path.display().to_string();
        total_files_seen = total_files_seen.saturating_add(stats.files_seen);
        total_files_ignored = total_files_ignored.saturating_add(stats.files_ignored);
        total_lines = total_lines.saturating_add(stats.lines_used);
        total_words = total_words.saturating_add(stats.words_used);
        total_chars = total_chars.saturating_add(stats.chars_used);
        grand_total_chunks = grand_total_chunks.saturating_add(chunks.len());
        eprintln!("  repo {}: {} chunks", repo_name, chunks.len(),);
        repo_pools.push((repo_name, chunks, stats));
    }

    if grand_total_chunks == 0 {
        let paths: Vec<_> = args
            .repo_paths
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        return Err(format!(
            "no usable source chunks found under any of: {}",
            paths.join(", ")
        ));
    }

    eprintln!(
        "Total corpus: {} chunks across {} repos → sampling {} proportionally",
        grand_total_chunks,
        repo_pools.len(),
        args.max_chunks,
    );

    // Phase 1.5: Golden seeding — pin chunks from golden target files so
    // they're always present regardless of proportional sampling budget.
    // This guarantees golden query evaluation has target chunks at every N.
    let golden_target_files = load_golden_target_files(&args);
    let mut pinned_chunks: Vec<Chunk> = Vec::new();
    const MAX_PINNED_PER_FILE: usize = 10;

    if !golden_target_files.is_empty() {
        let mut file_pin_counts: HashMap<String, usize> = HashMap::new();

        for (_, chunks, _) in &mut repo_pools {
            // Sort for deterministic pinning selection.
            chunks.sort_by(|a, b| a.text.cmp(&b.text));

            let old = chunks.drain(..).collect::<Vec<_>>();
            let mut rest = Vec::with_capacity(old.len());

            for chunk in old {
                let is_target = golden_target_files
                    .iter()
                    .any(|target| chunk.file_path.ends_with(target.as_str()));
                if is_target {
                    let count = file_pin_counts.entry(chunk.file_path.clone()).or_insert(0);
                    if *count < MAX_PINNED_PER_FILE {
                        *count += 1;
                        pinned_chunks.push(chunk);
                        continue;
                    }
                }
                rest.push(chunk);
            }

            *chunks = rest;
        }

        // Cap total pinned at budget.
        if pinned_chunks.len() > args.max_chunks {
            pinned_chunks.truncate(args.max_chunks);
        }

        let unique_files = file_pin_counts.len();
        eprintln!(
            "Golden seeding: pinned {} chunks from {} target files (budget remaining: {})",
            pinned_chunks.len(),
            unique_files,
            args.max_chunks.saturating_sub(pinned_chunks.len()),
        );
    }

    let pinned_count = pinned_chunks.len();
    let proportional_budget = args.max_chunks.saturating_sub(pinned_count);

    // Phase 2: Proportional sampling — each repo contributes in proportion
    // to its share of the remaining pool, after golden seeding extraction.
    let remaining_pool_total: usize = repo_pools.iter().map(|(_, c, _)| c.len()).sum();
    let mut rng = Splitmix64::new(args.seed ^ 0x4265_6E63_685F_5368);
    let mut all_chunks: Vec<Chunk> = Vec::with_capacity(args.max_chunks);

    // Start with guaranteed golden chunks.
    all_chunks.extend(pinned_chunks);

    if proportional_budget > 0 && remaining_pool_total > 0 {
        for (repo_name, mut chunks, _stats) in repo_pools {
            let proportion = chunks.len() as f64 / remaining_pool_total as f64;
            let repo_quota = (proportion * proportional_budget as f64).round() as usize;
            let take = repo_quota.min(chunks.len());

            // Deterministic sort by text, then shuffle within repo, then take quota.
            chunks.sort_by(|a, b| a.text.cmp(&b.text));
            fisher_yates_shuffle(&mut chunks, &mut rng);
            chunks.truncate(take);
            eprintln!(
                "  sampling {}: {}/{} ({:.1}%)",
                repo_name,
                take,
                chunks.len() + (repo_quota.saturating_sub(take)),
                proportion * 100.0
            );
            all_chunks.extend(chunks);
        }
    }

    // Final shuffle of the combined pool.
    all_chunks.sort_by(|a, b| a.text.cmp(&b.text));
    fisher_yates_shuffle(&mut all_chunks, &mut rng);

    // Trim to exact max_chunks (rounding may overshoot by 1).
    let real_count = all_chunks.len().min(args.max_chunks);
    all_chunks.truncate(real_count);

    // Split chunks into texts + provenance (parallel arrays, same index = same chunk).
    let (texts, provenance): (Vec<String>, Vec<String>) = all_chunks
        .into_iter()
        .map(|chunk| (chunk.text, chunk.file_path))
        .unzip();

    // Embed real chunks using the selected strategy.
    let mut vectors = match args.embed_mode {
        EmbedMode::Onnx => embed_chunks_onnx(&texts, &args, &runtime)?,
        EmbedMode::Hash => texts
            .iter()
            .map(|chunk| embed_text_to_unit_vector(chunk, args.dimension))
            .collect(),
    };
    // Update dimension from actual vectors (ONNX auto-detects from model).
    if let Some(first) = vectors.first() {
        args.dimension = first.len();
    }

    // Pad with synthetic vectors if max_chunks > real_count.
    // Synthetic chunks have no provenance (won't match any golden query).
    let mut provenance = provenance;
    if args.max_chunks > real_count {
        let needed = args.max_chunks - real_count;
        let synthetic = match args.embed_mode {
            EmbedMode::Onnx => {
                // Embed synthetic text through ONNX to keep distribution consistent.
                let synthetic_texts = generate_synthetic_texts(&texts, needed, args.seed);
                embed_chunks_onnx(&synthetic_texts, &args, &runtime)?
            },
            EmbedMode::Hash => pad_with_synthetic(needed, args.dimension, args.seed),
        };
        vectors.extend(synthetic);
        // Pad provenance with empty strings for synthetic chunks.
        provenance.resize(vectors.len(), String::new());
    }

    // Drop text corpus — only vectors and provenance are needed from here.
    drop(texts);

    let corpus_stats = CorpusStats {
        files_seen: total_files_seen,
        files_ignored: total_files_ignored,
        chunks_used: vectors.len(),
        lines_used: total_lines,
        words_used: total_words,
        chars_used: total_chars,
    };

    // Load and embed golden queries if path is provided.
    let golden_data = load_and_embed_golden_queries(&args, &provenance, &runtime)?;

    let queries = build_queries(&vectors, args.query_count, args.query_noise, args.seed);

    if queries.is_empty() {
        return Err("failed to build query set".to_string());
    }

    let vectors_store =
        Float32Vectors::from_f32(&vectors).map_err(|error| format!("vector store: {error}"))?;
    let centroids =
        build_seed_centroids(&vectors, args.cluster_count, args.centroid_mode, args.seed);
    let (rank_index, default_cluster) = build_rank_index(&vectors, &centroids)?;

    // Drop the original Vec<Vec<f32>> to reclaim ~1.5GB at N=1M/384-dim.
    // Only `vectors_store` (contiguous layout) is needed from here on.
    drop(vectors);

    let fallback_cluster = match args.fallback_mode {
        FallbackMode::Fixed => Some(default_cluster),
        FallbackMode::None => None,
    };
    let query_strategy = match args.qa_mode {
        QueryAwareMode::Nearest => QueryRankStrategy::nearest_centroid(fallback_cluster),
        QueryAwareMode::MultiProbe => QueryRankStrategy::nearest_centroid_multi_probe(
            fallback_cluster,
            args.qa_probe_count.max(1),
            args.qa_min_cluster_size,
        ),
    };

    let dimension_u32 = u32::try_from(args.dimension)
        .map_err(|_| format!("dimension overflow: {}", args.dimension))?;

    let mut summaries = Vec::with_capacity(SWEEP_CONFIGS.len());
    for sweep in SWEEP_CONFIGS {
        let summary = run_sweep_config(
            &vectors_store,
            &queries,
            &rank_index,
            default_cluster,
            query_strategy,
            args.top_k,
            dimension_u32,
            sweep,
            golden_data.as_ref(),
            &provenance,
        )?;
        summaries.push(summary);
    }

    if args.json {
        print_json_report(&args, &corpus_stats, &summaries)?;
    } else {
        print_text_report(&args, &corpus_stats, &summaries);
    }

    Ok(())
}

fn next_arg_value(args: &mut impl Iterator<Item = String>, flag: &str) -> BenchResult<String> {
    args.next()
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn parse_usize_arg(
    args: &mut impl Iterator<Item = String>,
    flag: &str,
    min: usize,
) -> BenchResult<usize> {
    let value: usize = next_arg_value(args, flag)?
        .parse()
        .map_err(|_| format!("invalid {flag} value"))?;
    if value < min {
        return Err(format!("{flag} must be >= {min}"));
    }
    Ok(value)
}

fn parse_args() -> BenchResult<BenchArgs> {
    let mut args = env::args().skip(1);
    let mut repo_paths: Vec<PathBuf> = Vec::new();
    let mut max_chunks = DEFAULT_MAX_CHUNKS;
    let mut dimension = DEFAULT_DIMENSION;
    let mut query_count = DEFAULT_QUERY_COUNT;
    let mut top_k = DEFAULT_TOP_K;
    let mut query_noise = DEFAULT_QUERY_NOISE;
    let mut cluster_count = CLUSTER_COUNT;
    let mut centroid_mode = CentroidMode::Stride;
    let mut fallback_mode = FallbackMode::Fixed;
    let mut qa_mode = QueryAwareMode::Nearest;
    let mut qa_probe_count = 3usize;
    let mut qa_min_cluster_size = 64usize;
    let mut seed = DEFAULT_SEED;
    let mut json = false;
    let mut onnx_model_dir: Option<PathBuf> = None;
    let mut embed_mode_explicit: Option<EmbedMode> = None;
    let mut embed_batch_size = DEFAULT_EMBED_BATCH_SIZE;
    let mut golden_queries_path: Option<PathBuf> = None;
    let mut chunk_mode = ChunkMode::Ast;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--repo" => {
                let path_str = next_arg_value(&mut args, "--repo")?;
                for part in path_str.split(',') {
                    let trimmed = part.trim();
                    if !trimmed.is_empty() {
                        repo_paths.push(PathBuf::from(trimmed));
                    }
                }
            },
            "--max-chunks" => max_chunks = parse_usize_arg(&mut args, "--max-chunks", 1)?,
            "--dim" => dimension = parse_usize_arg(&mut args, "--dim", 1)?,
            "--queries" => query_count = parse_usize_arg(&mut args, "--queries", 1)?,
            "--top-k" => top_k = parse_usize_arg(&mut args, "--top-k", 1)?,
            "--query-noise" => {
                query_noise = next_arg_value(&mut args, "--query-noise")?
                    .parse()
                    .map_err(|_| "invalid --query-noise value".to_string())?;
                if !(0.0..=1.0).contains(&query_noise) {
                    return Err("--query-noise must be in [0.0, 1.0]".to_string());
                }
            },
            "--cluster-count" => {
                cluster_count = parse_usize_arg(&mut args, "--cluster-count", 1)?;
            },
            "--centroid-mode" => {
                centroid_mode = match next_arg_value(&mut args, "--centroid-mode")?.as_str() {
                    "stride" => CentroidMode::Stride,
                    "random" => CentroidMode::RandomSample,
                    _ => return Err("--centroid-mode must be one of: stride, random".to_string()),
                };
            },
            "--fallback" => {
                fallback_mode = match next_arg_value(&mut args, "--fallback")?.as_str() {
                    "fixed" => FallbackMode::Fixed,
                    "none" => FallbackMode::None,
                    _ => return Err("--fallback must be one of: fixed, none".to_string()),
                };
            },
            "--qa-mode" => {
                qa_mode = match next_arg_value(&mut args, "--qa-mode")?.as_str() {
                    "nearest" => QueryAwareMode::Nearest,
                    "multiprobe" => QueryAwareMode::MultiProbe,
                    _ => return Err("--qa-mode must be one of: nearest, multiprobe".to_string()),
                };
            },
            "--qa-probe-count" => {
                qa_probe_count = parse_usize_arg(&mut args, "--qa-probe-count", 1)?;
            },
            "--qa-min-cluster-size" => {
                qa_min_cluster_size = parse_usize_arg(&mut args, "--qa-min-cluster-size", 0)?;
            },
            "--seed" => {
                seed = next_arg_value(&mut args, "--seed")?
                    .parse()
                    .map_err(|_| "invalid --seed value".to_string())?;
            },
            "--onnx-model-dir" => {
                onnx_model_dir = Some(PathBuf::from(next_arg_value(
                    &mut args,
                    "--onnx-model-dir",
                )?));
            },
            "--embed-mode" => {
                embed_mode_explicit =
                    Some(match next_arg_value(&mut args, "--embed-mode")?.as_str() {
                        "onnx" => EmbedMode::Onnx,
                        "hash" => EmbedMode::Hash,
                        _ => return Err("--embed-mode must be one of: onnx, hash".to_string()),
                    });
            },
            "--embed-batch-size" => {
                embed_batch_size = parse_usize_arg(&mut args, "--embed-batch-size", 1)?;
            },
            "--golden-queries" => {
                golden_queries_path = Some(PathBuf::from(next_arg_value(
                    &mut args,
                    "--golden-queries",
                )?));
            },
            "--chunk-mode" => {
                chunk_mode = match next_arg_value(&mut args, "--chunk-mode")?.as_str() {
                    "line" => ChunkMode::Line,
                    "ast" => ChunkMode::Ast,
                    _ => return Err("--chunk-mode must be one of: line, ast".to_string()),
                };
            },
            "--json" => json = true,
            "--help" | "-h" => {
                print_usage();
                std::process::exit(0);
            },
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    if repo_paths.is_empty() {
        repo_paths.push(PathBuf::from(DEFAULT_REPO_PATH));
    }

    // Resolve ONNX model directory: CLI flag > env var > default path.
    if onnx_model_dir.is_none() {
        if let Ok(env_dir) = env::var("SCA_EMBEDDING_ONNX_MODEL_DIR") {
            if !env_dir.is_empty() {
                onnx_model_dir = Some(PathBuf::from(env_dir));
            }
        }
    }
    if onnx_model_dir.is_none() {
        let default = PathBuf::from(DEFAULT_ONNX_MODEL_DIR);
        if default.is_dir() {
            onnx_model_dir = Some(default);
        }
    }

    // Resolve embed mode: explicit flag > auto-detect from model dir availability.
    let embed_mode = embed_mode_explicit.unwrap_or_else(|| {
        if onnx_model_dir.as_ref().is_some_and(|dir| dir.is_dir()) {
            EmbedMode::Onnx
        } else {
            EmbedMode::Hash
        }
    });

    // Resolve golden queries path: CLI flag > default path if it exists.
    if golden_queries_path.is_none() {
        let default = PathBuf::from(DEFAULT_GOLDEN_QUERIES_PATH);
        if default.is_file() {
            golden_queries_path = Some(default);
        }
    }

    Ok(BenchArgs {
        repo_paths,
        max_chunks,
        dimension,
        query_count,
        top_k,
        query_noise,
        cluster_count,
        centroid_mode,
        fallback_mode,
        qa_mode,
        qa_probe_count,
        qa_min_cluster_size,
        seed,
        json,
        onnx_model_dir,
        embed_mode,
        embed_batch_size,
        golden_queries_path,
        chunk_mode,
    })
}

fn print_usage() {
    println!(
        "dfrr_bench_compare.rs -- real-corpus benchmark matrix\n\
        --repo <path>        codebase root (repeatable, comma-separated; default: tmp/dspy/dspy)\n\
        --max-chunks <n>     target corpus size; pads with synthetic if real < n (default: 1000)\n\
        --dim <n>            vector dimension (default: 192 for hash, auto-detected for onnx)\n\
        --queries <n>        query count (default: 200)\n\
        --top-k <n>          top-k for recall and latency (default: 10)\n\
        --query-noise <f>    query perturbation in [0,1] (default: 0.0)\n\
        --cluster-count <n>  centroid/rank clusters (default: 8)\n\
        --centroid-mode <stride|random> centroid initialization (default: stride)\n\
        --fallback <fixed|none> query-aware routing fallback (default: fixed)\n\
        --qa-mode <nearest|multiprobe> query-aware routing strategy (default: nearest)\n\
        --qa-probe-count <n> probed centroids for multiprobe (default: 3)\n\
        --qa-min-cluster-size <n> minimum accepted cluster size in multiprobe (default: 64)\n\
        --seed <u64>         deterministic seed (default: 15401181094845556365)\n\
        --json               emit machine-readable JSON report\n\
        --onnx-model-dir <path> ONNX model directory (default: env SCA_EMBEDDING_ONNX_MODEL_DIR,\n\
                             then .context/models/onnx/Xenova-all-MiniLM-L6-v2)\n\
        --embed-mode <onnx|hash> embedding strategy (default: onnx if model dir exists, else hash)\n\
        --embed-batch-size <n> batch size for ONNX embedding (default: 64)\n\
        --chunk-mode <line|ast> chunking strategy: line (per-line) or ast (tree-sitter) (default: ast)\n\
        --golden-queries <path> golden queries JSON file (default: benchmarks/golden_queries.json if exists)"
    );
}

fn run_sweep_config(
    vectors_store: &Float32Vectors,
    queries: &[Vec<f32>],
    rank_index: &RankIndex,
    default_cluster: ClusterId,
    query_strategy: QueryRankStrategy,
    top_k: usize,
    dimension_u32: u32,
    sweep: SweepConfig,
    golden_data: Option<&GoldenData>,
    provenance: &[String],
) -> BenchResult<ConfigSummary> {
    let vector_index = build_vector_main_index(vectors_store, dimension_u32, sweep)?;

    let mut graph = FlatGraph::new(16, 32).map_err(|error| format!("graph init: {error}"))?;
    let dfrr_config = DfrrConfig {
        max_neighbors: 32,
        ef_construction: 200,
        ef_search: sweep.ef_search,
        max_levels: 16,
    };
    let build_start = Instant::now();
    build_graph(&mut graph, vectors_store, dfrr_config)
        .map_err(|error| format!("graph build [{}]: {error}", sweep.name))?;
    let build_ms = duration_ms(build_start.elapsed());

    let hnsw_config = DfrrSearchConfig::new(sweep.ef_search);
    let dfrr_loop_config = DfrrLoopConfig {
        frontier: FrontierConfig {
            pull_size: sweep.pull_size,
            ..FrontierConfig::default()
        },
        pivots: PivotConfig {
            pivot_count: sweep.pivot_count,
            ..PivotConfig::default()
        },
        max_iterations: MaxIterations::new_unchecked(sweep.max_iterations),
        ef_search: semantic_code_dfrr_hnsw::EfSearch::new_unchecked(sweep.ef_search),
        ..DfrrLoopConfig::default()
    };

    let mut exact_acc = AlgoAccumulator::default();
    let mut vector_acc = AlgoAccumulator::default();
    let mut kernel_hnsw_acc = AlgoAccumulator::default();
    let mut dfrr_static_acc = AlgoAccumulator::default();
    let mut dfrr_query_acc = AlgoAccumulator::default();

    for query in queries {
        let t0 = Instant::now();
        let exact_nodes = exact_top_k_node_ids(vectors_store, query, top_k)?;
        let exact_latency_ms = duration_ms(t0.elapsed());
        exact_acc.push(exact_latency_ms, 1.0, 0);
        exact_acc.push_multi_k_recall(1.0, 1.0, 1.0);
        exact_acc.push_rr(1.0); // Exact search trivially has RR=1.0

        let t1 = Instant::now();
        let baseline = vector_index
            .search(query, top_k)
            .map_err(|error| format!("vector baseline search [{}]: {error}", sweep.name))?
            .matches;
        let baseline_latency_ms = duration_ms(t1.elapsed());
        let baseline_nodes = vector_matches_to_node_ids(&baseline)?;
        let baseline_recall = recall_at_k(&exact_nodes, &baseline_nodes);
        let baseline_multi = recall_multi_k(&exact_nodes, &baseline_nodes, top_k);
        let baseline_rr = reciprocal_rank(&exact_nodes, &baseline_nodes);
        vector_acc.push(baseline_latency_ms, baseline_recall, 0);
        vector_acc.push_multi_k_recall(baseline_multi[0], baseline_multi[1], baseline_multi[2]);
        vector_acc.push_rr(baseline_rr);

        let t2 = Instant::now();
        let kernel_hnsw = search_with_stats(&graph, vectors_store, query, top_k, hnsw_config)
            .map_err(|error| format!("kernel hnsw search [{}]: {error}", sweep.name))?;
        let kernel_hnsw_latency_ms = duration_ms(t2.elapsed());
        let kernel_nodes = kernel_results_to_node_ids(&kernel_hnsw.results)?;
        let kernel_recall = recall_at_k(&exact_nodes, &kernel_nodes);
        let kernel_multi = recall_multi_k(&exact_nodes, &kernel_nodes, top_k);
        let kernel_rr = reciprocal_rank(&exact_nodes, &kernel_nodes);
        kernel_hnsw_acc.push(
            kernel_hnsw_latency_ms,
            kernel_recall,
            kernel_hnsw.expansions,
        );
        kernel_hnsw_acc.push_multi_k_recall(kernel_multi[0], kernel_multi[1], kernel_multi[2]);
        kernel_hnsw_acc.push_rr(kernel_rr);

        let t3 = Instant::now();
        let dfrr_static = dfrr_search_with_strategy(
            &graph,
            vectors_store,
            None,
            None,
            query,
            top_k,
            rank_index,
            QueryRankStrategy::StaticCluster {
                cluster_id: default_cluster,
            },
            dfrr_loop_config,
        )
        .map_err(|error| format!("dfrr static search [{}]: {error}", sweep.name))?;
        let dfrr_static_latency_ms = duration_ms(t3.elapsed());
        let dfrr_static_nodes = kernel_results_to_node_ids(&dfrr_static.results)?;
        let dfrr_static_recall = recall_at_k(&exact_nodes, &dfrr_static_nodes);
        let dfrr_static_multi = recall_multi_k(&exact_nodes, &dfrr_static_nodes, top_k);
        let dfrr_static_rr = reciprocal_rank(&exact_nodes, &dfrr_static_nodes);
        dfrr_static_acc.push(
            dfrr_static_latency_ms,
            dfrr_static_recall,
            dfrr_static.expansions,
        );
        dfrr_static_acc.push_multi_k_recall(
            dfrr_static_multi[0],
            dfrr_static_multi[1],
            dfrr_static_multi[2],
        );
        dfrr_static_acc.push_rr(dfrr_static_rr);

        let t4 = Instant::now();
        let dfrr_query_aware = dfrr_search_with_strategy(
            &graph,
            vectors_store,
            None,
            None,
            query,
            top_k,
            rank_index,
            query_strategy,
            dfrr_loop_config,
        )
        .map_err(|error| format!("dfrr query-aware search [{}]: {error}", sweep.name))?;
        let dfrr_query_latency_ms = duration_ms(t4.elapsed());
        let dfrr_query_nodes = kernel_results_to_node_ids(&dfrr_query_aware.results)?;
        let dfrr_query_recall = recall_at_k(&exact_nodes, &dfrr_query_nodes);
        let dfrr_query_multi = recall_multi_k(&exact_nodes, &dfrr_query_nodes, top_k);
        let dfrr_query_rr = reciprocal_rank(&exact_nodes, &dfrr_query_nodes);
        dfrr_query_acc.push(
            dfrr_query_latency_ms,
            dfrr_query_recall,
            dfrr_query_aware.expansions,
        );
        dfrr_query_acc.push_multi_k_recall(
            dfrr_query_multi[0],
            dfrr_query_multi[1],
            dfrr_query_multi[2],
        );
        dfrr_query_acc.push_rr(dfrr_query_rr);
    }

    // Golden query evaluation (if golden queries are loaded).
    let golden = if let Some(gd) = golden_data {
        eprintln!(
            "  [{}] evaluating {} golden queries...",
            sweep.name,
            gd.query_vectors.len()
        );

        let golden_exact = evaluate_golden_queries(gd, vectors_store, provenance, top_k, |q| {
            exact_top_k_node_ids(vectors_store, q, top_k)
        })?;

        let golden_vector = evaluate_golden_queries(gd, vectors_store, provenance, top_k, |q| {
            let matches = vector_index
                .search(q, top_k)
                .map_err(|error| format!("golden vector search: {error}"))?
                .matches;
            vector_matches_to_node_ids(&matches)
        })?;

        let golden_hnsw = evaluate_golden_queries(gd, vectors_store, provenance, top_k, |q| {
            let result = search_with_stats(&graph, vectors_store, q, top_k, hnsw_config)
                .map_err(|error| format!("golden hnsw search: {error}"))?;
            kernel_results_to_node_ids(&result.results)
        })?;

        let golden_dfrr_static =
            evaluate_golden_queries(gd, vectors_store, provenance, top_k, |q| {
                let result = dfrr_search_with_strategy(
                    &graph,
                    vectors_store,
                    None,
                    None,
                    q,
                    top_k,
                    rank_index,
                    QueryRankStrategy::StaticCluster {
                        cluster_id: default_cluster,
                    },
                    dfrr_loop_config,
                )
                .map_err(|error| format!("golden dfrr static search: {error}"))?;
                kernel_results_to_node_ids(&result.results)
            })?;

        let golden_dfrr_qa = evaluate_golden_queries(gd, vectors_store, provenance, top_k, |q| {
            let result = dfrr_search_with_strategy(
                &graph,
                vectors_store,
                None,
                None,
                q,
                top_k,
                rank_index,
                query_strategy,
                dfrr_loop_config,
            )
            .map_err(|error| format!("golden dfrr qa search: {error}"))?;
            kernel_results_to_node_ids(&result.results)
        })?;

        Some(GoldenConfigResults {
            exact: golden_exact,
            vector_main: golden_vector,
            hnsw_kernel: golden_hnsw,
            dfrr_static: golden_dfrr_static,
            dfrr_query_aware: golden_dfrr_qa,
        })
    } else {
        None
    };

    Ok(ConfigSummary {
        config: sweep,
        build_ms,
        exact: exact_acc.summarize(),
        vector_main: vector_acc.summarize(),
        hnsw_kernel: kernel_hnsw_acc.summarize(),
        dfrr_static: dfrr_static_acc.summarize(),
        dfrr_query_aware: dfrr_query_acc.summarize(),
        golden,
    })
}

fn build_vector_main_index(
    store: &Float32Vectors,
    dimension_u32: u32,
    sweep: SweepConfig,
) -> BenchResult<VectorIndex> {
    let ef_search = usize::try_from(sweep.ef_search)
        .map_err(|_| format!("ef_search overflow: {}", sweep.ef_search))?;

    let count = store.len();
    let mut index = VectorIndex::new(
        dimension_u32,
        HnswParams {
            max_nb_connection: 32,
            max_layer: 16,
            ef_construction: 200,
            ef_search,
            max_elements: count.max(1),
            min_norm_squared: 1e-30,
        },
    )
    .map_err(|error| format!("vector index new [{}]: {error}", sweep.name))?;

    let mut records = Vec::with_capacity(count);
    for idx in 0..count {
        let node = NodeId::try_from_usize(idx)
            .map_err(|error| format!("node id [{}]: {error}", sweep.name))?;
        let slice = match store
            .vector_slice(node)
            .map_err(|error| format!("vector slice [{}]: {error}", sweep.name))?
        {
            StoredVectorSlice::F32(s) => s,
            StoredVectorSlice::U8(_) => {
                return Err(format!("unexpected quantized store in [{}]", sweep.name));
            },
        };
        records.push(VectorRecord {
            id: idx.to_string().into_boxed_str(),
            vector: slice.to_vec(),
        });
    }

    index
        .insert(records)
        .map_err(|error| format!("vector index insert [{}]: {error}", sweep.name))?;
    Ok(index)
}

/// Collected file entry with pre-read content and relative path.
struct RepoFile {
    relative_path: String,
    content: String,
}

/// Walk a repository directory and collect all readable target source files.
///
/// Returns `(files, files_ignored)` — the successfully read source files and
/// the count of entries that were skipped (unreadable, wrong extension, etc.).
fn collect_repo_files(repo_path: &Path) -> (Vec<RepoFile>, usize) {
    let mut files = Vec::new();
    let mut stack = vec![repo_path.to_path_buf()];
    let mut files_ignored = 0usize;

    while let Some(path) = stack.pop() {
        let Ok(metadata) = fs::metadata(&path) else {
            files_ignored = files_ignored.saturating_add(1);
            continue;
        };

        if metadata.is_dir() {
            if path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with('.'))
            {
                continue;
            }
            let Ok(entries) = fs::read_dir(&path) else {
                files_ignored = files_ignored.saturating_add(1);
                continue;
            };

            for entry in entries {
                let Ok(dir_entry) = entry else {
                    files_ignored = files_ignored.saturating_add(1);
                    continue;
                };
                let entry_path = dir_entry.path();
                if entry_path.is_dir() {
                    let dir_name = entry_path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .unwrap_or_default();
                    if matches!(dir_name, ".git" | ".github" | "__pycache__" | "target") {
                        continue;
                    }
                    stack.push(entry_path);
                    continue;
                }
                if is_target_file(&entry_path) {
                    stack.push(entry_path);
                }
            }
            continue;
        }

        if !is_target_file(&path) {
            files_ignored = files_ignored.saturating_add(1);
            continue;
        }

        let relative_path = path
            .strip_prefix(repo_path)
            .unwrap_or(&path)
            .to_string_lossy()
            .to_string();

        match fs::read_to_string(&path) {
            Ok(content) => {
                files.push(RepoFile {
                    relative_path,
                    content,
                });
            },
            Err(_) => {
                files_ignored = files_ignored.saturating_add(1);
            },
        }
    }

    (files, files_ignored)
}

/// Read **all** non-empty source lines from a repository (no per-repo cap).
///
/// The caller is responsible for proportional down-sampling to `max_chunks`.
fn read_repo_chunks_line(repo_path: &Path) -> (Vec<Chunk>, CorpusStats) {
    let (repo_files, files_ignored) = collect_repo_files(repo_path);
    let files_seen = repo_files.len();

    let mut chunks = Vec::new();
    let mut lines_used = 0usize;
    let mut words_used = 0usize;
    let mut chars_used = 0usize;

    for file in &repo_files {
        for line in file.content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            chunks.push(Chunk {
                text: trimmed.to_string(),
                file_path: file.relative_path.clone(),
            });
            lines_used = lines_used.saturating_add(1);
            words_used = words_used.saturating_add(trimmed.split_whitespace().count());
            chars_used = chars_used.saturating_add(trimmed.chars().count());
        }
    }

    (
        chunks,
        CorpusStats {
            files_seen,
            files_ignored,
            chunks_used: lines_used,
            lines_used,
            words_used,
            chars_used,
        },
    )
}

/// Read **all** AST-aware chunks from a repository using tree-sitter splitting.
///
/// Produces multi-line, function-boundary-aware chunks that match the production
/// `SplitterPort` pipeline. Falls back to line-based splitting for languages
/// without a tree-sitter grammar (TOML, YAML, JSON, etc.).
fn read_repo_chunks_ast(
    repo_path: &Path,
    splitter: &TreeSitterSplitter,
    runtime: &tokio::runtime::Runtime,
) -> (Vec<Chunk>, CorpusStats) {
    let (repo_files, mut files_ignored) = collect_repo_files(repo_path);
    let mut files_seen = repo_files.len();

    let mut chunks = Vec::new();
    let mut lines_used = 0usize;
    let mut chunks_used = 0usize;
    let mut words_used = 0usize;
    let mut chars_used = 0usize;

    for file in repo_files {
        let extension = Path::new(&file.relative_path)
            .extension()
            .and_then(|v| v.to_str())
            .unwrap_or_default();
        let language = Language::from_extension(extension);
        let ctx = RequestContext::new_request();
        let options = SplitOptions {
            file_path: Some(file.relative_path.clone().into_boxed_str()),
        };

        let split_result = runtime.block_on(splitter.split(
            &ctx,
            file.content.into_boxed_str(),
            language,
            options,
        ));

        if let Ok(code_chunks) = split_result {
            for code_chunk in &code_chunks {
                let line_count = code_chunk
                    .span
                    .end_line()
                    .saturating_sub(code_chunk.span.start_line())
                    .saturating_add(1);
                lines_used = lines_used.saturating_add(u32_to_usize(line_count));
                let text = code_chunk.content.to_string();
                words_used = words_used.saturating_add(text.split_whitespace().count());
                chars_used = chars_used.saturating_add(text.chars().count());
                chunks.push(Chunk {
                    text,
                    file_path: file.relative_path.clone(),
                });
            }
            chunks_used = chunks_used.saturating_add(code_chunks.len());
        } else {
            // Splitter failed for this file — count it as ignored.
            files_seen = files_seen.saturating_sub(1);
            files_ignored = files_ignored.saturating_add(1);
        }
    }

    (
        chunks,
        CorpusStats {
            files_seen,
            files_ignored,
            chunks_used,
            lines_used,
            words_used,
            chars_used,
        },
    )
}

fn is_target_file(path: &Path) -> bool {
    let Some(file_name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    if file_name.starts_with('.') {
        return false;
    }

    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or_default();
    matches!(
        extension,
        "py" | "rs"
            | "toml"
            | "md"
            | "json"
            | "yaml"
            | "yml"
            | "txt"
            | "js"
            | "ts"
            | "tsx"
            | "jsx"
            | "c"
            | "h"
            | "cpp"
            | "hpp"
            | "java"
            | "go"
            | "sh"
            | "ini"
            | "cfg"
    )
}

fn fisher_yates_shuffle<T>(data: &mut [T], rng: &mut Splitmix64) {
    for i in (1..data.len()).rev() {
        let j = rng.next_index(i + 1);
        data.swap(i, j);
    }
}

const fn embed_mode_label(mode: EmbedMode) -> &'static str {
    match mode {
        EmbedMode::Onnx => "onnx",
        EmbedMode::Hash => "hash",
    }
}

const fn chunk_mode_label(mode: ChunkMode) -> &'static str {
    match mode {
        ChunkMode::Line => "line",
        ChunkMode::Ast => "ast",
    }
}

fn embed_chunks_onnx(
    chunks: &[String],
    args: &BenchArgs,
    runtime: &tokio::runtime::Runtime,
) -> BenchResult<Vec<Vec<f32>>> {
    let model_dir = args
        .onnx_model_dir
        .as_ref()
        .ok_or_else(|| "ONNX model directory not set (use --onnx-model-dir or set SCA_EMBEDDING_ONNX_MODEL_DIR)".to_string())?;

    eprintln!("Initializing ONNX model from {}...", model_dir.display());

    let config = OnnxEmbeddingConfig::new(model_dir.clone());
    let embedder =
        OnnxEmbedding::new(&config).map_err(|error| format!("ONNX model init failed: {error}"))?;

    let ctx = RequestContext::new_request();
    let batch_size = args.embed_batch_size.max(1);
    let total_batches = chunks.len().div_ceil(batch_size);
    let mut all_vectors: Vec<Vec<f32>> = Vec::with_capacity(chunks.len());

    for (batch_idx, batch_chunks) in chunks.chunks(batch_size).enumerate() {
        eprint!(
            "\rEmbedding batch {}/{}...",
            batch_idx.saturating_add(1),
            total_batches
        );

        let texts: Vec<Box<str>> = batch_chunks
            .iter()
            .map(|chunk| chunk.clone().into_boxed_str())
            .collect();

        let request = EmbedBatchRequest { texts };
        let embeddings = runtime
            .block_on(embedder.embed_batch(&ctx, request))
            .map_err(|error| format!("ONNX embed_batch failed: {error}"))?;

        for embedding in embeddings {
            all_vectors.push(embedding.as_slice().to_vec());
        }
    }

    eprintln!(
        "\rEmbedded {} chunks via ONNX ({} dims)    ",
        all_vectors.len(),
        all_vectors.first().map_or(0, Vec::len),
    );

    Ok(all_vectors)
}

fn generate_synthetic_texts(real_chunks: &[String], count: usize, seed: u64) -> Vec<String> {
    // Collect all tokens from real chunks into a pool.
    let mut token_pool: Vec<&str> = Vec::new();
    for chunk in real_chunks {
        for token in chunk.split_whitespace() {
            token_pool.push(token);
        }
    }
    if token_pool.is_empty() {
        // Fallback: generate trivially distinct texts.
        return (0..count).map(|i| format!("synthetic token {i}")).collect();
    }

    let mut rng = Splitmix64::new(seed ^ 0x5379_6E74_5478_7473);
    let mut synthetic = Vec::with_capacity(count);

    for _ in 0..count {
        // Each synthetic text is 8..24 tokens randomly sampled from the pool.
        let token_count = 8 + rng.next_index(17); // 8..24
        let mut line = String::with_capacity(token_count * 8);
        for j in 0..token_count {
            if j > 0 {
                line.push(' ');
            }
            let idx = rng.next_index(token_pool.len());
            if let Some(token) = token_pool.get(idx) {
                line.push_str(token);
            }
        }
        synthetic.push(line);
    }

    synthetic
}

fn pad_with_synthetic(count: usize, dimension: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = Splitmix64::new(seed ^ 0x5379_6E74_6845_7469);
    let mut result = Vec::with_capacity(count);
    for _ in 0..count {
        let mut vector = Vec::with_capacity(dimension);
        let mut norm_sq = 0.0_f32;
        for _ in 0..dimension {
            let value = rng.next_f32();
            norm_sq += value * value;
            vector.push(value);
        }
        if norm_sq > 0.0 {
            let scale = norm_sq.sqrt().recip();
            for value in &mut vector {
                *value *= scale;
            }
        }
        result.push(vector);
    }
    result
}

// ─── Golden query loading and evaluation ────────────────────────────

/// Extract unique golden target file paths from the golden queries JSON.
/// Used for guaranteed seeding before proportional sampling — ensures
/// chunks from these files are always present in the corpus.
fn load_golden_target_files(args: &BenchArgs) -> HashSet<String> {
    let Some(path) = &args.golden_queries_path else {
        return HashSet::new();
    };
    let Ok(json_str) = fs::read_to_string(path) else {
        return HashSet::new();
    };
    let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&json_str) else {
        return HashSet::new();
    };
    let Some(repos) = parsed.get("repos").and_then(|v| v.as_object()) else {
        return HashSet::new();
    };

    let mut target_files = HashSet::new();
    for (_repo_name, repo_val) in repos {
        if let Some(queries) = repo_val.get("queries").and_then(|v| v.as_array()) {
            for query in queries {
                if let Some(file) = query.get("expected_file").and_then(|v| v.as_str()) {
                    target_files.insert(file.to_string());
                }
            }
        }
    }
    target_files
}

/// Holds embedded golden queries ready for evaluation.
struct GoldenData {
    /// Embedded query vectors (one per golden query).
    query_vectors: Vec<Vec<f32>>,
    /// Expected file path suffix for each golden query (matched against provenance).
    expected_files: Vec<String>,
}

/// Load golden queries from JSON, filter to repos present in the corpus,
/// and embed them using the same embedding strategy.
fn load_and_embed_golden_queries(
    args: &BenchArgs,
    provenance: &[String],
    runtime: &tokio::runtime::Runtime,
) -> BenchResult<Option<GoldenData>> {
    let Some(path) = &args.golden_queries_path else {
        return Ok(None);
    };
    let json_str =
        fs::read_to_string(path).map_err(|error| format!("golden queries read failed: {error}"))?;

    // Minimal JSON parsing — extract "query" and "expected_file" from each repo's queries.
    let parsed: serde_json::Value = serde_json::from_str(&json_str)
        .map_err(|error| format!("golden queries JSON parse failed: {error}"))?;

    let repos = parsed
        .get("repos")
        .and_then(|v| v.as_object())
        .ok_or_else(|| "golden queries JSON missing 'repos' object".to_string())?;

    // Build set of file paths present in the corpus for filtering.
    let corpus_files: HashSet<&str> = provenance.iter().map(|s| s.as_str()).collect();

    let mut golden_queries: Vec<GoldenQuery> = Vec::new();
    for (repo_name, repo_val) in repos {
        let Some(queries_arr) = repo_val.get("queries").and_then(|v| v.as_array()) else {
            continue;
        };
        for query_val in queries_arr {
            let Some(query_text) = query_val.get("query").and_then(|v| v.as_str()) else {
                continue;
            };
            let Some(expected_file) = query_val.get("expected_file").and_then(|v| v.as_str())
            else {
                continue;
            };

            // Only include golden queries whose expected file has chunks in the corpus.
            let file_in_corpus = corpus_files
                .iter()
                .any(|path| path.ends_with(expected_file));
            if !file_in_corpus {
                eprintln!(
                    "  golden query skipped (no corpus chunks): repo={repo_name} file={expected_file}"
                );
                continue;
            }

            golden_queries.push(GoldenQuery {
                query: query_text.to_string(),
                expected_file: expected_file.to_string(),
                repo: repo_name.clone(),
            });
        }
    }

    if golden_queries.is_empty() {
        eprintln!("No golden queries matched corpus files — skipping golden evaluation.");
        return Ok(None);
    }

    eprintln!(
        "Loaded {} golden queries from {} (filtered to corpus)",
        golden_queries.len(),
        path.display()
    );

    // Embed golden query texts using the same strategy as the corpus.
    let query_strings: Vec<String> = golden_queries.iter().map(|gq| gq.query.clone()).collect();
    let query_vectors = match args.embed_mode {
        EmbedMode::Onnx => embed_chunks_onnx(&query_strings, args, runtime)?,
        EmbedMode::Hash => query_strings
            .iter()
            .map(|text| embed_text_to_unit_vector(text, args.dimension))
            .collect(),
    };

    let expected_files = golden_queries
        .iter()
        .map(|gq| gq.expected_file.clone())
        .collect();

    Ok(Some(GoldenData {
        query_vectors,
        expected_files,
    }))
}

/// Evaluate golden queries against a search function.
///
/// Returns `GoldenResults` with hit@{1,3,5,K}, golden MRR, and recall@K.
fn evaluate_golden_queries<F>(
    golden: &GoldenData,
    store: &Float32Vectors,
    provenance: &[String],
    top_k: usize,
    mut search_fn: F,
) -> BenchResult<GoldenResults>
where
    F: FnMut(&[f32]) -> BenchResult<Vec<usize>>,
{
    let total = golden.query_vectors.len();
    if total == 0 {
        return Ok(GoldenResults {
            total: 0,
            golden_hit_at_1: 0.0,
            golden_hit_at_3: 0.0,
            golden_hit_at_5: 0.0,
            golden_hit_at_10: 0.0,
            golden_mrr: 0.0,
            recall_at_k: 0.0,
        });
    }

    let mut hit_at_1_sum = 0.0_f64;
    let mut hit_at_3_sum = 0.0_f64;
    let mut hit_at_5_sum = 0.0_f64;
    let mut hit_at_10_sum = 0.0_f64;
    let mut mrr_sum = 0.0_f64;
    let mut recall_sum = 0.0_f64;

    for (idx, query_vec) in golden.query_vectors.iter().enumerate() {
        let expected_file = golden
            .expected_files
            .get(idx)
            .map(|s| s.as_str())
            .unwrap_or("");

        // Brute-force ground truth for this golden query.
        let exact_nodes = exact_top_k_node_ids(store, query_vec, top_k)?;

        // Search via the algorithm under test.
        let algo_nodes = search_fn(query_vec)?;

        // recall@K: fraction of exact top-K that appear in algo's top-K.
        let gt_set: HashSet<usize> = exact_nodes.iter().copied().collect();
        let algo_set: HashSet<usize> = algo_nodes.iter().take(top_k).copied().collect();
        let overlap = gt_set.intersection(&algo_set).count();
        let k = gt_set.len().max(1);
        recall_sum += usize_to_f64(overlap) / usize_to_f64(k);

        // Golden hit@K: does any chunk from expected_file appear in algo's top-K?
        // Check at each K threshold.
        let has_hit_at = |k_val: usize| -> bool {
            algo_nodes.iter().take(k_val).any(|&node| {
                provenance
                    .get(node)
                    .is_some_and(|path| path.ends_with(expected_file))
            })
        };
        if has_hit_at(1) {
            hit_at_1_sum += 1.0;
        }
        if has_hit_at(3) {
            hit_at_3_sum += 1.0;
        }
        if has_hit_at(5) {
            hit_at_5_sum += 1.0;
        }
        if has_hit_at(top_k.max(10)) {
            hit_at_10_sum += 1.0;
        }

        // Golden MRR: reciprocal rank of first chunk from expected_file.
        let first_relevant_rank = algo_nodes.iter().position(|&node| {
            provenance
                .get(node)
                .is_some_and(|path| path.ends_with(expected_file))
        });
        if let Some(pos) = first_relevant_rank {
            mrr_sum += 1.0 / usize_to_f64(pos + 1);
        }
    }

    let total_f = usize_to_f64(total);
    Ok(GoldenResults {
        total,
        golden_hit_at_1: hit_at_1_sum / total_f,
        golden_hit_at_3: hit_at_3_sum / total_f,
        golden_hit_at_5: hit_at_5_sum / total_f,
        golden_hit_at_10: hit_at_10_sum / total_f,
        golden_mrr: mrr_sum / total_f,
        recall_at_k: recall_sum / total_f,
    })
}

// ─── End golden query functions ─────────────────────────────────────

fn embed_text_to_unit_vector(text: &str, dim: usize) -> Vec<f32> {
    let mut vector = vec![0.0_f32; dim];
    for token in text.split_whitespace() {
        let hash = hash_u64(token);
        let idx_a = usize::try_from(hash).unwrap_or(usize::MAX) % dim;
        let idx_b = usize::try_from(hash.rotate_left(17)).unwrap_or(usize::MAX) % dim;
        let sign = if hash & 1 == 0 { 1.0_f32 } else { -1.0_f32 };
        let token_len = u16::try_from(token.len()).unwrap_or(u16::MAX);
        let weight = 1.0_f32 / (1.0 + f32::from(token_len));
        if let Some(va) = vector.get_mut(idx_a) {
            *va += sign * weight;
        }
        if let Some(vb) = vector.get_mut(idx_b) {
            *vb -= sign * weight * 0.5;
        }
    }
    normalize_vector(&mut vector);
    vector
}

fn build_queries(
    vectors: &[Vec<f32>],
    query_count: usize,
    noise_scale: f32,
    seed: u64,
) -> Vec<Vec<f32>> {
    if vectors.is_empty() {
        return Vec::new();
    }
    let mut rng = Splitmix64::new(seed);
    let count = query_count.min(vectors.len()).max(1);
    let mut queries = Vec::with_capacity(count);

    for _ in 0..count {
        let idx = rng.next_index(vectors.len());
        let Some(base) = vectors.get(idx) else {
            continue;
        };
        let mut query = base.clone();
        if noise_scale > 0.0 {
            for value in &mut query {
                *value += rng.next_f32() * noise_scale;
            }
        }
        normalize_vector(&mut query);
        queries.push(query);
    }

    queries
}

fn build_seed_centroids(
    vectors: &[Vec<f32>],
    cluster_count: usize,
    mode: CentroidMode,
    seed: u64,
) -> Vec<Vec<f32>> {
    if vectors.is_empty() {
        return Vec::new();
    }

    let count = cluster_count.min(vectors.len()).max(1);
    let mut centroids = Vec::with_capacity(count);
    match mode {
        CentroidMode::Stride => {
            for i in 0..count {
                let idx = i.saturating_mul(vectors.len()) / count;
                if let Some(v) = vectors.get(idx) {
                    centroids.push(v.clone());
                }
            }
        },
        CentroidMode::RandomSample => {
            let mut rng = Splitmix64::new(seed ^ 0xA1F0_0D11_CAFE_1234);
            let mut used = HashSet::with_capacity(count);
            while centroids.len() < count {
                let idx = rng.next_index(vectors.len());
                if used.insert(idx)
                    && let Some(v) = vectors.get(idx)
                {
                    centroids.push(v.clone());
                }
            }
        },
    }
    centroids
}

fn build_rank_index(
    vectors: &[Vec<f32>],
    centroids: &[Vec<f32>],
) -> BenchResult<(RankIndex, ClusterId)> {
    if centroids.is_empty() {
        return Err("centroids cannot be empty".to_string());
    }

    let mut assignments = Vec::with_capacity(vectors.len());
    for (idx, vector) in vectors.iter().enumerate() {
        let (cluster_idx, distance) = nearest_centroid(vector, centroids)?;
        assignments.push(ClusterAssignment {
            node: to_node_id(idx)?,
            cluster: to_cluster_id(cluster_idx)?,
            distance,
        });
    }

    let mut rank_index = RankIndex::build(&assignments)
        .map_err(|error| format!("rank index build failed: {error}"))?;

    let mut query_centroids = Vec::with_capacity(centroids.len());
    for (cluster_idx, centroid) in centroids.iter().enumerate() {
        query_centroids.push(QueryCentroid {
            cluster_id: to_cluster_id(cluster_idx)?,
            vector: centroid.clone(),
        });
    }

    rank_index
        .set_cluster_centroids(query_centroids)
        .map_err(|error| format!("rank centroid setup failed: {error}"))?;

    Ok((rank_index, to_cluster_id(0)?))
}

fn nearest_centroid(vector: &[f32], centroids: &[Vec<f32>]) -> BenchResult<(usize, f32)> {
    let mut best_idx = 0usize;
    let mut best_distance = f32::INFINITY;

    for (idx, centroid) in centroids.iter().enumerate() {
        if centroid.len() != vector.len() {
            return Err(format!(
                "centroid dimension mismatch: centroid={} vector={}",
                centroid.len(),
                vector.len()
            ));
        }
        let distance = normalized_cosine_distance(vector, centroid);
        if distance < best_distance {
            best_idx = idx;
            best_distance = distance;
        }
    }

    Ok((best_idx, best_distance))
}

fn normalized_cosine_distance(left: &[f32], right: &[f32]) -> f32 {
    let dot = left
        .iter()
        .zip(right.iter())
        .fold(0.0_f32, |acc, (a, b)| acc + (a * b));
    (1.0_f32 - dot).clamp(0.0, 2.0)
}

fn normalize_vector(vector: &mut [f32]) {
    let norm_sq = vector
        .iter()
        .fold(0.0_f32, |acc, value| acc + (value * value));
    if norm_sq <= 1e-12 {
        if let Some((first, rest)) = vector.split_first_mut() {
            *first = 1.0;
            for v in rest {
                *v = 0.0;
            }
        }
        return;
    }
    let inv_norm = norm_sq.sqrt().recip();
    for value in vector {
        *value *= inv_norm;
    }
}

fn exact_top_k_node_ids(
    store: &Float32Vectors,
    query: &[f32],
    top_k: usize,
) -> BenchResult<Vec<usize>> {
    let count = store.len();
    if top_k == 0 || count == 0 {
        return Ok(Vec::new());
    }

    let dim = store.dimension();
    let mut buf = vec![0.0_f32; dim];
    let mut scored = Vec::with_capacity(count);
    for idx in 0..count {
        let node =
            NodeId::try_from_usize(idx).map_err(|error| format!("exact node id: {error}"))?;
        store
            .dequantize_into(node, &mut buf)
            .map_err(|error| format!("exact dequantize: {error}"))?;
        if buf.len() != query.len() {
            return Err(format!(
                "exact baseline dimension mismatch: vector={} query={}",
                buf.len(),
                query.len()
            ));
        }
        let score = buf
            .iter()
            .zip(query.iter())
            .fold(0.0_f32, |acc, (a, b)| acc + (a * b));
        scored.push((idx, score));
    }

    scored.sort_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });

    Ok(scored
        .into_iter()
        .take(top_k.min(count))
        .map(|(idx, _)| idx)
        .collect())
}

fn vector_matches_to_node_ids(matches: &[VectorMatch]) -> BenchResult<Vec<usize>> {
    matches
        .iter()
        .map(|entry| {
            entry
                .id
                .parse::<usize>()
                .map_err(|error| format!("invalid vector baseline id '{}': {error}", entry.id))
        })
        .collect()
}

fn kernel_results_to_node_ids(results: &[SearchResult]) -> BenchResult<Vec<usize>> {
    results
        .iter()
        .map(|entry| {
            let raw = entry.node.as_u32();
            usize::try_from(raw).map_err(|_| format!("node id conversion failed: {raw}"))
        })
        .collect()
}

fn recall_at_k(baseline: &[usize], candidate: &[usize]) -> f64 {
    let baseline_set: HashSet<usize> = baseline.iter().copied().collect();
    let overlap = candidate
        .iter()
        .filter(|node| baseline_set.contains(node))
        .count();
    let denominator = baseline_set.len().max(1);
    usize_to_f64(overlap) / usize_to_f64(denominator)
}

/// Reciprocal rank: 1/(1-based position of first brute-force top-K result in candidate).
/// Returns 0.0 if no ground-truth result appears in candidate.
fn reciprocal_rank(ground_truth: &[usize], candidate: &[usize]) -> f64 {
    let gt_set: HashSet<usize> = ground_truth.iter().copied().collect();
    for (pos, node) in candidate.iter().enumerate() {
        if gt_set.contains(node) {
            return 1.0 / usize_to_f64(pos + 1);
        }
    }
    0.0
}

/// Compute recall at K=1, 3, 5 by slicing both ground-truth and candidate to
/// the first `k` entries. Returns `[recall@1, recall@3, recall@5]`.
/// If `top_k < k`, that slot uses `top_k` instead (can't ask for more than we have).
fn recall_multi_k(exact_nodes: &[usize], candidate_nodes: &[usize], top_k: usize) -> [f64; 3] {
    let mut result = [0.0_f64; 3];
    for (i, &k) in MULTI_K.iter().enumerate() {
        let effective_k = k.min(top_k);
        let exact_slice = &exact_nodes[..effective_k.min(exact_nodes.len())];
        let candidate_slice = &candidate_nodes[..effective_k.min(candidate_nodes.len())];
        if let Some(r) = result.get_mut(i) {
            *r = recall_at_k(exact_slice, candidate_slice);
        }
    }
    result
}

fn to_node_id(index: usize) -> BenchResult<NodeId> {
    let raw = u32::try_from(index).map_err(|_| format!("node id overflow: {index}"))?;
    NodeId::new(raw).map_err(|error| format!("invalid node id {raw}: {error}"))
}

fn to_cluster_id(index: usize) -> BenchResult<ClusterId> {
    let raw = u32::try_from(index).map_err(|_| format!("cluster id overflow: {index}"))?;
    ClusterId::new(raw).map_err(|error| format!("invalid cluster id {raw}: {error}"))
}

fn percentile_ms(samples: &[f64], percentile: usize) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let idx = if sorted.len() == 1 {
        0
    } else {
        let scale = sorted.len().saturating_sub(1);
        scale.saturating_mul(percentile).saturating_add(50) / 100
    };
    sorted
        .get(idx.min(sorted.len().saturating_sub(1)))
        .copied()
        .unwrap_or(0.0)
}

fn duration_ms(duration: std::time::Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn hash_u64(value: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

fn usize_to_f64(value: usize) -> f64 {
    f64::from(u32::try_from(value).unwrap_or(u32::MAX))
}

fn u32_to_usize(value: u32) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

fn print_text_report(args: &BenchArgs, corpus: &CorpusStats, summaries: &[ConfigSummary]) {
    println!("dfrr_hnsw compare benchmark (real codebase)");
    let repo_labels: Vec<_> = args
        .repo_paths
        .iter()
        .map(|p| p.display().to_string())
        .collect();
    println!("repos: {}", repo_labels.join(", "));
    println!(
        "dataset_chunks: {} (target {})",
        corpus.chunks_used, args.max_chunks
    );
    println!(
        "queries: {} | dim: {} | top_k: {} | embed_mode: {} | chunk_mode: {}",
        args.query_count,
        args.dimension,
        args.top_k,
        embed_mode_label(args.embed_mode),
        chunk_mode_label(args.chunk_mode),
    );
    println!(
        "query_noise: {:.4} | cluster_count: {} | centroid_mode: {} | fallback: {} | qa_mode: {} | qa_probe_count: {} | qa_min_cluster_size: {} | seed: {}",
        args.query_noise,
        args.cluster_count,
        centroid_mode_label(args.centroid_mode),
        fallback_mode_label(args.fallback_mode),
        qa_mode_label(args.qa_mode),
        args.qa_probe_count,
        args.qa_min_cluster_size,
        args.seed
    );
    println!(
        "files_seen: {} | files_ignored: {}",
        corpus.files_seen, corpus.files_ignored
    );

    for summary in summaries {
        println!();
        println!(
            "config={} ef_search={} pivot_count={} pull_size={} max_iterations={}",
            summary.config.name,
            summary.config.ef_search,
            summary.config.pivot_count,
            summary.config.pull_size,
            summary.config.max_iterations
        );
        print_algo_line("exact", &summary.exact);
        print_algo_line("vector_main", &summary.vector_main);
        print_algo_line("hnsw_kernel", &summary.hnsw_kernel);
        print_algo_line("dfrr_static", &summary.dfrr_static);
        print_algo_line("dfrr_query_aware", &summary.dfrr_query_aware);

        let lift = summary.dfrr_query_aware.mean_recall - summary.dfrr_static.mean_recall;
        println!("query_aware_recall_lift_vs_static={lift:+.4}");
    }

    let (best_name, best_recall, best_p95) = best_query_aware(summaries);
    let (lift_min, lift_max) = lift_range(summaries);
    println!();
    println!("best_query_aware_config={best_name} recall={best_recall:.4} p95_ms={best_p95:.3}");
    println!("query_aware_lift_range=[{lift_min:+.4}, {lift_max:+.4}]");
}

fn print_algo_line(name: &str, summary: &AlgoSummary) {
    println!(
        "{} recall_vs_exact={:.4} mrr={:.4} p50_ms={:.3} p95_ms={:.3} mean_ms={:.3} mean_expansions={:.1}",
        name,
        summary.mean_recall,
        summary.mrr,
        summary.p50_ms,
        summary.p95_ms,
        summary.mean_ms,
        summary.mean_expansions
    );
}

const fn centroid_mode_label(mode: CentroidMode) -> &'static str {
    match mode {
        CentroidMode::Stride => "stride",
        CentroidMode::RandomSample => "random",
    }
}

const fn fallback_mode_label(mode: FallbackMode) -> &'static str {
    match mode {
        FallbackMode::Fixed => "fixed",
        FallbackMode::None => "none",
    }
}

const fn qa_mode_label(mode: QueryAwareMode) -> &'static str {
    match mode {
        QueryAwareMode::Nearest => "nearest",
        QueryAwareMode::MultiProbe => "multiprobe",
    }
}

fn print_json_report(
    args: &BenchArgs,
    corpus: &CorpusStats,
    summaries: &[ConfigSummary],
) -> BenchResult<()> {
    let (best_name, _, _) = best_query_aware(summaries);
    let (lift_min, lift_max) = lift_range(summaries);
    let total_build_ms = summaries.first().map_or(0.0, |s| s.build_ms);
    let report = JsonReport {
        repos: args
            .repo_paths
            .iter()
            .map(|p| p.display().to_string())
            .collect(),
        max_chunks: args.max_chunks,
        dimension: args.dimension,
        embed_mode: embed_mode_label(args.embed_mode).to_string(),
        chunk_mode: chunk_mode_label(args.chunk_mode).to_string(),
        query_count: args.query_count,
        top_k: args.top_k,
        query_noise: args.query_noise,
        cluster_count: args.cluster_count,
        centroid_mode: centroid_mode_label(args.centroid_mode).to_string(),
        fallback_mode: fallback_mode_label(args.fallback_mode).to_string(),
        qa_mode: qa_mode_label(args.qa_mode).to_string(),
        qa_probe_count: args.qa_probe_count,
        qa_min_cluster_size: args.qa_min_cluster_size,
        seed: args.seed,
        corpus: corpus.clone(),
        build_ms: total_build_ms,
        configs: summaries.to_vec(),
        best_query_aware_config: best_name.to_string(),
        lift_min,
        lift_max,
    };

    let json = serde_json::to_string_pretty(&report)
        .map_err(|error| format!("json encode failed: {error}"))?;
    println!("{json}");
    Ok(())
}

fn best_query_aware(summaries: &[ConfigSummary]) -> (&str, f64, f64) {
    let mut best_name = "<none>";
    let mut best_recall = f64::NEG_INFINITY;
    let mut best_p95 = f64::INFINITY;

    for summary in summaries {
        let recall = summary.dfrr_query_aware.mean_recall;
        let p95 = summary.dfrr_query_aware.p95_ms;
        if recall > best_recall || ((recall - best_recall).abs() < 1e-9 && p95 < best_p95) {
            best_name = summary.config.name;
            best_recall = recall;
            best_p95 = p95;
        }
    }

    if best_recall.is_finite() {
        (best_name, best_recall, best_p95)
    } else {
        ("<none>", 0.0, 0.0)
    }
}

fn lift_range(summaries: &[ConfigSummary]) -> (f64, f64) {
    let mut min_lift = f64::INFINITY;
    let mut max_lift = f64::NEG_INFINITY;

    for summary in summaries {
        let lift = summary.dfrr_query_aware.mean_recall - summary.dfrr_static.mean_recall;
        if lift < min_lift {
            min_lift = lift;
        }
        if lift > max_lift {
            max_lift = lift;
        }
    }

    if min_lift.is_finite() && max_lift.is_finite() {
        (min_lift, max_lift)
    } else {
        (0.0, 0.0)
    }
}
