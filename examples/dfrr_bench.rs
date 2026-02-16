//! dfrr_hnsw end-to-end benchmark harness.
//!
//! Builds HNSW graphs from corpus chunks and runs query workloads so we can
//! measure:
//! - build latency
//! - search latency distribution
//! - per-chunk/per-token scaling metrics

use semantic_code_dfrr_hnsw::build::build_graph_with_progress;
use semantic_code_dfrr_hnsw::{
    DfrrConfig, DfrrSearchConfig, FlatGraph, Float32Vectors, SearchError, SearchResult, search,
};
use serde_json::json;
use std::cmp::Ordering;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::Instant;
use std::{env, fs, io};

type BenchResult<T> = Result<T, String>;

#[derive(Debug, Clone)]
struct BenchArgs {
    repo_path: PathBuf,
    chunk_lines: usize,
    max_chunks: usize,
    dimension: usize,
    top_k: usize,
    query_count: usize,
    ef_search: u32,
    ef_construction: u32,
    max_neighbors: u32,
    max_levels: u8,
    json: bool,
}

#[derive(Debug)]
struct CorpusStats {
    files_seen: usize,
    files_ignored: usize,
    chunks: usize,
    lines: usize,
    words: usize,
    chars: usize,
}

#[derive(Debug)]
struct TimingRow {
    build_ms: f64,
    query_ms_p50: f64,
    query_ms_p95: f64,
    query_ms_mean: f64,
    search_qps: f64,
    chunks_per_s: f64,
    lines_per_s: f64,
    words_per_s: f64,
}

struct Splitmix64 {
    state: u64,
}

impl Splitmix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        let normalized = (self.next_u64() as f64) / (u64::MAX as f64);
        (normalized * 2.0 - 1.0) as f32
    }
}

fn parse_args() -> Result<BenchArgs, String> {
    let mut args = env::args().skip(1);
    let mut repo_path = PathBuf::from("/private/tmp/sca-bench-dspy-1771208574/dspy");
    let mut chunk_lines = 1usize;
    let mut max_chunks = 2000usize;
    let mut dimension = 768usize;
    let mut top_k = 10usize;
    let mut query_count = 2000usize;
    let mut ef_search = 64u32;
    let mut ef_construction = 200u32;
    let mut max_neighbors = 16u32;
    let mut max_levels = 16u8;
    let mut json = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--repo" => {
                repo_path = PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--repo requires a path".to_string())?,
                );
            },
            "--chunk-lines" => {
                chunk_lines = args
                    .next()
                    .ok_or_else(|| "--chunk-lines requires integer".to_string())?
                    .parse()
                    .map_err(|_| "invalid --chunk-lines value".to_string())?;
                if chunk_lines == 0 {
                    return Err("--chunk-lines must be >= 1".to_string());
                }
            },
            "--max-chunks" => {
                max_chunks = args
                    .next()
                    .ok_or_else(|| "--max-chunks requires integer".to_string())?
                    .parse()
                    .map_err(|_| "invalid --max-chunks value".to_string())?;
                if max_chunks == 0 {
                    return Err("--max-chunks must be >= 1".to_string());
                }
            },
            "--dim" => {
                dimension = args
                    .next()
                    .ok_or_else(|| "--dim requires integer".to_string())?
                    .parse()
                    .map_err(|_| "invalid --dim value".to_string())?;
                if dimension == 0 {
                    return Err("--dim must be >= 1".to_string());
                }
            },
            "--top-k" => {
                top_k = args
                    .next()
                    .ok_or_else(|| "--top-k requires integer".to_string())?
                    .parse()
                    .map_err(|_| "invalid --top-k value".to_string())?;
                if top_k == 0 {
                    return Err("--top-k must be >= 1".to_string());
                }
            },
            "--queries" => {
                query_count = args
                    .next()
                    .ok_or_else(|| "--queries requires integer".to_string())?
                    .parse()
                    .map_err(|_| "invalid --queries value".to_string())?;
                if query_count == 0 {
                    return Err("--queries must be >= 1".to_string());
                }
            },
            "--ef-search" => {
                ef_search = args
                    .next()
                    .ok_or_else(|| "--ef-search requires integer".to_string())?
                    .parse()
                    .map_err(|_| "invalid --ef-search value".to_string())?;
                if ef_search == 0 {
                    return Err("--ef-search must be >= 1".to_string());
                }
            },
            "--ef-construction" => {
                ef_construction = args
                    .next()
                    .ok_or_else(|| "--ef-construction requires integer".to_string())?
                    .parse()
                    .map_err(|_| "invalid --ef-construction value".to_string())?;
                if ef_construction == 0 {
                    return Err("--ef-construction must be >= 1".to_string());
                }
            },
            "--max-neighbors" => {
                max_neighbors = args
                    .next()
                    .ok_or_else(|| "--max-neighbors requires integer".to_string())?
                    .parse()
                    .map_err(|_| "invalid --max-neighbors value".to_string())?;
                if max_neighbors == 0 {
                    return Err("--max-neighbors must be >= 1".to_string());
                }
            },
            "--max-levels" => {
                max_levels = args
                    .next()
                    .ok_or_else(|| "--max-levels requires integer".to_string())?
                    .parse()
                    .map_err(|_| "invalid --max-levels value".to_string())?;
                if max_levels == 0 {
                    return Err("--max-levels must be >= 1".to_string());
                }
            },
            "--json" => json = true,
            "--help" | "-h" => {
                print_usage();
                std::process::exit(0);
            },
            arg => return Err(format!("unknown argument: {arg}")),
        }
    }

    Ok(BenchArgs {
        repo_path,
        chunk_lines,
        max_chunks,
        dimension,
        top_k,
        query_count,
        ef_search,
        ef_construction,
        max_neighbors,
        max_levels,
        json,
    })
}

fn print_usage() {
    println!(
        "dfrr_bench.rs --dfrr_hnsw end-to-end benchmark\n\
        --repo <path>            corpus repo path (default: /private/tmp/sca-bench-dspy-1771208574/dspy)\n\
        --chunk-lines <n>        lines per chunk (default: 1)\n\
        --max-chunks <n>         number of chunks to keep (default: 2000)\n\
        --dim <n>                vector dimension (default: 768)\n\
        --top-k <n>              query top-k (default: 10)\n\
        --queries <n>            query count (default: 2000)\n\
        --ef-search <n>          search ef (default: 64)\n\
        --ef-construction <n>    build ef (default: 200)\n\
        --max-neighbors <n>      max neighbors per node (default: 16)\n\
        --max-levels <n>         max levels in graph (default: 16)\n\
        --json                   emit machine-readable JSON"
    );
}

fn is_target_file(path: &Path) -> bool {
    let file_name = match path.file_name().and_then(|value| value.to_str()) {
        Some(name) => name,
        None => return false,
    };

    if file_name.starts_with('.') {
        return false;
    }
    if file_name == "target" {
        return false;
    }

    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or_default();
    matches!(
        extension,
        "rs" | "py"
            | "md"
            | "toml"
            | "json"
            | "yaml"
            | "yml"
            | "txt"
            | "sh"
            | "bash"
            | "js"
            | "ts"
            | "tsx"
            | "jsx"
            | "cpp"
            | "cc"
            | "c"
            | "h"
            | "hpp"
            | "java"
            | "kt"
            | "kts"
            | "go"
            | "tf"
            | "gradle"
            | "cfg"
            | "ini"
            | "cmake"
            | "rst"
    )
}

fn is_binary(path: &Path) -> bool {
    fs::read(path).is_ok_and(|buf| buf.iter().take(1024).any(|byte| *byte == 0))
}

fn read_and_chunk_repo(
    repo_path: &Path,
    chunk_lines: usize,
) -> io::Result<(Vec<String>, CorpusStats)> {
    let mut stack = vec![repo_path.to_path_buf()];
    let mut chunks = Vec::new();

    let mut files_seen = 0usize;
    let mut files_ignored = 0usize;
    let mut words = 0usize;
    let mut chars = 0usize;

    while let Some(path) = stack.pop() {
        let metadata = fs::metadata(&path)?;
        if metadata.is_dir() {
            if path
                .file_name()
                .and_then(|value| value.to_str())
                .is_some_and(|name| name.starts_with('.'))
            {
                continue;
            }
            let dir = fs::read_dir(&path)?;
            for entry in dir {
                let entry = entry?;
                let entry_path = entry.path();
                if entry_path.is_dir() || is_target_file(&entry_path) {
                    if entry_path.is_dir() {
                        let name = entry_path
                            .file_name()
                            .and_then(|value| value.to_str())
                            .unwrap_or_default();
                        if matches!(name, ".git" | ".github" | "target") {
                            continue;
                        }
                    }
                    stack.push(entry_path);
                }
            }
            continue;
        }

        if is_binary(&path) || !is_target_file(&path) {
            files_ignored += 1;
            continue;
        }

        match fs::read_to_string(&path) {
            Ok(content) => {
                files_seen += 1;
                let lines = content.lines().collect::<Vec<_>>();
                let mut offset = 0usize;
                while offset < lines.len() {
                    let end = (offset + chunk_lines).min(lines.len());
                    let chunk = lines[offset..end].join("\n");
                    if !chunk.trim().is_empty() {
                        words += chunk.split_whitespace().count();
                        chars += chunk.chars().count();
                        chunks.push(chunk);
                    }
                    offset = end;
                }
            },
            Err(_) => {
                files_ignored += 1;
            },
        }
    }

    Ok((
        chunks,
        CorpusStats {
            files_seen,
            files_ignored,
            chunks: 0,
            lines: 0,
            words,
            chars,
        },
    ))
}

fn normalize_stats(
    mut stats: CorpusStats,
    selected_chunks: usize,
    chunk_lines: usize,
) -> CorpusStats {
    stats.chunks = selected_chunks;
    stats.lines = selected_chunks.saturating_mul(chunk_lines);
    stats
}

fn synthetic_vectors_from_chunks(
    chunks: &[String],
    target: usize,
    dimension: usize,
) -> Vec<Vec<f32>> {
    let mut vectors = Vec::with_capacity(target);
    if chunks.is_empty() {
        return vectors;
    }

    for index in 0..target {
        let source = &chunks[index % chunks.len()];
        let mut hasher = DefaultHasher::new();
        source.hash(&mut hasher);
        let seed = hasher.finish() ^ (0xB529_7A4D_CE9E_3D4D_u64.wrapping_mul(index as u64 + 1));
        let mut rng = Splitmix64::new(seed);

        let mut vector = Vec::with_capacity(dimension);
        let mut norm_sq = 0.0_f32;
        for _ in 0..dimension {
            let value = rng.next_f32();
            norm_sq += value * value;
            vector.push(value);
        }

        if norm_sq > 0.0 {
            let scale = norm_sq.sqrt().recip();
            vector.iter_mut().for_each(|value| *value *= scale);
        }

        vectors.push(vector);
    }

    vectors
}

fn percentile(sorted: &mut [f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted.sort_by(|left, right| left.partial_cmp(right).unwrap_or(Ordering::Equal));
    let index = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

fn benchmark_once(args: BenchArgs) -> BenchResult<(TimingRow, CorpusStats)> {
    let (chunks, mut stats) =
        read_and_chunk_repo(&args.repo_path, args.chunk_lines).map_err(|error| {
            format!(
                "failed reading corpus {}: {error}",
                args.repo_path.display()
            )
        })?;

    if chunks.is_empty() {
        return Err(format!("no chunks found in {}", args.repo_path.display()));
    }

    let selected_chunks = args.max_chunks;
    let base_chunks = chunks.len();
    let avg_words_per_chunk = if base_chunks == 0 {
        0
    } else {
        stats.words / base_chunks
    };
    let avg_chars_per_chunk = if base_chunks == 0 {
        0
    } else {
        stats.chars / base_chunks
    };

    stats = CorpusStats {
        words: avg_words_per_chunk.saturating_mul(selected_chunks),
        chars: avg_chars_per_chunk.saturating_mul(selected_chunks),
        ..stats
    };
    stats = normalize_stats(stats, selected_chunks, args.chunk_lines);

    let vectors_data = synthetic_vectors_from_chunks(&chunks, selected_chunks, args.dimension);
    let vectors = Float32Vectors::from_f32(&vectors_data).map_err(
        |error: semantic_code_dfrr_hnsw::VectorStoreError| {
            format!("vector store init failed: {error}")
        },
    )?;

    let config = DfrrConfig {
        max_neighbors: args.max_neighbors,
        ef_construction: args.ef_construction,
        ef_search: args.ef_search,
        max_levels: args.max_levels,
    };

    let search_config = DfrrSearchConfig::from_dfrr_config(config);
    let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)
        .map_err(|error| error.to_string())?;

    let mut on_progress = |inserted: usize| {
        let _ = inserted;
    };
    let start_build = Instant::now();
    build_graph_with_progress(&mut graph, &vectors, config, &mut on_progress)
        .map_err(|error: semantic_code_dfrr_hnsw::BuildError| format!("build failed: {error}"))?;
    let build_ms = start_build.elapsed().as_secs_f64() * 1000.0;

    let mut timings = Vec::with_capacity(args.query_count);
    let start_query = Instant::now();
    for query_index in 0..args.query_count {
        let query = &vectors_data[query_index % vectors_data.len()];
        let query_started = Instant::now();
        let _results: Vec<SearchResult> =
            search(&graph, &vectors, query, args.top_k, search_config)
                .map_err(|error: SearchError| format!("search failed: {error}"))?;
        timings.push(query_started.elapsed().as_secs_f64() * 1000.0);
    }
    let query_ms_total = start_query.elapsed().as_secs_f64() * 1000.0;

    let mut sorted_timings = timings.clone();
    let p50 = percentile(&mut sorted_timings, 0.50);
    let p95 = percentile(&mut sorted_timings, 0.95);
    let mean = if args.query_count == 0 {
        0.0
    } else {
        timings.iter().sum::<f64>() / args.query_count as f64
    };

    let query_per_sec = if query_ms_total > 0.0 {
        args.query_count as f64 / (query_ms_total / 1000.0)
    } else {
        0.0
    };

    let chunks_per_s = if build_ms > 0.0 {
        selected_chunks as f64 / (build_ms / 1000.0)
    } else {
        0.0
    };

    let lines_per_s = if build_ms > 0.0 {
        (selected_chunks * args.chunk_lines) as f64 / (build_ms / 1000.0)
    } else {
        0.0
    };

    let words_per_s = if build_ms > 0.0 && stats.chunks > 0 {
        stats.words as f64 / (build_ms / 1000.0)
    } else {
        0.0
    };

    Ok((
        TimingRow {
            build_ms,
            query_ms_p50: p50,
            query_ms_p95: p95,
            query_ms_mean: mean,
            search_qps: query_per_sec,
            chunks_per_s,
            lines_per_s,
            words_per_s,
        },
        stats,
    ))
}

fn emit_plain(args: &BenchArgs, stats: &CorpusStats, row: &TimingRow) {
    let avg_words = if stats.chunks == 0 {
        0
    } else {
        stats.words / stats.chunks
    };
    let avg_chars = if stats.chunks == 0 {
        0
    } else {
        stats.chars / stats.chunks
    };

    println!("dfrr_hnsw benchmark (repo corpus)");
    println!("repo: {}", args.repo_path.display());
    println!("requested_chunks: {}", args.max_chunks);
    println!(
        "chunks_used: {} (files_seen={}, files_ignored={})",
        stats.chunks, stats.files_seen, stats.files_ignored
    );
    println!("lines: {}", stats.lines);
    println!("words: {}", stats.words);
    println!("chars: {}", stats.chars);
    println!("avg_words_per_chunk: {avg_words}");
    println!("avg_chars_per_chunk: {avg_chars}");
    println!("dimension: {}", args.dimension);
    println!("top_k: {}", args.top_k);
    println!("queries: {}", args.query_count);
    println!("ef_search: {}", args.ef_search);
    println!("ef_construction: {}", args.ef_construction);
    println!("max_neighbors: {}", args.max_neighbors);
    println!("max_levels: {}", args.max_levels);
    println!("build_ms: {:.3}", row.build_ms);
    println!("chunks_per_sec: {:.3}", row.chunks_per_s);
    println!("lines_per_sec: {:.3}", row.lines_per_s);
    println!("words_per_sec (estimated): {:.3}", row.words_per_s);
    println!("query_ms_p50: {:.3}", row.query_ms_p50);
    println!("query_ms_p95: {:.3}", row.query_ms_p95);
    println!("query_ms_mean: {:.3}", row.query_ms_mean);
    println!("query_qps: {:.3}", row.search_qps);
    println!("token model: approx 4 chars/token for latin text");
}

fn emit_json(args: &BenchArgs, stats: &CorpusStats, row: &TimingRow) {
    let payload = json!({
        "repo": args.repo_path.to_string_lossy(),
        "requested_chunks": args.max_chunks,
        "chunks_used": stats.chunks,
        "files_seen": stats.files_seen,
        "files_ignored": stats.files_ignored,
        "lines": stats.lines,
        "words": stats.words,
        "chars": stats.chars,
        "dimension": args.dimension,
        "chunk_lines": args.chunk_lines,
        "top_k": args.top_k,
        "query_count": args.query_count,
        "build_ms": row.build_ms,
        "chunks_per_sec": row.chunks_per_s,
        "lines_per_sec": row.lines_per_s,
        "words_per_sec": row.words_per_s,
        "query_ms_p50": row.query_ms_p50,
        "query_ms_p95": row.query_ms_p95,
        "query_ms_mean": row.query_ms_mean,
        "query_qps": row.search_qps,
    });
    println!("{payload}");
}

fn main() -> Result<(), String> {
    let args = parse_args()?;
    let (row, stats) = benchmark_once(args.clone())?;

    if args.json {
        emit_json(&args, &stats, &row);
    } else {
        emit_plain(&args, &stats, &row);
    }

    Ok(())
}
