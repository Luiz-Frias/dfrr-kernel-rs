//! Peak RSS and index footprint profiler for DFRR vs HNSW graph builds.
//!
//! Runs a single build (DFRR or HNSW) per invocation and emits JSON metrics
//! so that a shell wrapper can drive multiple sizes/modes and aggregate.
//!
//! Usage:
//!   cargo run --release --example memory_profile -- --count 5000 --dim 384 --mode dfrr
//!   cargo run --release --example memory_profile -- --count 5000 --dim 384 --mode hnsw
//!
//! Output (JSON to stdout):
//!   { "mode": "dfrr", "count": 5000, "dim": 384, "peak_rss_kb": 12345,
//!     "build_time_ms": 265, "vector_gen_ms": 42,
//!     "snapshot_files": [{"name":"manifest.json","bytes":320}, ...],
//!     "snapshot_total_bytes": 12345678, "raw_vector_bytes": 7680000 }

use semantic_code_dfrr_hnsw::snapshot::{
    self, GRAPH_FILE_NAME, MANIFEST_FILE_NAME, VECTORS_FILE_NAME,
};
use semantic_code_dfrr_hnsw::{DfrrConfig, FlatGraph, Float32Vectors, build_graph};
use semantic_code_vector::{HnswParams, VectorIndex, VectorRecord};
use std::path::PathBuf;
use std::time::Instant;
use std::{env, fs};

const DEFAULT_SEED: u64 = 0xD4F6_59DE_0A97_2B4F;

// ── Splitmix64 PRNG (matches dfrr_bench.rs) ─────────────────────────────

struct Splitmix64 {
    state: u64,
}

impl Splitmix64 {
    const fn new(seed: u64) -> Self {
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
        #[expect(
            clippy::cast_precision_loss,
            reason = "precision loss is acceptable for PRNG normalization"
        )]
        let normalized = (self.next_u64() as f64) / (u64::MAX as f64);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "value is in [-1, 1] range, safe for f32"
        )]
        let result = (normalized * 2.0 - 1.0) as f32;
        result
    }
}

// ── Peak RSS via getrusage ──────────────────────────────────────────────

/// Returns the current process peak RSS in kilobytes.
///
/// # Safety
///
/// Uses `libc::getrusage` which requires a valid `rusage` struct pointer.
/// The zeroed struct is always a valid argument, and `RUSAGE_SELF` is always valid.
#[expect(
    unsafe_code,
    reason = "getrusage FFI is the only portable way to read peak RSS"
)]
fn peak_rss_kb() -> i64 {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    let ret = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    if ret != 0 {
        return -1;
    }
    // macOS: ru_maxrss is in bytes; Linux: in kilobytes.
    if cfg!(target_os = "macos") {
        usage.ru_maxrss / 1024
    } else {
        usage.ru_maxrss
    }
}

// ── Synthetic vector generation ─────────────────────────────────────────

fn generate_vectors(count: usize, dim: usize) -> Vec<f32> {
    let mut rng = Splitmix64::new(DEFAULT_SEED);
    let mut flat = Vec::with_capacity(count * dim);

    for _ in 0..count {
        let start = flat.len();
        let mut norm_sq = 0.0_f32;
        for _ in 0..dim {
            let v = rng.next_f32();
            norm_sq += v * v;
            flat.push(v);
        }
        // L2-normalize each vector.
        if norm_sq > 0.0 {
            let scale = norm_sq.sqrt().recip();
            if let Some(slice) = flat.get_mut(start..) {
                for val in slice {
                    *val *= scale;
                }
            }
        }
    }

    flat
}

// ── DFRR build ────────��─────────────────────────────────────────────────

fn run_dfrr(
    flat: Vec<f32>,
    count: usize,
    dim: usize,
    snapshot_dir: &PathBuf,
) -> Result<String, String> {
    let store = Float32Vectors::from_flat(dim, flat)
        .map_err(|e| format!("Float32Vectors::from_flat failed: {e}"))?;

    let config = DfrrConfig {
        max_neighbors: 32,
        ef_construction: 200,
        ef_search: 50,
        max_levels: 16,
    };

    let mut graph = FlatGraph::new(config.max_levels, config.max_neighbors)
        .map_err(|e| format!("FlatGraph::new failed: {e}"))?;

    let t0 = Instant::now();
    let build_result =
        build_graph(&mut graph, &store, config).map_err(|e| format!("build_graph failed: {e}"))?;
    let build_ms = t0.elapsed().as_millis();

    let rss_after = peak_rss_kb();

    // Write snapshot to disk for footprint measurement.
    fs::create_dir_all(snapshot_dir)
        .map_err(|e| format!("mkdir {}: {e}", snapshot_dir.display()))?;

    let _manifest = snapshot::write_f32_snapshot(snapshot_dir, &graph, &store)
        .map_err(|e| format!("write_f32_snapshot failed: {e}"))?;

    // Measure file sizes.
    let manifest_bytes = fs::metadata(snapshot_dir.join(MANIFEST_FILE_NAME))
        .map(|m| m.len())
        .unwrap_or(0);
    let graph_bytes = fs::metadata(snapshot_dir.join(GRAPH_FILE_NAME))
        .map(|m| m.len())
        .unwrap_or(0);
    let vectors_bytes = fs::metadata(snapshot_dir.join(VECTORS_FILE_NAME))
        .map(|m| m.len())
        .unwrap_or(0);
    let total_bytes = manifest_bytes + graph_bytes + vectors_bytes;

    #[expect(clippy::cast_possible_truncation, reason = "count*dim*4 fits in u64")]
    let raw_vector_bytes = (count * dim * 4) as u64;

    Ok(format!(
        r#"{{"mode":"dfrr","count":{count},"dim":{dim},"peak_rss_kb":{rss_after},"build_time_ms":{build_ms},"max_populated_level":{},"snapshot_files":[{{"name":"manifest.json","bytes":{manifest_bytes}}},{{"name":"graph.bin","bytes":{graph_bytes}}},{{"name":"vectors.bin","bytes":{vectors_bytes}}}],"snapshot_total_bytes":{total_bytes},"raw_vector_bytes":{raw_vector_bytes}}}"#,
        build_result.max_populated_level()
    ))
}

// ── HNSW build (production VectorIndex) ─────────────────────────────────

fn run_hnsw(flat: Vec<f32>, count: usize, dim: usize) -> Result<String, String> {
    #[expect(clippy::cast_possible_truncation, reason = "dim fits in u32")]
    let dim_u32 = dim as u32;

    let mut index = VectorIndex::new(
        dim_u32,
        HnswParams {
            max_nb_connection: 32,
            max_layer: 16,
            ef_construction: 200,
            ef_search: 50,
            max_elements: count.max(1),
            min_norm_squared: 1e-30,
        },
    )
    .map_err(|e| format!("VectorIndex::new failed: {e}"))?;

    // Build VectorRecord list from flat buffer.
    let mut records = Vec::with_capacity(count);
    for i in 0..count {
        let start = i * dim;
        let end = start + dim;
        let vec_slice = flat
            .get(start..end)
            .ok_or_else(|| format!("vector slice out of bounds at index {i}"))?;
        records.push(VectorRecord {
            id: i.to_string().into_boxed_str(),
            vector: vec_slice.to_vec(),
        });
    }

    let t0 = Instant::now();
    index
        .insert(records)
        .map_err(|e| format!("VectorIndex::insert failed: {e}"))?;
    let build_ms = t0.elapsed().as_millis();

    let rss_after = peak_rss_kb();

    #[expect(clippy::cast_possible_truncation, reason = "count*dim*4 fits in u64")]
    let raw_vector_bytes = (count * dim * 4) as u64;

    Ok(format!(
        r#"{{"mode":"hnsw","count":{count},"dim":{dim},"peak_rss_kb":{rss_after},"build_time_ms":{build_ms},"raw_vector_bytes":{raw_vector_bytes}}}"#
    ))
}

// ── CLI ─────────────────────────────────────────────────────────────────

fn main() {
    match run() {
        Ok(json) => println!("{json}"),
        Err(e) => {
            eprintln!("ERROR: {e}");
            std::process::exit(1);
        },
    }
}

fn run() -> Result<String, String> {
    let args: Vec<String> = env::args().collect();
    let mut count = 5_000_usize;
    let mut dim = 384_usize;
    let mut mode = "dfrr".to_string();
    let mut snapshot_dir = PathBuf::from("/tmp/dfrr-memory-profile-snapshot");

    let mut i = 1;
    while i < args.len() {
        let arg = args.get(i).ok_or("missing argument")?;
        match arg.as_str() {
            "--count" => {
                i += 1;
                count = args
                    .get(i)
                    .ok_or("--count requires a value")?
                    .parse()
                    .map_err(|e| format!("--count parse: {e}"))?;
            },
            "--dim" => {
                i += 1;
                dim = args
                    .get(i)
                    .ok_or("--dim requires a value")?
                    .parse()
                    .map_err(|e| format!("--dim parse: {e}"))?;
            },
            "--mode" => {
                i += 1;
                mode = args.get(i).ok_or("--mode requires a value")?.clone();
            },
            "--snapshot-dir" => {
                i += 1;
                snapshot_dir = PathBuf::from(args.get(i).ok_or("--snapshot-dir requires a value")?);
            },
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    eprintln!("memory_profile: mode={mode} count={count} dim={dim}");

    let rss_before = peak_rss_kb();
    eprintln!("  baseline RSS: {rss_before} KB");

    let t_gen = Instant::now();
    let flat = generate_vectors(count, dim);
    let gen_ms = t_gen.elapsed().as_millis();
    eprintln!(
        "  vector gen: {gen_ms} ms ({} floats, {} MB)",
        flat.len(),
        flat.len() * 4 / 1_048_576
    );

    let rss_after_gen = peak_rss_kb();
    eprintln!("  RSS after vector gen: {rss_after_gen} KB");

    match mode.as_str() {
        "dfrr" => run_dfrr(flat, count, dim, &snapshot_dir),
        "hnsw" => run_hnsw(flat, count, dim),
        other => Err(format!("unknown mode: {other} (expected dfrr or hnsw)")),
    }
}
