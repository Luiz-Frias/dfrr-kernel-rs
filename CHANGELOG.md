# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.0] - 2026-03-23

### Breaking Changes
- `DfrrKernel` state model replaced: `OnceLock`-based lazy init → keyed FSM with per-collection identity. One kernel instance now serves multiple collections with isolated ready-state entries; callers that assumed single-collection affinity need no changes but should be aware the internal locking model changed.
- `BuildError`, `ClusteringError`, and `SnapshotError` gain a `Cancelled { stage }` variant — exhaustive matches must handle it.
- `ClusteringConfig` gains `algorithm: ClusteringAlgorithm` and `balance_constraint: f64` fields; direct struct-literal initializers must set them or use `..Default::default()`.
- `DfrrStateMeta` gains `collection_identity` and `state_fingerprint` fields (`#[serde(default)]` for deserialization compat, but the type shape changed).
- `write_dfrr_state()` and `load_dfrr_state()` signatures now require a `DfrrStateIdentity` parameter; `load_dfrr_state()` also takes an optional `CancellationToken`.
- Clippy MSRV bumped to 1.96.0.

### Added
- K-means++ centroid initialization with spherical Lloyd's refinement (`ClusteringAlgorithm::KMeansPlusPlus`), fully deterministic via `splitmix64` seeded with `CLUSTERING_SEED`. Replaces geometry-unaware stride selection as the default.
- Soft balanced cluster constraint that penalizes over-populated centroids during Lloyd's assignment, preventing degenerate cluster sizes without hard caps.
- `cosine_distance_precomputed()` that accepts pre-computed norms, eliminating redundant `sum_squares_f32()` in hot assignment loops.
- `VectorKernel::warm()` for explicit pre-search state materialization with binding promotion and stale-key eviction.
- `DfrrStateIdentity` for snapshot identity validation — persisted state cannot be restored against a mismatched collection or fingerprint.
- Cooperative cancellation via `CancellationToken` threaded through build, clustering, reorder, and snapshot restore at ~256-node check intervals.
- Documentation: Carriere-Cazals lookahead hook point noted for future k-means++ improvement.

### Changed
- `ClusteringConfig::default()` now uses `KMeansPlusPlus` algorithm instead of `Stride`.
- `set_snapshot_dir()` uses `RwLock` instead of `OnceLock`, allowing runtime updates.
- Snapshot identity validation rejects cross-collection restore with structured tracing diagnostics instead of silently loading mismatched state.

### Performance
- Precomputed centroid norms in assignment loops eliminate n×k redundant O(d) norm computations per pass. At n=380K, d=384, k=8, this saves ~4.7B floating-point ops across 4 assignment passes.

### Migration Notes
- If you construct `ClusteringConfig` directly, add `algorithm: ClusteringAlgorithm::default()` and `balance_constraint: 0.1` (or use `..Default::default()`).
- Handle the new `Cancelled` variant in any exhaustive match on `BuildError`, `ClusteringError`, or `SnapshotError`.
- Existing persisted DFRR snapshots without `collection_identity`/`state_fingerprint` in `dfrr_state.json` will still load (fields default to empty/zero), but the kernel will rebuild once to backfill the identity metadata.
- Callers using `VectorKernel::warm()` get explicit control over state materialization timing rather than relying on first-search lazy init.

[0.6.0]: https://github.com/Luiz-Frias/dfrr-kernel-rs/compare/v0.5.0...v0.6.0

## [0.5.0] - 2026-03-20

### Added
- Full DFRR ready-state persistence under a host v2 snapshot's `dfrr/` subdirectory, including graph + `f32` vectors, packed binary vectors, rank index, node-to-ID mapping, and a `dfrr_state.json` manifest with CRC32 checksums for the companion files.
- `DfrrKernel::set_snapshot_dir()` so host adapters can opt into cross-process state restore instead of rebuilding the kernel on every cold start.

### Changed
- `DfrrKernel::ensure_ready()` now attempts to restore persisted state before rebuilding, validates that the cached node count and dimension still match the active `VectorIndex`, and persists the rebuilt state after a successful cold build.
- Missing, stale, or invalid persisted state now falls back to the existing build-from-index path instead of failing the search.

### Migration Notes
- Host integrations should call `DfrrKernel::set_snapshot_dir()` before the first search when they want cold-start elimination across processes.
- Existing snapshots without a `dfrr/` sidecar remain valid; the kernel rebuilds once and backfills the persisted state on the next ready-state initialization.

## [0.4.0] - 2026-03-19

### Breaking Changes
- `FrontierEntry` now includes a `quality: FrontierQuality` field; direct struct-literal initializers must set the new field.
- `DfrrLoopConfig::bq1_percentile_assist_sample_count` changed from `usize` to `Option<usize>` — `None` auto-defaults to 16 samples when BQ1 is active, `Some(0)` explicitly disables, `Some(n)` sets an explicit count. Existing serialized configs with `0` deserialize as `Some(0)` (disabled), preserving v0.3.0 behavior.
- Frontier ordering within a bucket now prioritizes by quality lane (Alpha > Unclassified > Beta) before rank, which can change result ordering for the same inputs.

### Added
- `FrontierQuality` enum (Alpha / Unclassified / Beta) for within-bucket priority lanes based on BQ1 agreement strength.
- Adaptive alpha threshold that learns from sampled good candidates during the percentile-assist warm-up phase, then classifies later candidates into quality lanes.
- `BucketedFrontier::push_with_rank_and_quality()` for inserting candidates with an explicit quality lane.
- `FrontierQuality` is now re-exported from the crate root alongside `FrontierEntry`.
- New tests: quality-lane ordering, explicit `Some(0)` disable, meaningful alpha movement guard.

### Changed
- Percentile-assist auto-defaults when BQ1 is active: `None` sample count resolves to 16 and target rank to 0.25, removing the need for explicit configuration in the common case.
- Frontier deduplication now considers quality lane when deciding whether a re-insertion improves on the existing entry.
- Trace events for admitted candidates now include `alpha_weighted` and `quality` fields.

### Migration Notes
- If you construct `FrontierEntry` directly, add `quality: FrontierQuality::Unclassified` (or use the appropriate lane).
- If you set `bq1_percentile_assist_sample_count: 0` in code, change to `Some(0)` to preserve the "disabled" semantics. Configs deserialized from JSON/TOML are handled automatically.
- If you relied on exact result ordering within a frontier bucket, note that quality-lane priority now takes precedence over rank within the same bucket.

[0.5.0]: https://github.com/Luiz-Frias/dfrr-kernel-rs/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/Luiz-Frias/dfrr-kernel-rs/compare/v0.3.0...v0.4.0


## [0.3.0] - 2026-03-18

### Breaking Changes
- `DfrrLoopConfig` now includes `bq1_percentile_assist_sample_count` and `bq1_percentile_assist_target_rank`; direct struct-literal initializers must set the new fields or switch to `..Default::default()`.
- `DfrrSearchMetrics` now exposes `hammingConsidered`, `hammingKept`, `bq1PercentileSampled`, `bq1PercentileGoodSamples`, and `bq1PercentileCutoffUpdates`; consumers with strict serialized-metrics schemas need to accept the expanded shape.

### Added
- Percentile-assisted BQ1 cutoff learning that samples early candidates, scores them with the exact-distance rank, and learns a query-local admission limit before later skips are applied.
- Weighted-Hamming BQ1 pruning that scales the cutoff by query word weights instead of treating every bit equally.
- Trace events for query-cluster resolution, top-level entrypoint discovery, pivot collection/sorting/selection, descent pivots, and per-level candidate flow.

### Changed
- Native `f32` stores now use a zero-copy cosine-distance path through `StoredVectorSlice::F32`; scratch-buffer dequantization remains only for quantized `u8` stores.
- Kernel search metrics now publish richer BQ1 counters through both `DfrrSearchMetrics` and `KernelSearchStats.extra`.
- Local `main` now ships the weighted-Hamming BQ1 path as the release baseline on top of the percentile-assisted cutoff work introduced after `v0.2.0`.

### Fixed
- Removed unnecessary dequantization work for `f32` vectors during distance evaluation.
- Added regression coverage that proves the zero-copy `f32` path does not fall back to `dequantize_into`, while quantized vectors still do.

### Migration Notes
- If you construct `DfrrLoopConfig` directly, add the new percentile-assist fields or prefer `DfrrLoopConfig::default()` plus field overrides.
- If you deserialize `DfrrSearchMetrics` or inspect `KernelSearchStats.extra`, update downstream code to tolerate the new BQ1 counters.

[0.3.0]: https://github.com/Luiz-Frias/dfrr-kernel-rs/compare/v0.2.0...v0.3.0
