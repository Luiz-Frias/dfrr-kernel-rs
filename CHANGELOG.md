# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.11.0] - 2026-04-19

### Added
- Typestate builder-in-builder pattern for the kernel's public config family
  (mirrors the canonical sca `VectorSearchRequestBuilder` shape at
  `crates/ports/src/vectordb_requests.rs:400-505`):
  - `DfrrLoopConfigBuilder` (23 fields) with dual newtype/raw setters
    (`ef_search` / `ef_search_raw`, `max_iterations` / `max_iterations_raw`,
    `bq1_threshold` / `bq1_threshold_raw`) — typed variants are infallible,
    `_raw` variants surface `DfrrLoopConfigError` on invalid input.
  - `DfrrKernelConfigBuilder` (7 fields) — kernel-root builder.
  - `DfrrConfigBuilder` (4 fields) — runs `DfrrConfig::validate` at finish.
  - `ClusteringConfigBuilder` (4 fields) with `balance_constraint_from_builder`
    for nested-builder ergonomics; `cluster_count_raw(usize)` validated setter.
  - `BalanceConstraintBuilder` (1 field, pattern consistency).
  - `FrontierConfigBuilder`, `PivotConfigBuilder`, `ConeConfigBuilder`,
    `LandmarkConfigBuilder`, `ClusterRankingConfigBuilder` — search-pipeline
    sub-configs.
  - `PQConfigBuilder` with `finish_for_dimension(dim)` wrapping
    `PQConfig::validate`, `ShadowPQConfigBuilder` with `codebook_from_builder`,
    `PQBoundConfigBuilder` with fallible `Build` gating
    `safety_margin > 0 && finite`.
- `crate::builders` submodule re-exporting
  `semantic_code_shared::{Need, Have, MaybeField, Build}` as the shared
  typestate alphabet.
- New sibling kernel method
  `DfrrKernel::search_with_loop_config_ref(&self, …, &DfrrLoopConfig)` for
  in-process callers that own a built config; avoids the JSON serde
  round-trip on the existing `search_with_config_override` path.
- UI tests under `tests/ui/config_typestate_*` + `tests/config_typestate_trybuild.rs`
  documenting the builder contract (all-setters-reach-`Build`, raw setters
  return `Result`).
- Crate-root re-exports of previously internal DFRR knobs:
  `PercentileTransportMode`, `PqScoringMode`, `CandidateEvalParallelism`,
  `BalanceConstraint`, `ClusteringAlgorithm`.

### Changed
- All existing config types keep public struct fields + `Default`; builders
  are purely additive. Factory methods (`PQConfig::for_dimension*`,
  `ShadowPQConfig::for_dimension`) are preserved as the canonical
  dimension-derived entry points.
- `semantic-code-shared` dependency usage deepens from errors-only to
  errors + typestate primitives.

## [0.10.0] - 2026-04-10

### Added
- Product Quantization (PQ) module (`src/pq/`): codebook training via seeded
  k-means, dimension-aware configuration, typed error variants, shadow PQ
  collector for parasitic measurement, and tightness report with decision gate.
- `PQConfig`, `PQCodebook`, `ShadowPQCollector`, `PQTightnessReport`,
  `PQDecision`, `PQError`, `PQReportPersistError`, `ShadowPQConfig`,
  `RatioStats` types.
- Shadow PQ parasitic measurement via `ShadowPQCollector::build()` with
  per-query ADC distance tables (`build_query_table()`, `shadow_distance()`).
- `PQTightnessReport::persist_to_dir()` / `load_from_dir()` for atomic JSON
  report persistence.
- `PQTightnessReport::decision()` Phase 09 decision gate with threshold-based
  outcomes: `Integrate`, `Partial`, `Skip`, `Insufficient`.
- `IndexState` variants now carry optional `ShadowPQCollector` for three-lane
  parasitic measurement alongside HNSW build and flat cosine paths.
- Versioned DFRR vector runtime path contract: `segmented_source_v1` is now the
  canonical runtime path and `legacy_vector_index_v0` remains as the deprecated
  compatibility path.
- `SegmentedFloatVectors`, `SegmentedFloat32Manifest`, `Float32SegmentLayout`,
  `NodeVectorAddress`, and typed `SegmentId` for manifest-backed in-memory float
  residency.
- Bounded segment batch scoring pipeline in `src/dfrr/batch.rs` using
  `crossbeam-channel` backpressure and `rayon` consumer parallelism.
- Source-backed ready-state warm path for published generations via
  `DfrrKernel::warm_from_source()`.
- Runtime/migration note under `docs/dfrr-segmented-runtime.md`.

### Fixed
- Snapshot restore failures now propagate as errors instead of silently falling
  back to rebuild.
- Invalid codebook layout detection and reporting in quantization path.
- Invalid ADC code rejection prevents silent corruption during PQ encoding.
- Shadow metrics alignment between collector and tightness report.
- K-means codebook training convergence and shadow review findings.
- Cluster group error propagation in DFRR ready-state construction.
- Segmented restore invariant hardening for edge cases with empty segments.
- Little-endian f32 snapshot decoding in mmap-backed vector path.
- Legacy ready-state config hash preservation across restore cycles.

### Changed
- Default `max_neighbors` aligned to 32 (was 16) for improved recall at moderate
  graph density.
- DFRR ready-state metadata now records both configured and resolved vector
  runtime paths.
- `DfrrReadyState` now stores float vectors behind a runtime-store boundary that
  can resolve to either legacy contiguous or segmented in-memory residency.
- Restore of the segmented runtime rebuilds segment-addressed float storage from
  persisted contiguous bytes plus rank-index cluster grouping.

### Performance
- `mul_add` fused multiply-accumulate ops in hot-path distance computations,
  enabling hardware FMA where available.
- Right-sized shadow PQ observation buffers to reduce allocation pressure during
  parasitic measurement collection.

### Migration Notes
- Treat `segmented_source_v1` as the default path for new integrations.
- Existing contiguous persisted payloads remain readable during the transition;
  the segmented path changes the in-memory runtime layout, not the compatibility
  contract of the persisted float payload.
- Search is still restore-only and still fails fast when the required DFRR ready
  state has not been prewarmed.
- PQ module is additive — no existing APIs changed. Shadow PQ collection is
  opt-in via `ShadowPQConfig { enabled: true, .. }`.

[0.10.0]: https://github.com/Luiz-Frias/dfrr-kernel-rs/compare/v0.9.0...v0.10.0

## [0.9.0] - 2026-03-30

### Breaking Changes
- `cluster_scale()` removed from `RankIndex` public API. Callers must use `cluster_transport_table()` for cross-cluster normalization. The scalar median-ratio approach is replaced by full OT-based quantile transport tables.
- `RankIndex::build_cancellable()` gains a `TransportResolution` parameter. Internal callers (clustering, kernel) pass `TransportResolution::default()`.
- `Bq1State` replaces `cluster_scale: f32` with `transport_table: QuantileTransportTable`. BQ1 percentile observation normalization now uses `transport_table.normalize(rank)` instead of `rank * cluster_scale`.

### Added
- `QuantileTransportTable`: OT-based cross-cluster normalization. Maps cluster-local percentile ranks to global percentile surface via `T_k(r) = F_global(F_k⁻¹(r))`. Binary search + linear interpolation at query time.
- `TransportResolution` enum: `Fine` (201 entries), `Balanced` (101, default), `Coarse` (51). Configurable quantile grid granularity.
- `RankIndex::build_with_resolution()`: explicit resolution control for transport table construction.
- `RankIndex::cluster_transport_table()`: primary public API for per-cluster normalization.
- `build_clustered_rank_index_with_resolution()`: clustering helper with explicit resolution.
- `build_clustered_rank_index_with_algorithm_and_resolution()`: full algorithm + resolution control.
- `Bq1ThresholdMode::ClusterPercentile`: corpus-adaptive BQ1 via O(N) histogram CDF scan (`compute_hamming_percentile_cutoff`).
- `FrontierRankSurface` enum: configurable frontier ordering (percentile vs raw distance).
- Search architecture decomposition: `Bq1Policy`, `SearchExecutionContext`, `SearchWorkspace`, `SearchRuntimeFsm`, `SearchRankContext`, `DfrrReadyStateCoordinator`, `DfrrSearchVariantFactory`.
- `DeferredPersistRuntime`: background snapshot persistence with bounded fan-out and cancellation.
- Memory profiling example (`examples/memory_profile.rs`) and profiling script.

### Fixed
- Quantile inversion off-by-one: `distance_at_quantile` used `ceil(q*total)` instead of `floor(q*total)+1`, systematically shifting transport mappings downward.
- Transport table endpoint: clusters spanning the global max now correctly reach `normalize(1.0) = 1.0`.
- Singleton cluster transport: identity fallback for clusters with <= 1 node (prevents flat constant mapping regression).
- Default frontier surface set to `RawDistance` for backward compatibility.

### Changed
- Distance backend unified across build, search, and DFRR paths via `DistanceBackend` enum.
- Default cluster selection uses largest assignment group with stable tie-break.
- Snapshot version bumped to V2 with search core model tag.
- Backward-compatible deserialization: old `cluster_scales` field accepted, transport tables rebuilt from CDFs if absent.

[0.9.0]: https://github.com/Luiz-Frias/dfrr-kernel-rs/compare/v0.8.0...v0.9.0

## [0.8.0] - 2026-03-25

### Breaking Changes
- `RankIndexError` gains a `Cancelled { stage }` variant — exhaustive matches must handle it. This parallels the existing `Cancelled` variants on `BuildError`, `ClusteringError`, and `SnapshotError`.

### Added
- Build telemetry: structured `tracing::info!` events for all four DFRR build stages — graph build, graph reorder, clustering, and rank-index build. Each stage emits `started`, `completed`, `cancelled`, and `failed` lifecycle events with `stage`, `elapsed_ms`, and stage-specific metadata fields.
- Heartbeat mechanism (`StageTelemetry`): threshold-based periodic progress events (`"still running"`) during long-running build stages, with configurable initial delay and repeat interval. Missed intervals are skipped rather than replayed to avoid catch-up bursts.
- `build_clustered_rank_index_with_algorithm()`: unified public entry point for clustered rank-index construction, parameterized by `ClusteringAlgorithm` and optional `BalanceConstraint`.
- `RankIndex::build_cancellable()` (crate-internal): cooperative cancellation support threaded through rank-index construction at ~256-assignment check intervals.

### Changed
- Clustering pipelines consolidated: `build_clustered_rank_index` and `build_kmeans_clustered_rank_index` now delegate through a single algorithm-dispatched implementation with shared telemetry.
- `#[instrument]` span on reorder moved from `reorder_graph` to `reorder_graph_cancellable` so cancellable callers get the tracing span.
- Internal clustering refactored to a two-phase prepare + build-rank-index pattern, separating centroid assignment from rank-index construction for cleaner telemetry boundaries.

[0.8.0]: https://github.com/Luiz-Frias/dfrr-kernel-rs/compare/v0.7.0...v0.8.0

## [0.7.0] - 2026-03-24

### Breaking Changes
- **Search is now restore-only**: `DfrrKernel::search()` requires an explicit `warm()` call before first use. Search no longer lazily builds or restores DFRR ready state. Callers that relied on first-search initialization must add an explicit `warm(index, context, cancellation)` call.
- `DfrrKernelConfig` moved from `kernel.rs` to `config.rs` (re-exported from `kernel` module). Gains `Serialize`, `Deserialize`, and `PartialEq` derives.
- `DfrrStateIdentity` and `DfrrStateMetadata` gain a `config_fingerprint: DfrrReadyStateConfigFingerprint` field; exhaustive initializers must set it.
- `dfrr_state_exists()` now requires a `DfrrReadyStateConfigFingerprint` parameter.
- `KernelStateKey` is keyed by config fingerprint alongside collection identity and state fingerprint.
- Persisted DFRR state directory layout changed from `dfrr/` to `dfrr/configs/<fingerprint>/`; existing snapshots are not migrated — the kernel rebuilds once on the next `warm()` to backfill the new layout.

### Added
- `DfrrReadyStateConfigFingerprint`: FNV-1a-based stable fingerprint over graph build config + clustering config. Distinguishes persisted ready states produced by different DFRR configurations under the same snapshot generation.
- `DfrrKernelConfig::ready_state_config_fingerprint()` computes the stable fingerprint from graph + clustering inputs (loop-only search knobs are intentionally excluded).
- Leader election for entry state transitions: `claim_terminal_phase()` atomically claims `Absent → Building` or `Absent → Restoring`, preventing duplicate concurrent builds. `promote_restore_to_building()` transitions `Restoring → Building` when restore fails.
- `SearchEntryWork` enum for search-specific state resolution with explicit `Missing` and `Unavailable` variants.
- Structured error types: `vector:dfrr_ready_state_missing` (no warm binding) and `vector:dfrr_ready_state_unavailable` (failed/cancelled entry) with config fingerprint and snapshot dir metadata.
- `publish_error_state()` preserves existing `Ready` state — a late error cannot downgrade `Ready → Failed`.
- GitHub Actions release workflow: validates tag against `main` HEAD, runs CI (clippy + nextest + audit), extracts CHANGELOG section, and publishes GitHub Release.
- DFRR build parity redesign plan and progress tracking under `docs/plans/`.
- Proof lane documentation updated with restore-only search contract.

### Changed
- Search path is restore-only: removed `fallback_binding()` and all lazy build/restore code from the search path. `binding_for_search()` returns `Result` and errors immediately when no warm binding exists.
- Snapshot directory layout namespaced by config fingerprint: `dfrr/configs/<hex-fingerprint>/dfrr_state.json` instead of `dfrr/dfrr_state.json`.
- `DfrrKernel::new()` precomputes the config fingerprint at construction time.

### Migration Notes
- **Required**: Add an explicit `warm(index, context, cancellation)` call before the first `search()` call. Without it, search returns a `vector:dfrr_ready_state_missing` error.
- If you construct `DfrrStateIdentity` directly, add `config_fingerprint: DfrrReadyStateConfigFingerprint::new(value)`.
- If you call `dfrr_state_exists()`, pass the config fingerprint as the second argument.
- Existing persisted DFRR snapshots under the old flat `dfrr/` layout will not be found by the new namespaced loader. The kernel rebuilds once during the next explicit `warm()` and persists under the new `dfrr/configs/<fingerprint>/` layout.

[0.7.0]: https://github.com/Luiz-Frias/dfrr-kernel-rs/compare/v0.6.0...v0.7.0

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
