# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
