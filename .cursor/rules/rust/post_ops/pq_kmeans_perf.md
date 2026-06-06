# Post-Op: PQ K-means Perf Stack — Round 1

> **Date**: 2026-04-17
> **Branch**: `feature/pq-kmeans-perf` (off `fix/pq-frontier-metrics` @ `98ef655`)
> **Commits**: `50db01f` (plan doc), `a041def` (mmap wrapper), `697c9c8` (training_data mmap), `b6392cd` (SIMD squared_l2), `6479e84` (rayon + alloc hoist)
> **Parent plan**: `/Users/luizfrias/.claude/plans/aligned-with-the-disk-spill-jiggly-panda.md`
> **Nightly governance**: required log per `bench-lab-rs/.cursor/rules/rust/modules/05_toolchain_and_nightly_governance.mdc`

---

## Patterns Exercised

### 1. `std::simd` portable SIMD (nightly, feature-gated)
- Gate: `Cargo.toml` `portable_simd = []` feature + `#![cfg_attr(feature = "portable_simd", feature(portable_simd))]` in `src/lib.rs`
- Location: `src/accelerate.rs::squared_l2_portable_simd`
- Shape: `Simd::<f32, 8>::from_slice` over `chunks_exact(8)` with scalar tail, final `reduce_sum()`
- Hypothesis: for PQ k-means at `sub_dim=8` (the 99.4%-hot inner loop), a direct `f32x8` kernel beats both scalar (no auto-vec through `fold`) and Accelerate (3 BLAS calls' overhead at n=8 exceeds the work)
- Outcome TBD: needs criterion microbench + end-to-end bench run at N=800K. Parity with scalar verified to 1e-5 on both dim-8 and dim-384 inputs.

### 2. Three-backend compile-time dispatch
- Pattern: extend `DistanceBackend` enum + `active_distance_backend()` const-fn selector with nested `#[cfg(...)]` blocks
- Priority: `portable_simd` > `Accelerate` (macOS default) > `Scalar` (fallback)
- Rationale: matches existing house style (no `OnceLock`-based runtime dispatch needed since NEON is baseline on ARM64 — compile-time is sufficient)
- Lint trap hit + fixed: stacking two `#[cfg_attr(..., expect(dead_code))]` attributes on the same enum variant caused unfulfilled-lint-expectation under `--all-features`. Merge into one `cfg_attr(any(...), expect(...))` to fire exactly once.

### 3. Anonymous `tempfile::tempfile()` + `memmap2::MmapMut` for large scratch
- Pattern: `src/mmap.rs::MmapBytesMut` + `map_tempfile_rw(size_bytes)`
- Safety boundary: single `#[expect(unsafe_code)]` per helper fn (matches existing `map_file_readonly` pattern in the same file); backing file unlinked at creation, lifetime tied to `MmapBytesMut` RAII
- `bytemuck::try_cast_slice_mut::<u8, f32>` for safe `&mut [u8]` → `&mut [f32]` — `MmapMut` is page-aligned (16 KB on macOS), super-alignment of `f32`
- Moves PQ `training_data` (~1.23 GB at N=800K) off Rust heap into kernel page cache. Pre-change process footprint was 13.2 GB on 8 GB M2 (thrashing OS swap) — expected post-change: <4 GB resident

### 4. Bounded rayon pool on mixed perf/efficiency cores
- Pattern: `ThreadPoolBuilder::new().num_threads(6).build()?.install(|| (0..n).into_par_iter().map(|i| {...}).collect::<Result<Vec<_>, _>>())`
- Justification: M2 has 4P + 4E = 8 logical; reserve 2 cores for tokio runtime + ANE Services + OS background. `num_threads(6)` gives 6× parallelism without oversubscription
- Determinism preserved: partition seeds are `seed ^ KMEANS_SEED_BASE ^ sub_idx` (order-independent), so rayon's execution order does not affect results. Guard test: existing `training_is_deterministic` asserts bit-equal output on repeated training with same seed.
- Lint trap: helper extraction was required — after wrapping the rayon logic, `PQCodebook::train` crossed the 100-line clippy `too_many_lines` threshold. Extracted `train_sub_partitions_parallel` helper.

### 5. Alloc hoist with `mem::swap`
- Pattern: instead of `let prev = x.clone(); x.fill(0.0); /* accumulate into x */`, hoist the prev buffer outside the loop and `mem::swap(&mut prev, &mut x); x.fill(0.0);`
- Applied to `prev_centroids` in `fn kmeans` — eliminates one `Vec<f32>` alloc per iteration (up to 25 iter × n_sub=48 × partition → O(1000) allocations avoided per PQ train)

---

## Tooling Friction Observed

1. **Sub-agent sandbox scope**: `Agent` tool sub-agents are scoped to the conductor's CWD (`bench-lab-rs`). Edit/Write/Bash to sibling repos (`dfrr-kernel-rs`) is denied regardless of `mode: bypassPermissions`. Mode governs prompts, not sandbox root. Pivot: conductor executes serially.

2. **Pre-commit hook patch-restore conflict**: prek stashes unstaged files before running hooks that may modify tree (e.g. clippy editing Cargo.lock). If the stash-restore conflicts with hook changes, commit fails. Fix: stage `Cargo.lock` alongside source changes so the hook's lockfile update is already in the commit.

3. **`cargo-nextest-unit` hook is `--lib`-scoped**: `.pre-commit-config.yaml:185` runs `cargo nextest run --workspace --lib --all-features`. Examples (like the pre-broken `memory_profile.rs`) are NOT compiled by the hook — don't waste time debugging example errors during the commit cycle.

4. **Nested `#[cfg_attr(...)]` with `expect(dead_code)`**: stacking two cfg_attr attributes with the same expect lint results in `unfulfilled-lint-expectations` when both conditions are true. Merge into a single `cfg_attr(any(...), expect(...))`.

5. **Needless `return` inside cfg-gated blocks**: when a cfg-gated `{ return f(a, b); }` is the fn's last (or only-compiling) expression, clippy flags it `needless_return`. Drop the `return` keyword and make the block a tail expression.

---

## Decision — Round 1 Outcomes

- **Keep**: all three SIMD backends (scalar / Accelerate / portable_simd). Compile-time dispatch per feature flag.
- **Keep**: rayon over n_sub partitions with `num_threads(6)`.
- **Keep**: `training_data` on mmap.
- **Keep**: `prev_centroids` hoist.
- **Pending**: criterion microbench to pick winner-per-lane-width (Worker A pointed to this in bench-lab-rs; deferred pending test-harness scaffolding).
- **Pending**: end-to-end bench at N=800K post-merge to measure `pq_build_seconds` vs the 3129.3s baseline. Pass bar: <500s (≥6×).

---

## Follow-ups (Tracked in Linear)

- **FOR-173**: Metal/MPS GPU PQ k-means initiative
- **FOR-174**: Profile full-index wall-time post-PQ-SIMD — warm_from_source + HNSW build
- **FOR-175**: Add OpenBLAS backend for squared_l2 — Linux/cloud deployment

---

## Next Round (Worker C — Elkan/Hamerly)

Base: `feature/pq-kmeans-perf` (current HEAD)
Scope: replace `kmeans` inner iter loop with Elkan's bounded-distance variant. Bit-equal parity vs current implementation mandatory (Elkan is exact, not approximate).
Expected win: ~2× after iter ~5 (classic Elkan speedup curve). Stacks on top of SIMD + rayon primitives.
