# PQ K-means Training Perf — SIMD + Rayon + Disk-Spill + Elkan

> **Status**: In-progress — Round 1 (Workers A/B/D) setup in flight
> **Scope**: `src/pq/codebook.rs` k-means training perf. SIMD via `DistanceBackend` extension; rayon over n_sub partitions; memmap2 disk-spill for training_data; Elkan bounds in Round 2.
> **Date**: 2026-04-17
> **Branch context**: `feature/pq-kmeans-perf` off `fix/pq-frontier-metrics` (HEAD `98ef655`)
> **Baseline**: PQ train 3129.3s at N=800K on Apple M2/8GB; 99.4% of samples in `assign_to_nearest_centroids → squared_l2` (scalar iter/zip/map/fold)
> **Parent plan**: `bench-lab-rs/../.claude/plans/aligned-with-the-disk-spill-jiggly-panda.md`

---

## Executive Summary

1. Three parallel worker branches in Round 1, each in its own worktree at `.claude/worktrees/{a,b,d}`:
   - **Worker A**: SIMD `squared_l2` — extend `accelerate::DistanceBackend` enum with `PortableSimd`; add `pub fn squared_l2` with scalar / Accelerate / portable_simd backends.
   - **Worker B**: rayon `par_iter` over `n_sub=48` partitions (`ThreadPoolBuilder::num_threads(6)`) + hoist `prev_centroids` alloc.
   - **Worker D**: `memmap2::MmapMut` over `tempfile::tempfile()` for `training_data`; strided sub-vector views instead of per-partition copies.
2. **Round 2** (sequential, post Round-1 merge): Worker C — Elkan/Hamerly bounded k-means (bit-equal parity mandatory).
3. **Round 3** (experimental, separate branch): Worker E — `kmeans_early_abandon` Cargo feature, off by default.
4. **Commit coordination**: mkdir-based atomic lock at `.claude/commit-lock`, 180–300s randomized backoff, max 10 retries.
5. **Pass bar**: PQ train <500s at N=800K (≥6×), peak RSS <4GB (fits 8GB RAM), all parity tests bit-equal.

---

## 1. Hot Path Evidence

macOS `sample` capture (10s, PID 98727, 4904 samples). Flat profile from "Sort by top of stack":

| Symbol | Samples | Share |
|---|---|---|
| `mach_msg2_trap` | 117696 | 88% (kernel IPC waiting, idle threads) |
| `__psynch_cvwait` | 49040 | — (condvar waiting) |
| `semantic_code_dfrr_hnsw::pq::codebook::kmeans` | **4904** | **100% of active CPU** |
| `__workq_kernreturn` | 4904 | — (idle worker queue) |
| `kevent` | 4899 | — (tokio event loop parked) |

Hot-thread call stack (thread `sca-cli-rt` 24385613):
```
tokio::blocking::pool
  → adapters::vectordb_local::warm_loaded_generation_source_at_path
    → DfrrKernel::warm_from_source (kernel.rs:1068)
      → build_dfrr_state_from_vector_slices (kernel.rs:1576)
        → build_pq_bound_if_eligible (kernel.rs:1641)
          → PQCodebook::train (pq/codebook.rs:51)
            └─ for sub_idx in 0..48 {          // ← sequential at codebook.rs:104
                 kmeans(sub_vectors, sub_dim=8, k=256, max_iters=25)
                   └─ assign_to_nearest_centroids (line 483)
                     └─ squared_l2 (line 607)  // ← 99.4% of samples
               }
```

All 8 rayon worker threads park in `wait_until_cold` for the full window; tokio runtime parks in `kevent`. Single-threaded critical path.

---

## 2. Design — Extend, Don't Reinvent

### SIMD dispatch (Worker A)
- **Extend** `src/accelerate.rs::DistanceBackend` enum with `PortableSimd` variant (cfg-gated).
- **Extend** `active_distance_backend()` const-fn selector at `accelerate.rs:46–56` with new cfg branch.
- **Add** `pub fn squared_l2(a: &[f32], b: &[f32]) -> f32` with three backends:
  - **Scalar**: `a.iter().zip(b).map(|(x,y)| (x-y).powi(2)).sum::<f32>()` — prefer `.sum::<f32>()` over `.fold(0.0, +)` for looser associativity
  - **Accelerate**: expand `||a-b||² = ||a||² − 2·a·b + ||b||²` via existing `dot_f32` + `sum_squares_f32`
  - **portable_simd** (`#[cfg(feature = "portable_simd")]`, `#![feature(portable_simd)]` in module): `std::simd::f32x8`, `as_simd::<8>()` for tail, `reduce_sum()`
- **Rewrite** `codebook::squared_l2` (line 607) + `squared_l2_scaled` (line 618) to delegate to `crate::accelerate::squared_l2`.

### rayon + alloc (Worker B)
- **Wrap** n_sub loop at `codebook.rs:104`:
  ```rust
  let pool = rayon::ThreadPoolBuilder::new().num_threads(6).build()?;
  let sub_results: Result<Vec<_>, _> = pool.install(|| {
      (0..config.n_sub).into_par_iter().map(|sub_idx| { /* existing kmeans body */ }).collect()
  });
  ```
- 4P + 4E = 8 logical cores on M2; reserve 2 for tokio + ANE + OS.
- **Hoist** `prev_centroids` allocation out of the iter loop (`codebook.rs:436`); use `std::mem::swap(&mut prev_centroids, &mut centroids)` before `centroids.fill(0.0)`.

### Disk-spill (Worker D)
- **Extend** `src/mmap.rs` with `pub struct MmapBytesMut` wrapper over `memmap2::MmapMut`, matching `MmapBytes` RAII style (lines 18–81).
- **Add** `pub fn map_tempfile_rw(size_bytes: usize) -> Result<MmapBytesMut>` using `tempfile::tempfile()` + `memmap2::MmapMut::map_mut`.
- **Move** `tempfile = "3"` from `[dev-dependencies]` (Cargo.toml:66) to `[dependencies]`.
- **Swap** `let mut training_data = vec![0.0_f32; n_vectors * dimension];` at `codebook.rs:66` → `MmapBytesMut` view cast to `&mut [f32]` via `bytemuck::cast_slice_mut`.
- **Sub-vector extraction** (lines 109–117) → strided slicing of mmap view (zero-copy; eliminates per-partition `vec![...]; copy_from_slice(...)` pair).

### Elkan (Worker C, Round 2)
- Replace inner `for _iter in 0..max_iters` loop in `kmeans()` (codebook.rs:427) with Elkan's bounds:
  - Per-vector upper bound `u[i]`
  - Per-centroid-pair lower bounds `l[i][c]`
  - Per-iteration center drift `delta[c]`
  - Skip `squared_l2` recompute when `u[i] ≤ lb[i]`
- Bit-equal parity with non-Elkan variant is mandatory (Elkan is an exact algorithm).

### Early-abandon (Worker E, Round 3, SEPARATE BRANCH)
- Branch: `feature/pq-kmeans-early-abandon-experiment` (NOT merged back without further review).
- Cargo feature `kmeans_early_abandon`, off by default.
- Scalar-only abandon variant; document SIMD interaction (portable_simd fold doesn't branch-abandon).

---

## 3. Testing — Hybrid TDD, Parity-First

Every worker follows the same rhythm:
1. **First commit**: failing parity test named `<new_fn>_matches_scalar`, shape per existing `dot_f32_dim384_matches_scalar` at `codebook.rs:201`.
2. **Subsequent commits**: implement in logical steps; each commit keeps the tree green.
3. **Verify**: `cargo fmt --all && prek run cargo-clippy -a && prek run cargo-nextest-unit -a` clean.

Parity tolerances:
| Comparison | Tolerance |
|---|---|
| SIMD (`squared_l2` variants) vs scalar | 1e-5 absolute on unit-normalized 384-dim |
| rayon vs sequential codebook training | bit-equal (partition seeds are independent; order-invariant) |
| mmap vs heap `training_data` | bit-equal |
| Elkan vs non-Elkan | bit-equal (exact algorithm) |
| Early-abandon on vs off | ≤0.1% centroid drift (tie-break variability documented) |

---

## 4. Commit Coordination

Shared `mkdir`-based atomic lock prevents pre-commit hook collision (shared `.cache/pre-commit/` venv, sccache server, gitleaks/semgrep state). **Every git commit in every worker uses this wrapper**:

```bash
COMMIT_LOCK=/Users/luizfrias/CursorAI/dfrr-kernel-rs/.claude/commit-lock
attempts=0
until mkdir "$COMMIT_LOCK" 2>/dev/null; do
  attempts=$((attempts + 1))
  if [ "$attempts" -gt 10 ]; then
    echo "commit-lock: exceeded 10 retries (~50 min)" >&2
    exit 1
  fi
  sleep $((180 + RANDOM % 120))   # 180–300s randomized jitter
done
trap 'rmdir "$COMMIT_LOCK" 2>/dev/null' EXIT INT TERM
git commit -m "<msg>"
RC=$?
rmdir "$COMMIT_LOCK"
trap - EXIT INT TERM
exit $RC
```

Max total wait: 10 × 300s ≈ 50 min hard ceiling. Randomized jitter prevents thundering-herd.

---

## 5. Pass Criteria

| Axis | Baseline | Pass bar | Stretch |
|---|---|---|---|
| PQ train at N=800K | 3129.3s | <500s (≥6×) | <100s (≥30×) |
| Process peak RSS during PQ train | 13.2 GB (swap-bound) | <4 GB (fits RAM) | <2 GB |
| Full index at N=661884 chunks | 18586.6s | <4000s | <1000s |
| Clippy gates | — | zero `unwrap` / `expect` / `panic` / `allow_attributes` | — |
| Parity tests (all) | — | green per §3 tolerances | — |

---

## 6. Critical Files — Line-Disjoint in Round 1

| Path | Worker | Lines | What |
|---|---|---|---|
| `src/accelerate.rs` | A | 24–56 | extend `DistanceBackend` + `active_distance_backend()` |
| `src/accelerate.rs` | A | (new) | add `pub fn squared_l2` + parity tests |
| `src/pq/codebook.rs` | A | 607–627 | delegate `squared_l2` + `squared_l2_scaled` |
| `src/pq/codebook.rs` | B | 104, 436 | rayon wrap + hoist `prev_centroids` |
| `src/pq/codebook.rs` | D | 66, 90, 109–117 | mmap `training_data` + strided sub-vectors |
| `src/mmap.rs` | D | (new) | `MmapBytesMut` + `map_tempfile_rw` |
| `Cargo.toml` | A | (new feature) | add `portable_simd` optional feature |
| `Cargo.toml` | D | line 66 | move `tempfile = "3"` from dev-deps to `[dependencies]` |

Round-1 line ranges in `codebook.rs` are disjoint: A at 607–627, B at 104 + 436, D at 66 + 90 + 109–117. Cherry-pick order: D → A → B (D's Cargo.toml edit first, then A's feature addition, then B's pure-function-body change).

---

## 7. Follow-ups (Linear)

Parent plan §11 tracks these; recreated here for locality:
- **(a)** Metal/MPS GPU PQ k-means initiative (>500 LOC, separate cycle)
- **(b)** warm_from_source 3129.3s + full-index 18586.6s investigation (post-SIMD evidence)
- **(c)** BLAS/OpenBLAS Linux path for `squared_l2` (conditional fold-in if <200 net LOC during Worker A)

---

## 8. Post-Op Log (Required)

Per `bench-lab-rs/.cursor/rules/rust/modules/05_toolchain_and_nightly_governance.mdc`, append findings to `.cursor/rules/rust/post_ops/pq_kmeans_perf.md` after Round 1 merge:
- Date
- Pattern / feature exercised (`portable_simd`, rayon `ThreadPoolBuilder` in kmeans, memmap2 disk-spill)
- Hypothesis
- Outcome + evidence (measured `pq_build_seconds`, peak RSS, lane-width winner)
- Decision (keep / revert / gate / revisit)
- Tooling friction (lint/formatter issues encountered)
