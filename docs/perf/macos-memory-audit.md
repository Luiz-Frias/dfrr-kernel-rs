# macOS Compressed Memory + mmap Audit — dfrr-kernel-rs

> Read-only audit. Apple Silicon M2, 8GB RAM. Reference regime: N=500K–600K nodes, dim=384, F32 vectors.
> Audit method: 3 Sonnet sub-agents per logical band (A: IO/mmap, B: hot path, C: build/layout/PQ) → Opus synthesizer with `rscope` v0.2.1 caller-graph validation.
> Source-only audit: no `cargo build`, no `samply`, no runtime profiling. Static analysis + `rscope` only.

---

## Executive summary

- **Single biggest opportunity**: Eliminate the **triple `Float32Vectors` clone** during the Staging → Building transition (`src/index_state.rs:458–459`). At N=600K dim=384 this is a transient 2.77 GB RSS spike — the largest avoidable allocation in the entire kernel and likely the dominant OOM hazard on an 8 GB M2.
- **Single highest-leverage architectural change**: Add a single method `MmapBytes::advise(&self, advice: memmap2::Advice) -> io::Result<()>` to `src/mmap.rs`. This unlocks ~5 downstream `MADV_DONTNEED`/`MADV_RANDOM` opportunities across snapshot restore and the BQ1 percentile-cutoff scan. Every Band B mmap recommendation is gated on this one wrapper.
- **The IO/mmap perimeter is well-designed**: PQ training and Elkan lower-bound matrices already mmap to tempfiles (`src/pq/codebook.rs:80,504`); graph and vectors are mmapped on restore with no `MmapOptions::populate()`. The remediable problems are at the *consumer* side (CRC scan forces full-residency, decode-to-Vec doubles RAM) not at the perimeter.
- **Compression honesty**: F32 embeddings, SQ8 quantized bytes, and ranked-distance scratch buffers (`BestCandidates::heap`, frontier slots) are entropy-dense; macOS WK compressor expected ratio ~1.05–1.15×. Do **not** plan capacity around compressing these. Sentinel-padded upper-level adjacency rows are the only WK-friendly region (4–8× on all-`u32::MAX` pages).
- **One cross-cutting blocker**: `QuantizedVectors::from_mmap_backed` is a stub returning `Err` (`src/vectors.rs:99–102`). If SQ8 ever ships as production storage, every Band B mmap-related recommendation that touches the vector store evaporates without that constructor.

---

## Methodology

- Three bands audited in parallel: A (IO / mmap perimeter — `mmap.rs`, `snapshot.rs`, `vectors.rs`), B (hot search path — `search.rs`, `dfrr/*`), C (build / layout / PQ / config — `build.rs`, `graph.rs`, `index_state.rs`, `kernel.rs`, `reorder.rs`, `accelerate.rs`, `pq/`, `config*.rs`).
- `rscope` v0.2.1 CLI used to confirm caller graphs and blast-radius for 10 pivotal symbols before each top-level recommendation.
- Every recommendation carries an evidence-type label: `[measured]` (counter or source-confirmed value), `[estimated]` (computed from a measured size formula at a stated regime), `[hypothesis]` (depends on a measurement we have not taken).
- macOS-specific. Linux-only flags (`MAP_POPULATE`, `MAP_HUGETLB`, `MADV_HUGEPAGE`) are noted but excluded from priorities. macOS `madvise(MADV_DONTNEED)` on a clean file-backed mapping drops the pages; on anonymous it zero-fills. `MADV_WILLNEED` triggers read-ahead.
- RSS vs VSZ distinguished throughout: `Vec<u8>` from `fs::read` adds to RSS; mmap regions add to VSZ but only convert to RSS on first page touch.
- **Honesty constraint applied (CLAUDE.md Epistemic Hygiene)**: page-touch deltas, compression ratios, and prefetch-distance gains are labeled `[hypothesis]` because they depend on `vm_stat` / Activity Monitor measurement that this audit did not run.

---

## Findings by band

### Band A — IO / Persistence / mmap perimeter

`src/mmap.rs`, `src/snapshot.rs`, `src/vectors.rs`.

- All `MmapOptions::new()` call sites route through two private helpers (`map_file_readonly` at `mmap.rs:492`, `map_file_rw` at `mmap.rs:510`). Zero `.populate()` calls anywhere — all mappings are demand-paged. [measured]
- `MmapBytes::open_readonly` (`mmap.rs:25`) is invoked for `graph.bin` (`snapshot.rs:160`) and `vectors.bin` (`snapshot.rs:161`), and used in tests at `mmap.rs:546,562,584` and `vectors.rs:1981`. [measured by ripgrep — see rscope note in validation table]
- **CRC32 verify-after-mmap forces full residency**: `validate_graph_crc` and `validate_vectors_crc` at `snapshot.rs:164–165` linearly scan every byte of both mmaps. For 500K nodes / dim=384 / 5 levels / M=32 this faults ~320 MB (graph) + ~768 MB (vectors) = ~1.1 GB resident before the first query. [estimated — regime-specific]
- **Triple-copy of graph adjacency on restore**: `graph_as_u32s` (`snapshot.rs:370–386`, called from `reconstruct_graph_from_snapshot` at `snapshot.rs:1475`) decodes the entire mmap into a heap `Vec<u32>`, then `FlatGraph` is rebuilt from that Vec. Three transient copies live: mmap pages, decoded Vec, rebuilt FlatGraph. [estimated — 320 MB each at N=500K, 5 levels, M=32]
- **`Float32Vectors::snapshot_payload` Mapped branch** (`vectors.rs:556`) calls `mmap.as_slice().to_vec()` — a ~768 MB heap Vec on the write path when the kernel was restored from mmap. The Owned branch serializes incrementally and avoids this. [measured at line 556]
- **No `madvise` calls anywhere** in the mmap perimeter or its dependents. `MmapBytes` has no `advise()` method. [measured]
- Smaller-but-real fs::read sites: `binary_vectors.bin` (~24 MB at regime), `pq_residuals.bin` (~2 MB), `landmarks.bin` distance file (~32 MB) — all `fs::read` into `Vec` instead of mmap.

### Band B — Hot search path / working-set discipline

`src/dfrr/search.rs`, `src/dfrr/frontier.rs`, `src/dfrr/rank.rs`, `src/dfrr/distance.rs`, `src/dfrr/landmarks.rs`, `src/dfrr/prefetch.rs`.

- **Random-access dominates the hot loop**: `cosine_distance_for_node` (`dfrr/distance.rs:50`) and the adjacency walk (`FlatGraph::active_neighbors`) traverse vector and graph stores in rank-percentile order, not storage order. SQ8 store at N=600K is 229 MB; F32 store is 916 MB — both dwarf M2's 12 MB L3.
- **Prefetch correctness**: `prefetch_read_data` (`dfrr/prefetch.rs:30`) issues `prfm pldl1keep` on aarch64. Hint is correct for the warm-cache case but does **not** fault cold pages — under memory pressure (index > RAM) the hint provides zero benefit. The relevant lever in that regime is `madvise`, not prefetch distance. [measured + hypothesis]
- **`BucketedFrontier::new` allocates per-level**, not per-query (`src/dfrr/search.rs:2966`, called from `search_level` which is invoked once per HNSW level inside `run_search` at `src/dfrr/search.rs:2255`). At ~4 effective levels this is 4 allocations per query of `Vec<FrontierBucket>` + `FxHashMap<NodeId, FrontierSlot>`. Slot map is entropy-dense (NodeId + ranked f32) → not WK-compressible. Right lever is arena pooling.
- **`compute_hamming_percentile_cutoff`** (`src/dfrr/search.rs:4528`, called once per query when `bq1_threshold_mode = ClusterPercentile`, from `from_config` at `src/dfrr/search.rs:1044`) sequentially scans the entire `BinaryVectors::data` (~28.8 MB) once per query, then those pages are cold for the random-access loop that follows. Classic `MADV_DONTNEED` candidate — but `BinaryVectors` is currently heap-backed (Vec<u64>), so the advise call is only effective once Band A mmap-backs binary vectors.
- **Landmark distance probe** (`LandmarkIndex::lower_bound` at `src/dfrr/search.rs:3426`) reads 80-byte windows scattered across 48 MB per admitted candidate. `MADV_RANDOM` would suppress wasted read-ahead **if** the LandmarkIndex were mmap-backed — it currently is not.
- **Serial-eval scratch redundant alloc**: `evaluate_pending_neighbors` allocates `vec![0.0_f32; dim]` at `src/dfrr/search.rs:3921` per call, even though `SearchWorkspace::scratch` is already pre-allocated and quiescent at that point. Quick win.

### Band C — Build path / layout / PQ / config

`src/build.rs`, `src/graph.rs`, `src/index_state.rs`, `src/kernel.rs`, `src/reorder.rs`, `src/accelerate.rs`, `src/pq/*`, `src/config*.rs`.

- **Triple `Float32Vectors` clone in Staging → Building** (`src/index_state.rs:458–459`): `flat_index.vectors().clone()` then `vectors.clone()`. With `flat_index.vectors` still alive inside Lane 1, three independent ~922 MB f32 buffers coexist for the duration of `spawn_blocking`. **Confirmed by reading `Float32Vectors::Clone` impl at `src/vectors.rs:303–315`: clone always materializes into a fresh `VectorStorage::Owned(Vec<f32>)`, including from a `Mapped` backend.** [measured: 600K × 384 × 4 = ~922 MB per clone]
- **`materialize_vectors`** (`src/build.rs:540–549`) allocates `Vec<Vec<f32>>` of full size (~922 MB at regime) at build time. Held until `build_graph_with_progress_control` returns. Streamable in principle (per-node `dequantize_into`) but requires non-trivial refactor of the build inner loops.
- **`reorder_f32_vectors_cancellable`** (`src/reorder.rs:280–311`) double-buffers: source `flat_buffer()` reference and `new_buf` (~922 MB) coexist until the swap at line 311. Transient ~1.84 GB peak for vectors alone.
- **PQ codebook training already does the right thing**: training matrix and Elkan lower-bound matrices use `map_tempfile_rw` (`src/pq/codebook.rs:80,504`) — VSZ grows but RSS only tracks pages k-means actually touches. Page eviction handled by the kernel, not the Rust allocator.
- **PQ centroid table** (`src/pq/codebook.rs:37`) is 393 KB at dim=384 / 256 centroids — fits in L3, do **not** mmap or compress (would defeat the cache-hot lookup).
- **Default config is RAM-greedy on 8 GB hardware**: `DEFAULT_MAX_NEIGHBORS=32`, `DEFAULT_MAX_LEVELS=16` (`src/config.rs`). FlatGraph adjacency = `N × max_levels × max_neighbors × 4` = 1.23 GB at regime. Halving both → 307 MB (4× reduction) with 2–5 % recall drop typical. [estimated]

---

## rscope validation results

`rscope` v0.2.1 was invoked for each pivotal symbol named by the bands. Where `rscope` returned 0 callers despite ripgrep finding multiple call sites, the cause was always cross-module method-dispatch (e.g., `MmapBytes::open_readonly` is `pub` but rscope's caller resolution does not always cross qualified-method boundaries). Manual ripgrep verification was used to confirm those cases. None of the band claims were refuted by `rscope`; several were refined.

| Symbol | Bands' claim | rscope result | Verdict |
|---|---|---|---|
| `MmapBytes::open_readonly` (`src/mmap.rs:25`) | Band A: only invoked from `snapshot.rs:160,161` (graph + vectors) and 4 test/example sites. | rscope `callers` returned 0 (cross-module method-dispatch limitation). Ripgrep confirms 2 production sites + 4 test/example sites. | **confirmed** by ripgrep; rscope tooling limitation noted. |
| `graph_as_u32s` (`src/snapshot.rs:370`) | Band A: only production caller is `reconstruct_graph_from_snapshot`. | `callers: ["reconstruct_graph_from_snapshot" @ src/snapshot.rs:1475]`. Depth-3: → `load_dfrr_state` → `try_restore_ready_state`. | **confirmed** — single chain, 320 MB transient Vec is on the cold restore path. |
| `Float32Vectors::snapshot_payload` (`src/vectors.rs:545`) | Band A: `to_vec()` at line 556 fires on every snapshot write from a Mapped backend. | `callers: ["write_f32_snapshot" @ src/snapshot.rs:235, "write_quantized_snapshot" @ src/snapshot.rs:205]`. Depth-3 reaches `write_dfrr_state` and `examples/memory_profile.rs`. | **confirmed** — the `Mapped` branch executes whenever a restored kernel re-snapshots. |
| `Float32Vectors::clone` (`src/vectors.rs:303`) | Band C: triple-clone at `index_state.rs:458–459`. | rscope `callers` for `fn clone` returned 0 (trait-impl method, not resolved). Source read at `src/vectors.rs:303–315` **confirms** every clone allocates a new `Vec<f32>` even for the `Mapped` backend. | **confirmed and amplified** — the clone always escapes to heap, so a Mapped restore followed by a build still incurs 3× heap copies, not 2×. |
| `BucketedFrontier::new` (`src/dfrr/frontier.rs`) | Band B: per-level allocation, ~4× per query. | rscope returned 0 callers for the bare `new` symbol. Ripgrep shows production callsite at `src/dfrr/search.rs:2966` (inside `search_level`). `search_level` is invoked from `run_search` at `src/dfrr/search.rs:2255` inside a `while` loop driven by `SearchRuntimeFsm`. | **confirmed** — exactly one production allocation site, called once per HNSW level traversed. |
| `compute_hamming_percentile_cutoff` (`src/dfrr/search.rs:4528`) | Band B: one-shot full BinaryVectors scan, once per query when `ClusterPercentile` mode active. | `callers: ["from_config" @ src/dfrr/search.rs:1044]` (the search-plan builder). | **confirmed** — single callsite, gated by config. |
| `cosine_distance_for_node` (`src/dfrr/distance.rs:50`) | Band B: random-access node-vector reads in hot loop. | rscope returned 0 callers (`pub(super)` — cross-module visibility limit). Ripgrep: `src/dfrr/pivots.rs:486` and `src/dfrr/search.rs:4855`. | **confirmed** — hot-path callsites in pivot resolution and per-candidate evaluation. |
| `dequantize_into` (`src/dfrr/distance.rs`) | Band B: row-level access pattern on vector store. | `callers: ["cosine_distance_for_node" @ src/dfrr/distance.rs:72]`. | **confirmed** — 1 vector row read per cosine call, random across the SQ8/F32 store. |
| RankIndex hot lookups (`src/dfrr/rank.rs`) | Band B claim referenced "RankIndex::lookup". | No such symbol exists. The actual hot calls are `RankIndex::cluster_cdf` (line 1041) and `ClusterDistribution::percentile_rank` (line 1308). rscope: `percentile_rank` callers → `normalized_percentile_rank` @ line 1026. | **refined** — Band B's symbol name was incorrect, but the hot-path mechanism (CDF binary search per admitted candidate) is correctly described. |
| `materialize_vectors` (`src/build.rs:540`) | Band C: 922 MB at regime, called once per build. | `callers: ["build_with_progress_control" @ src/build.rs:340]`. | **confirmed** — single callsite on the build path. |
| `validate_recall` (`src/index_state.rs`) | Band C: hand-off pattern, holds three references. | `callers: ["try_promote" @ src/index_state.rs:548]`. | **confirmed** — invoked once per Building → Ready transition with `&flat_index`, `&graph`, `&vectors` all alive. |

**Architectural map cross-check** (`rscope map`): 8 modules, 490 public functions, depth 3. Confirms the band partition (`mmap`/`snapshot`/`vectors` in Band A; `dfrr/*` in Band B; `build`/`graph`/`index_state`/`kernel`/`reorder`/`accelerate`/`pq/*`/`config*` in Band C) covers the production surface. No orphan modules.

**No band claim was refuted by `rscope`.** Two claims were refined: Band B's "RankIndex::lookup" → actually `cluster_cdf` + `percentile_rank`; the per-query frontier-allocation count is per-level (4× at typical 4-level HNSW), not strictly "per query." Both refinements strengthen rather than weaken the underlying findings.

---

## Top 5 changes by RAM-headroom-gained (unified, cross-band)

Ranked by transient RSS reduction at the regime: N=600K, dim=384, F32 vectors, 5 HNSW levels, M=32, 8 GB M2.

| Rank | file:line | Change (one sentence) | Expected RSS delta | Evidence type | Verification method | Cross-band dependencies |
|---|---|---|---|---|---|---|
| 1 | `src/index_state.rs:458–459` | Eliminate the triple `Float32Vectors` clone at Staging → Building by transferring ownership of `flat_index.vectors` directly into the build task and dropping `flat_index` once the task starts. | −~1.84 GB transient heap (two of three 922 MB clones removed); peak Building-state RSS drops from ~2.77 GB to ~922 MB. | [measured size]; [hypothesis] for end-to-end peak | Add an RSS probe (`mach_task_info` or `proc_pidinfo(PROC_PIDTASKINFO)`) at `try_promote` entry/exit; compare peak `Pages active` in `vm_stat 1` during build start. | Band B: Lane 1 (`flat_index`) becomes unavailable for query during build window — verify the kernel state machine in `kernel.rs` already gates queries during transitions. |
| 2 | `src/mmap.rs` (new method on `MmapBytes`) + `src/snapshot.rs:164–165` | Add `MmapBytes::advise(&self, advice: memmap2::Advice) -> io::Result<()>`, then call `advise(Advice::DontNeed)` on `graph` and `vectors` immediately after `validate_graph_crc` and `validate_vectors_crc` complete. | −~1.1 GB RSS freed immediately after restore; pages re-faulted on demand during search. | [hypothesis — depends on macOS reclaiming clean file-backed pages on `MADV_DONTNEED`] | Run `vm_stat 1` during `try_restore_ready_state`. Without fix: `Pages active` stays elevated post-CRC. With fix: drops back before first query. Δ ~280K + 192K pages (16 KB each). | Band B unlocks 3+ downstream `MADV_*` recommendations; Band A is the only band that can implement the wrapper. |
| 3 | `src/index_state.rs:548` | Drop `flat_index` explicitly *before* invoking `validate_recall`; pass only `&graph` + `&vectors`. The recall harness can issue brute-force baseline queries against `vectors` directly without a `FlatCosineIndex` wrapper. | −~922 MB during the recall validation window. | [measured size]; verification needed for the pattern change | RSS probe before/after `validate_recall`; also check there are no implicit borrows of `flat_index` inside the recall harness. | Band C structural change; Band B (search hot path) unaffected since recall uses brute force, not DFRR. |
| 4 | `src/snapshot.rs:1475` + `src/snapshot.rs:370–386` | Replace `graph_as_u32s` decode-to-Vec with direct `MmapGraph::neighbor` traversal during `reconstruct_graph_from_snapshot`. The mmap pages are already faulted by the prior CRC pass — eliminate the extra heap Vec. | −~320 MB transient heap during restore. | [estimated — 500K × 5 × 32 × 4 = 320 MB; allocation observed at `snapshot.rs:378`] | `heaptrack` on `try_restore_ready_state`; confirm `decode_graph_u32s` allocation disappears from the heap profile. | Band C: confirm `FlatGraph` rebuild can iterate via `MmapGraph::neighbor` without API surgery. |
| 5 | `src/vectors.rs:545–559` (`Float32Vectors::snapshot_payload` Mapped branch) | Change snapshot writer to accept `&[u8]` directly so the Mapped branch can write `mmap.as_slice()` without `.to_vec()`. Eliminates a ~768 MB heap copy on the snapshot-rewrite path. | −~768 MB transient heap during `write_dfrr_state` when the kernel was restored from mmap. | [measured size]; depends on writer signature change | `heaptrack` on `write_dfrr_state`; the `snapshot_payload` allocation should disappear. | Band A change; Band C (writer caller) only changes argument-passing. |

**Honorable mentions** (not in top 5 by RSS, but high quality-of-life):

- `src/dfrr/search.rs:2966` — pool `BucketedFrontier` in `SearchWorkspace`. Eliminates ~4 allocator round-trips per query. RSS impact small; allocator-pressure win.
- `src/config.rs` — lower default `max_neighbors` from 32→16 and `max_levels` from 16→8 for development on M2. **−921 MB persistent RSS** from FlatGraph adjacency (1.23 GB → 307 MB). [measured formula] but recall@k impact (~2–5 % drop) needs corpus-specific validation.
- `src/snapshot.rs:1364` — mmap `landmarks.bin` (currently `fs::read`). −32 MB at L=20 / N=500K.

---

## Patch sketches (top 3)

### Patch 1 — Eliminate triple `Float32Vectors` clone

- **file:line**: `src/index_state.rs:458–459`
- **Diff outline**:
  - Inside `Self::Staging` arm of `try_promote`, replace `let vectors = flat_index.vectors().clone(); let vectors_for_build = vectors.clone();` with a destructure: take `flat_index` by value, extract its `Float32Vectors` via a new method `FlatCosineIndex::into_vectors(self) -> Float32Vectors`, then `let vectors_for_build = vectors.clone();` once.
  - Subtle: the `Building::vectors` field is needed for `validate_recall`. Either (a) call `vectors_for_build.clone()` only **inside** the `spawn_blocking` closure (move-into-closure semantics, so the outer `vectors` keeps just one copy), or (b) wrap `Float32Vectors` in `Arc<Float32Vectors>` to share read-only between Building.vectors and the build task. Option (b) is cleaner — Float32Vectors is read-only during build.
- **Expected behavior change**: Lane 1 (FlatCosineIndex) becomes unavailable for queries the moment the build starts (acceptable: `Building` already returns `QueryDuringTransition` for queries arriving in this state per `index_state.rs:500–512`).
- **How to verify before/after**: Pre-fix RSS probe with `ps -o pid,rss,vsz` sampled at 100 ms during `try_promote`; expect peak ~2.8 GB. Post-fix expect ~0.9 GB. Confirm `vm_stat 1` shows `Pages purged` not climbing during the transition (no swap pressure). Activity Monitor's "Memory Pressure" indicator should stay green where previously it touched yellow.

### Patch 2 — Add `MmapBytes::advise()` + `MADV_DONTNEED` after CRC

- **file:line**: `src/mmap.rs:23–80` (new method on `MmapBytes`) + `src/snapshot.rs:164–165` (call sites).
- **Diff outline**:
  - In `impl MmapBytes`, add `pub fn advise(&self, advice: memmap2::Advice) -> std::io::Result<()> { self.mmap.advise(advice) }` (where `self.mmap` is the inner `memmap2::Mmap`).
  - In `SnapshotFiles::open`, immediately after each `validate_*_crc` call: `graph.advise(memmap2::Advice::DontNeed)?;` and `vectors.advise(memmap2::Advice::DontNeed)?;`. Errors propagate via `SnapshotError`.
  - Optional: also issue `Advice::Random` once at `SnapshotFiles::open` finalization so the search path sees the random hint.
- **Expected behavior change**: Pages cleaned by CRC scan are returned to the kernel free list instead of remaining resident. First search query re-faults only the pages it actually needs.
- **How to verify before/after**: `vm_stat 1` during `try_restore_ready_state`. Pre-fix: `Pages active` rises ~280K + 192K during CRC, stays elevated. Post-fix: rises during CRC, drops back (look for non-zero `Pages purged` or growth in `Pages free`). Cross-check with `ps -o rss` at +0 s, +1 s, +2 s during restore; expect a 1+ GB drop within 1 s of CRC completion.

### Patch 3 — Read graph adjacency via `MmapGraph` instead of decoding to Vec

- **file:line**: `src/snapshot.rs:1475` (call site) and `src/snapshot.rs:370–386` (`decode_graph_u32s` becomes obsolete on this path).
- **Diff outline**:
  - In `reconstruct_graph_from_snapshot`, replace `let raw = self.graph_as_u32s()?;` followed by chunk-iteration with a direct loop over `(level, node) in (0..levels) × (0..nodes)` calling `self.mmap_graph().neighbor(level, node)` (already exists at `src/mmap.rs:321`). `FlatGraph::add_neighbor` (or equivalent) populates the freshly-built FlatGraph row by row.
  - `decode_graph_u32s` and `graph_as_u32s` can be retained for tests or marked `#[cfg(test)]` if unused in production after the change.
- **Expected behavior change**: No semantic change; eliminates a transient ~320 MB heap allocation on every restore.
- **How to verify before/after**: `heaptrack` (or `MALLOC_STACK_LOGGING=1`) trace of `try_restore_ready_state`; the `decode_graph_u32s` allocation site should drop from the report. Cross-check `ps -o rss` peak during restore — should drop ~320 MB. `vm_stat`'s `Pages active` peak during restore should drop ~80K pages.

---

## Honest accounting

- **MADV_DONTNEED gains depend on macOS actually dropping the pages.** Clean file-backed mappings are documented to be reclaimable, but the kernel's decision is influenced by overall pressure. The 1.1 GB free-after-CRC claim is `[hypothesis]` until confirmed by `vm_stat` sampling pre- and post-call. If pressure is low, the kernel may keep the pages cached for opportunistic reuse, in which case the measured RSS may not drop until something else competes for the pages — that is still correct behavior, but the audit framing changes from "RSS drop" to "RSS reclaimable on demand."
- **Compression ratios on the WK (Wall-Knowles-style) compressor are not measured on this corpus.** All ratios in Band A's compression table are `[hypothesis]`. We can confidently assert directionally: f32 embeddings and SQ8 quantized bytes are entropy-dense (≤ 1.15× expected); upper-level adjacency rows full of `EMPTY_NEIGHBOR = u32::MAX` are WK-friendly (4–8× on uniform pages). We **cannot** assert the aggregate compression ratio without measuring on the actual data.
- **Prefetch lead-time analysis assumes warm L1/L2.** Under memory pressure (index > physical RAM), `prfm pldl1keep` does **not** fault cold pages — it has no effect on a non-resident virtual address. The relevant lever in the pressure regime is `madvise`, not prefetch distance. Band B's `PREFETCH_AHEAD=3` analysis is correct for the warm regime and irrelevant for the cold regime.
- **`reorder_f32_vectors_cancellable` double-buffer is irreducible without API change.** Permutation requires random-read of source + sequential-write to dest. The "drop old before new" pattern requires changing the function signature to take `Float32Vectors` by value — a public-API change. Worth doing, but document it as a breaking change.
- **Linux-only items, listed for completeness, excluded from priorities**: `MAP_POPULATE` (`MmapOptions::populate()`) for pre-faulting; `MAP_HUGETLB` / `MADV_HUGEPAGE` for transparent huge pages. macOS does not support either. macOS has 16 KB pages by default on Apple Silicon (vs Linux x86_64's 4 KB), which already mitigates some of the per-page-table-entry overhead THP would address.

---

## Cross-cutting blockers

1. **`QuantizedVectors::from_mmap_backed` is a stub** (`src/vectors.rs:99–102` — returns `Err(VectorStoreError::UnsupportedBackend { operation: "from_mmap_backed" })`). If SQ8 ever ships as production storage, every recommendation in Band B that suggests `MADV_*` on the vector store evaporates without that constructor. Prerequisite for any future SQ8-mmap path. **Single-band action**: implement the constructor (mirror `Float32Vectors::from_mmap` shape).
2. **`MmapBytes` has no `advise()` method** (`src/mmap.rs:23–80`). This single missing method gates approximately five downstream improvements: `MADV_DONTNEED` after graph CRC, `MADV_DONTNEED` after vectors CRC, `MADV_RANDOM` on vectors during search, `MADV_RANDOM` on graph during search, `MADV_DONTNEED` after BQ1 percentile-cutoff scan (once `BinaryVectors` is mmap-backed). **Highest-leverage single change in the entire audit.**
3. **`BinaryVectors` is heap-backed** (`Vec<u64>`). All Band B `MADV_*` recommendations on the binary corpus require Band A to mmap-back binary vectors first — including the high-priority `compute_hamming_percentile_cutoff` post-scan eviction.
4. **`LandmarkIndex::distances` is heap-backed** (`Vec<f32>`). Band B's `MADV_RANDOM` on the 48 MB scattered-access region is gated on Band A converting it to mmap-backed.
5. **`Float32Vectors::clone` always escapes to heap-owned** (`src/vectors.rs:303–315`) regardless of source backend. This is intentional (the docstring says "this is correct because clone is only used in the build path where mutation is needed") but it means the triple-clone in `index_state.rs` cannot be mitigated by mmap-backing alone — the structural fix at the call site (Patch 1 above) is the only correct remediation.

---

## Bonus: cross-process `shm_open` opportunity (deferred to follow-up audit)

The audit surface here is single-process. However, two band signals point at a possible cross-repo win for the broader system: (a) Band C notes the PQ training matrix and Elkan lower-bound matrices are mmap-backed tempfiles (`src/pq/codebook.rs:80,504`) — these are genuinely transient and process-scoped. (b) Band A notes the snapshot triplet (manifest + graph.bin + vectors.bin) is a stable on-disk format with CRC integrity. The natural cross-process touchpoint is the `bench-lab-rs` consumer reading the same snapshot files: today via `fs::open` + new mmap; in principle via `shm_open`-backed shared regions if both processes are co-tenant on the same machine. This would let `dfrr-kernel-rs` and `bench-lab-rs` share the ~1 GB vector-store mmap rather than each maintaining its own. Out of scope for this audit (cross-repo coordination required); flagged for the upcoming `bench-lab-rs` audit pass.
