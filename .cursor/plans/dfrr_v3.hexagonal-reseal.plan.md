---
name: dfrr-kernel-hexagonal-reseal
overview: Whole-`src/**` redesign of dfrr-kernel-rs into a MODULE-LEVEL hexagonal modular-monolith (single crate), executed as a staged roadmap that folds into + hardens the existing Active "API Surface Stabilization (SCA + DFRR)" initiative (re-scoped to "DFRR Kernel Hexagonal Reseal", dfrr-first, with a mirrored SCA initiative blocked at the boundary). Layers domain/ports/adapters/infra/app/config with inward-only deps enforced by a semgrep lint + sealed-port trybuild. The fission target IS the hexagonal layout (one pass, no double-churn). Hardened with a two-tier behavior baseline (in-crate golden + bench-lab macro), differential-oracle dual-path, signed rollback tags, and a SearchOverlays/adapter consolidation. pq folds into the domain. Hot path stays 100% static dispatch — no dyn ports in the search loop.
initiative: DFRR Kernel Hexagonal Reseal (re-scoped from "API Surface Stabilization (SCA + DFRR)")
status: proposed
todos:
  - id: P00.B1
    content: "P00.B1 Create domain/ports/adapters/infra/app/config skeleton + checked-in symbol→home move-map (no logic change)"
    status: pending
  - id: P00.B2
    content: "P00.B2 Extract + SEAL hot driven ports (VectorStore, UpperBound) into domain/ports via sealed-supertrait; transplant SCA lend_sealed trybuild → tests/ui port-sealing cases"
    status: pending
  - id: P00.B3
    content: "P00.B3 Carve 2 cold IO ports — SnapshotStore (snapshot+report persist) + ScratchAllocator (PQ k-means mmap); fix the 2 domain→IO violations (pq/codebook, pq/report)"
    status: pending
  - id: P00.B4
    content: "P00.B4 Classify distance/accelerate + reorder as domain compute primitives; author semgrep dep-rule pack (domain↛persistence/infra-IO); PROPOSE pre-commit wiring (needs explicit approval)"
    status: pending
  - id: P00.GATE
    content: "P00.GATE Exit: skeleton compiles, ports sealed (trybuild green), dep-lint dry-run clean, golden+bench baselines live, no logic change vs baseline"
    status: pending
  - id: PRQ.B0
    content: "PRQ.B0 In-crate golden baseline — shared corpus module + exact neighbor-ID/score (tol 1e-6) + full DfrrSearchMetrics snapshots across representative configs"
    status: pending
  - id: PRQ.B0B
    content: "PRQ.B0B bench-lab-rs macro baseline — fresh run, newest stable cartesian/sharding configs; recall@k floor + latency; absorbs existing 'recall@k regression gate' issue"
    status: pending
  - id: PRQ.B1
    content: "PRQ.B1 `internal-test-support` feature + gated crate-internal test-support module"
    status: pending
  - id: PRQ.B2
    content: "PRQ.B2 tests/testkit/ tree; migrate shared fixtures/builders/assertions; remove stray .DS_Store"
    status: pending
  - id: PRQ.B3
    content: "PRQ.B3 Migrate typestate + privacy proofs onto gated support; regenerate trybuild .stderr goldens"
    status: pending
  - id: PRQ.B4
    content: "PRQ.B4 Adopt cargo-public-api + cargo-semver-checks as surface inventory/ratchet; record anchor (158 facade exports / 277 internal pub fn)"
    status: pending
  - id: PRQ.B5
    content: "PRQ.B5 Orchestration capability spike — validate recursive-spawn depth + firecrawl/exa current guidance; pick conductor model"
    status: pending
  - id: PRQ.GATE
    content: "PRQ.GATE Exit: baselines committed & green; testkit compiles; just pc-full green"
    status: pending
  - id: P01.B1
    content: "P01.B1 Extract search program/plan/phases → domain/dfrr/search/*; preserve sealed-phase typestate"
    status: pending
  - id: P01.B2
    content: "P01.B2 Extract runtime FSM / workspace / state / metrics from the monolithic state bag"
    status: pending
  - id: P01.B3
    content: "P01.B3 Extract candidate-eval / level-exec / routing / finalize execution units"
    status: pending
  - id: P01.B4
    content: "P01.B4 Consolidate dfrr_search/_with_strategy behind SearchOverlays + presets; lift kernel execute_search_variant → app/search_adapter; delete legacy via differential oracle"
    status: pending
  - id: P01.GATE
    content: "P01.GATE Exit: golden bit-stability + bench delta + typestate trybuild + just pc-full + just proof; signed rollback tag"
    status: pending
  - id: P02.B1
    content: "P02.B1 Split frontier.rs → domain/dfrr/frontier/{bucket,pull_policy,completion,routing_stats,entry}"
    status: pending
  - id: P02.B2
    content: "P02.B2 Split rank.rs → domain/dfrr/rank/{assignment,rank_index,transport,cdf,cluster_centroids}"
    status: pending
  - id: P02.B3
    content: "P02.B3 Fold pq → domain/dfrr/pq/{codebook,shadow,report-value,config}; wire ScratchAllocator + ReportStore ports; typed routing sub-configs"
    status: pending
  - id: P02.B4
    content: "P02.B4 Re-home pivots/landmarks/ub/distance behind narrower domain seams (ub stays concrete on hot path)"
    status: pending
  - id: P02.GATE
    content: "P02.GATE Exit: frontier/rank/routing/pq/metrics suites + golden + just pc-full; signed rollback tag"
    status: pending
  - id: P03.B1
    content: "P03.B1 Split kernel.rs → app/{facade,coordinator,ready_state,warm,search_adapter} (adapter seeded in P01.B4)"
    status: pending
  - id: P03.B2
    content: "P03.B2 Split snapshot.rs → adapters/persistence/{manifest,persist,restore,validate} behind SnapshotStore port"
    status: pending
  - id: P03.B3
    content: "P03.B3 Normalize config/ layering + versioning; preserve builder-in-builder ergonomics"
    status: pending
  - id: P03.B4
    content: "P03.B4 Narrow index-state (app) fingerprinting + restore/build coordination + domain/error placement"
    status: pending
  - id: P03.GATE
    content: "P03.GATE Exit: kernel/snapshot/warm-restore suites + golden + just pc-full + just proof; signed rollback tag"
    status: pending
  - id: P04.B1
    content: "P04.B1 Split clustering → domain/clustering/{seed,assign,refine,preparation,cancel} (Sonnet-eligible)"
    status: pending
  - id: P04.B2
    content: "P04.B2 Re-home vectors: VectorStore trait → domain/ports; impls (Quantized/Float32/Segmented/Binary) → adapters/vectors (Float32↔mmap fusion kept whole, unsafe co-located)"
    status: pending
  - id: P04.B3
    content: "P04.B3 Split build.rs → domain/build/{levels,insert,seed,telemetry}; accelerate/reorder → domain compute"
    status: pending
  - id: P04.B4
    content: "P04.B4 Split baseline src/search.rs + errors.rs into domain-scoped modules"
    status: pending
  - id: P04.GATE
    content: "P04.GATE Exit: build/clustering/vector/parity suites + golden + just pc-full; signed rollback tag"
    status: pending
  - id: P05.B1
    content: "P05.B1 Curated root facade allowlist; MUST re-export the 8 typestate types SCA's adapter imports"
    status: pending
  - id: P05.B2
    content: "P05.B2 Downgrade non-facade modules to pub(crate); enable deny(unreachable_pub); dep-lint enforced"
    status: pending
  - id: P05.B3
    content: "P05.B3 Migrate examples/benches/tests + SCA's 2 deep-path imports onto the root facade"
    status: pending
  - id: P05.B4
    content: "P05.B4 Gate proof-only hooks behind internal-test-support; wire cargo-public-api ratchet into CI"
    status: pending
  - id: P05.GATE
    content: "P05.GATE Exit: cargo-public-api diff vs sealed contract; compile-fail privacy checks; full suite + just pc-full; signed rollback tag"
    status: pending
  - id: P06.B1
    content: "P06.B1 Delete migration shims, stale aliases, dual-path scaffolding"
    status: pending
  - id: P06.B2
    content: "P06.B2 Refresh architecture/plan/operator docs to the hexagonal module map"
    status: pending
  - id: P06.B3
    content: "P06.B3 File-budget enforcement under production posture; justify or split residual over-budget files"
    status: pending
  - id: P06.B4
    content: "P06.B4 Final proof + bench sanity + rollback-tag audit + cargo-machete + dep-lint full sweep"
    status: pending
  - id: P06.GATE
    content: "P06.GATE Exit: just pc-full + just proof + acceptance sweep; surface at measured contract; hexagon enforced"
    status: pending
  - id: LINEAR.RESTRUCTURE
    content: "LINEAR Re-scope 'API Surface Stabilization' → 'DFRR Kernel Hexagonal Reseal'; mirror an 'SCA Hexagonal Reseal'; re-do milestones/issues; issue-level blockers (SCA adapter-migration blocked-by dfrr P05); upload this doc"
    status: pending
  - id: RULES.PD
    content: "RULES Land staged progressive-disclosure ruleset (Tier-0 .md + rust-kernel-rules skill) on dev via APPLY.sh (additive; .mdc kept for Cursor)"
    status: pending
---

# DFRR Kernel Hexagonal Reseal

> **Status**: Proposed, review-first
> **Folds into**: re-scopes the Active `API Surface Stabilization (SCA + DFRR)` initiative → *
*`DFRR Kernel Hexagonal Reseal`** (dfrr-first), with a mirrored **`SCA Hexagonal Reseal`** initiative blocked at the
> shared boundary.
> **Date**: 2026-06-16
> **Execution mode**: Conductor/operator, stood up per-phase as risk demands (sequential P00–P03, fan-out P04+).

---

## Context — why this exists

Whole-`src/**` redesign of dfrr-kernel-rs into a **module-level hexagonal modular-monolith** (one crate), executed as a
staged roadmap. It folds into and hardens the user's own Active "API Surface Stabilization (SCA + DFRR)" initiative (
2026-06-10) — same seal→sift→split method, same fission order — re-scoped to capture the bigger topology axis. Three
audits (the 06-10 initiative, the 06-16 red-team, and two 06-16 architecture agents) converged: surface-shrink +
mega-file fission were always the *outcome*; the *cause* worth fixing is a flat, type-organized `src/` whose hexagonal
dependency directions are **already correct but implicit and unenforced**.

Architecture-agent verdict: the search core, graph, shadow-PQ, config, and PQ value types are **already pure**; the hot
path is **already 100% static dispatch**. The entire "untangling" reduces to **two cold-path IO port carvings** (
`ScratchAllocator`, `SnapshotStore`) plus moving the `VectorStore` trait up a layer. Everything else is reorganization +
enforcement. So this is a **low-risk, high-leverage** reseal — provided we lock the hot path against `dyn`, baseline
behavior before moving f32 code, and install enforcement so the clean directions can't rot.

---

## What this revision folds in (best-of-both)

| Existing initiative had                        | This reseal adds                                                                                                           |
|------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------|
| seal → sift → split + cargo-public-api ratchet | **Hexagonal layout as the fission target** (one pass, no double-churn)                                                     |
| "tests travel with code, same commit"          | **Differential-oracle dual-path** (dying `legacy_*` is the parity oracle)                                                  |
| Need/Have/MaybeField/Build kwargs builders     | **SearchOverlays struct + presets + `app/search_adapter`** (reuses `SearchPolicy::from_preset` + `execute_search_variant`) |
| mega-file census                               | **golden (exact) + bench (measured) two-tier baseline**; **signed rollback tags** (60-day)                                 |
| —                                              | **2 port carvings + sealed ports (trybuild) + inward-import semgrep lint**                                                 |
| —                                              | **pq → domain fold**; **distance/reorder = domain compute** (dissolves 2 violations)                                       |

---

## Hard Constraints

- **Hot path stays 100% static dispatch.** `VectorStore`/`UpperBound` are generic bounds (`<V: VectorStore + Sync>`,
  `Option<&PQBound>`), enum-wrapped at the boundary (`DfrrVectorRuntimeStoreRef` pattern). `DistanceBackend` stays a
  `#[cfg]` enum. **No `dyn` in the per-candidate loop.** The only `dyn` is the external `Arc<dyn VectorKernel>` driving
  boundary (correct, leave as-is).
- **Distance/accelerate + reorder are DOMAIN compute primitives** (pure, deterministic, compile-time backend), not
  driven adapters. The dep-lint forbids `domain → {persistence adapters, infra IO}` — **not** `domain → compute`.
- **Closure MUST re-export the 8 typestate types** SCA's adapter deep-imports (`SearchPlanBuilder`, `DfrrSearchPlan`,
  `QueryClusterSet/Unset`, `BeamWidthSet/Unset`, `ReadyToSearch`, `ReadyToRerank`) — or break SCA.
- **`Float32Vectors` keeps its `MmapBytes` fusion whole** in `adapters/vectors` (depends downward on `infra/mmap` —
  legal); the `unsafe` byte-reinterpret stays co-located with the mmap per the safety-boundary rule. Purify the *trait*,
  not the store.
- Inward-only deps enforced by a **semgrep rule pack** (cross-repo coherent) — wiring it into `.pre-commit-config.yaml`
  **requires explicit approval** (guardrail).
- A legacy/new dual path exists **only within a single file's extraction window**, serves as the differential oracle,
  deleted same commit.
- `just pc-full` green at every stage exit; `just proof` whenever typestate/ready-state/snapshot-restore/unsafe-adjacent
  logic moves.
- **No behavior claim without measurement** — gated on the in-crate golden (exact) + bench delta (measured), never
  inferred.

---

## Target Topology (the fission target)

Module-level hexagonal, single crate. Dependency rule: **inward-only** (`app → ports ← adapters`,
`app/adapters → domain`, `domain → ports`, `infra` leaf, `domain → compute` allowed).

```text
src/
  lib.rs                       # facade = driving port (DfrrKernel/VectorKernel) + config/builders + result/ID types
  domain/                      # PURE algorithm + pure compute — no persistence/IO
    types/ graph/ errors.rs
    distance/                  # ← compute primitive (accelerate #[cfg] backend lives here, NOT an adapter)
    reorder.rs                 # ← compute primitive (RCM, pure graph math)
    clustering/                # seed / assign / refine / preparation / cancel
    build/                     # levels / insert / seed / telemetry
    baseline_search/
    dfrr/
      search/ frontier/ rank/ pivots/ landmarks/ ub/ cone/ batch/
      pq/                      # ← FOLDED IN: codebook, shadow, report-value, config
    ports.rs                   # VectorStore (sealed, hot, generic) · UpperBound (sealed, hot) · ScratchAllocator (cold) · SnapshotStore (cold)
  adapters/
    vectors/                   # Quantized / Float32(+mmap fusion) / Segmented / Binary  (impl VectorStore)
    persistence/               # snapshot {manifest,persist,restore,validate} + PQ report persist (impl SnapshotStore)
    scratch/                   # mmap-backed ScratchAllocator (PQ k-means training buffer)
  infra/
    mmap.rs                    # the ONLY unsafe — memory-mapped file primitive
  app/
    facade.rs coordinator.rs ready_state.rs warm.rs search_adapter.rs index_state.rs
  config/                      # all config + typestate builders
  testkit/                     # gated by internal-test-support
```

**Why distance/reorder are domain, not adapters:** a driven adapter mediates an *external stateful system*. A pure,
deterministic, compile-time-selected math kernel (cosine/dot/sum_squares; RCM) is a compute primitive like `std::simd` —
keeping it in `domain` dissolves the would-be `domain→accelerate` violations with no facade, no `dyn`, no lint
exclusion.

---

## The two real violations → two cold port carvings

Only IO crosses the boundary wrongly today. Both fixes are cold-path (once per build), so `dyn` is acceptable:

| Violation                                                                             | Fix                                                                                                                                          | Home                                                  |
|---------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------|
| `pq/codebook.rs:80,504` → `crate::mmap::map_tempfile_rw` (1.23 GB k-means scratch)    | `ScratchAllocator` port (cold) — domain `train()` takes `&impl ScratchAllocator`; mmap impl injected                                         | port: `domain/ports.rs`; impl: `adapters/scratch`     |
| `pq/report.rs:115–147` → `std::fs::{create_dir_all,write,rename,read}` (atomic write) | Split: `PQReport` *value* → domain; the persist/load pair (atomic write-then-rename, moved as a UNIT) → behind `SnapshotStore`/`ReportStore` | port: `domain/ports.rs`; impl: `adapters/persistence` |

Determinism note: the PQ k-means seed-XOR partition independence (`pq_kmeans_perf.md`) is **unaffected** —
`ScratchAllocator` only hands back a buffer; it doesn't touch the math.

---

## Two enforcement guarantees (installed in P00)

1. **Sealed ports** (transplant SCA's `crates/ports/tests/lend_sealed_trybuild.rs`): seal `VectorStore` + `UpperBound`
   via sealed-supertrait so only crate-internal adapters implement them. dfrr already speaks this idiom (
   `dfrr/search.rs:1908 sealed_phase`). Add `tests/ui/` compile-fail cases (external impl → must fail) into the existing
   trybuild harness.
2. **Inward-import lint** (semgrep rule pack `.semgrep/dep-rule.yml`): `ERROR` on
   `domain/ → use crate::adapters|crate::infra` and `ports/ → use crate::adapters|crate::infra`. Bolt a second
   `--config` onto the existing semgrep hook. **Pre-commit wiring needs explicit approval.**

---

## Behavior Baseline (keystone — built before any cut)

- **Tier 1 — in-crate golden (exact, per-stage CI gate):** reuse existing determinism (`DEFAULT_LEVEL_SEED`,
  `compare_results` tie-break, serde on `DfrrSearchResult`/`DfrrSearchMetrics`, run-twice tests). Lift the duplicated
  12-vec + `generate_test_vectors` fixtures into `tests/testkit/corpus`; capture exact neighbor IDs + scores (tol
  1e-6) + full metrics across configs (default, max_iter=1, PQ-on, cone-on, landmark-on). Mostly guards against
  *accidental f32-reordering during moves*.
- **Tier 2 — bench-lab-rs macro (measured, stage-boundary gate, HARD):** fresh run with newest stable cartesian/sharding
  configs → recall@k floor + latency. Absorbs the existing "recall@k regression gate" issue. (Cross-repo; driven via the
  bench-operator path.)

> Both measured/exact, never commingled. Tier 1 = bit drift; Tier 2 = macro recall/latency.

---

## Stage Loop (differential oracle)

implement → migrate callers → keep `legacy_*` alias wired into the golden test running *in parallel* with the new path →
once parity holds (golden bit-stable + bench delta in tolerance) **delete the alias in the same commit** → stage gate (
`just pc-full` + `just proof` + golden + bench) → **signed rollback tag** `reseal/<phase>-green` (60-day) → report.

---

## Conductor / Operator

Team-build per phase: lead + **Opus reviewer** + **Opus implementer** (Sonnet-eligible P04–P06). **Sequential**
conductor for P00–P03 (tangled/serial extraction of the giant files); genuine bundle **fan-out for P04+** (separable).
Stand the machinery up as work becomes parallelizable. PRQ.B5 validates recursive-spawn depth before relying on it.

---

## Phases (risk-ordered; each lands pieces in hexagonal homes)

- **P00 — Topology Blueprint & Enforcement** *(new)*: skeleton + move-map (B1); extract+seal hot ports `VectorStore`/
  `UpperBound` (B2); carve cold IO ports `SnapshotStore`/`ScratchAllocator` + fix the 2 IO violations (B3); classify
  distance/reorder as domain-compute + author the semgrep dep-lint, propose pre-commit wiring (B4). *No logic change vs
  baseline.*
- **PRQ — Harness & Baselines**: golden (B0) + bench (B0B) + internal-test-support (B1) + testkit/.DS_Store (B2) + proof
  migration (B3) + cargo-public-api anchor (B4) + orchestration spike (B5).
- **P01 — Domain: Search core** (`search.rs` 4,895 prod / 7,426 total): program/plan/phases → runtime/state/metrics →
  candidate-eval/routing/finalize → **SearchOverlays + `app/search_adapter` + legacy oracle deletion** (kernel touches
  search ONCE; kills the double-migration).
- **P02 — Domain: Frontier / Rank / PQ-fold** (`frontier` 2,962 · `rank` 2,565 · `pq/*` · `ub`/`landmarks`/`pivots`):
  split frontier + rank; **fold pq → domain/dfrr/pq** + wire `ScratchAllocator`/`ReportStore`; typed routing
  sub-configs; ub stays concrete on hot path.
- **P03 — App + Adapters: Kernel / Snapshot / Config** (`kernel` 2,527 · `snapshot` 2,290 · `index_state` 1,239 ·
  `config`): kernel → `app/*`; snapshot → `adapters/persistence` behind `SnapshotStore`; config normalization;
  index-state → app.
- **P04 — Domain + Adapters: Build / Clustering / Vectors** (Sonnet-eligible) (`vectors` 2,098 · `clustering` 1,613 ·
  `build` 972 · `errors` 1,599 · baseline `search` 1,500): clustering split; **VectorStore trait → domain/ports, impls →
  adapters/vectors** (Float32↔mmap kept whole); build split + accelerate/reorder → domain-compute; baseline search +
  errors split.
- **P05 — Facade Closure & Boundary Seal** (a *consequence* of the sealed hexagon): root allowlist (re-export 8
  typestate types); `pub(crate)` + `deny(unreachable_pub)` + dep-lint enforced; migrate examples/benches/tests + SCA's 2
  deep imports; cargo-public-api ratchet in CI.
- **P06 — Cleanup & Acceptance**: shim/dead-code removal; docs; file-budget (production posture); final proof + bench +
  rollback-tag audit + cargo-machete + dep-lint sweep.

---

## Three riskiest seams (from the architecture audit)

1. **`Float32Vectors` ⇄ `MmapBytes` type fusion** (`vectors.rs:262`, `unsafe` reinterpret `:596`). Keep the store whole
   in `adapters/vectors`; let it depend downward on `infra/mmap`; move the *trait* up. Don't split `Owned`/`Mapped`
   across layers.
2. **`distance` free-fn coupling in the hot loop** (`dfrr/distance.rs`, `clustering.rs`, `build.rs:810`). Resolved by
   the domain-compute classification — but bench parity before/after the move (accelerate already has parity tests
   `accelerate.rs:368`).
3. **`pq/report` persist split** (atomic write-then-rename `:125→:129`). Move the persist/load pair as ONE unit behind
   `SnapshotStore`; domain keeps only the serializable value. Splitting write from rename silently breaks atomicity.

---

## Linear Decomposition (fold + split + sequence)

1. **Re-scope** the existing "API Surface Stabilization (SCA + DFRR)" → **"DFRR Kernel Hexagonal Reseal"** (dfrr-only):
   milestones = P00, PRQ, P01–P06; replace the single "Seal→sift→split execution" issue with the bundle sub-issues;
   absorb "recall@k gate" → PRQ.B0B and "Dead code & doc cleanup" → P06.
2. **Mirror** an **"SCA Hexagonal Reseal"** initiative (SCA `vector/lib.rs` fission, ports, adapter migration, relocated
   bench-lab M6–M9).
3. **Sequence dfrr-first** (SCA consumes dfrr's facade; pin `semantic-code-vector` stable during dfrr's reseal). *
   *Issue-level blockers** (Linear blocks are issue-level, not initiative/project): SCA's *"migrate adapter to sealed
   dfrr facade"* issue → **blocked by** dfrr's **P05** facade-closure issue. SCA's internal vector fission runs
   independently. The existing **"Cross-repo boundary state map — dfrr ↔ SCA"** issue = the shared contract both
   initiatives cross-check.
4. **Dependency-block colliding in-flight algorithm issues** (`[dfrr/frontier|rank|bq1|pq]`, cone wiring) that touch the
   fission files: land before the file's fission, or block behind it and re-target onto the new module layout.
5. **Upload this doc** into the initiative last, with the full parent/sub-issue tree + block edges.

---

## File-Budget Posture

800–900 soft / 1100 hard = **production posture** (defensive against arbitrary LoC growth). Context-dependent:
scaffolding/exploration may add freely; productionizing tightens. Hard-stop waiver bound to evidence (*"bench shows no
hot-path regression"*). Judge **prod LoC** (search.rs = 4,895 prod), not total.

---

## Rules Progressive-Disclosure (staged, ready to land)

Already built additively by a background agent: **Tier-0** `core_principles.md` + `master-index.md` router (always-on, ~
10 KB); **Tier-1** `rust-kernel-rules` skill (17 module bodies, ~77 KB, on-demand). `.mdc` originals **kept** (Cursor
still reads them). Land on `dev` via `APPLY.sh` (additive, non-clobbering).

---

## Validation Matrix

- **Always**: targeted nextest + in-crate golden bit-stability + `just pc-full`.
- **When touched**: `just proof` (typestate / ready-state / snapshot restore / unsafe-adjacent).
- **Stage boundary**: bench-lab macro delta (recall@k floor HARD + latency budget).
- **P00 + P05**: dep-lint dry-run / enforced; sealed-port trybuild; cargo-public-api diff.
- **Cleanup-heavy**: `cargo machete`.

---

## Acceptance Criteria

- Hexagon enforced: dep-lint green, ports sealed (trybuild), `deny(unreachable_pub)`, hot path still
  `<V: VectorStore>` / `Option<&PQBound>` / enum-backend (no new `dyn`).
- Golden bit-stability + bench delta green at every stage boundary; no behavior claim ungated.
- cargo-public-api diff = sealed ~25-symbol contract (+ honest test/bench accounting); 8 typestate types still reachable
  for SCA.
- No production file over the hard cap without an evidence-backed waiver; no surviving dual path past its file's
  extraction commit; signed rollback tags present.
- Existing initiative re-scoped (not duplicated); SCA mirror initiative blocked at the boundary; colliding feature
  issues have explicit block edges.

---

## Verification (end-to-end)

1. **Per stage**: nextest (touched seam) + golden JSON (exact IDs + metrics) + `just pc-full` (+ `just proof`); confirm
   `reseal/<phase>-green` tag.
2. **Per phase boundary**: bench-lab run vs PRQ.B0B — recall@k ≥ floor, latency ≤ budget.
3. **P00**: dep-lint dry-run clean; sealed-port trybuild green.
4. **P05 (closure)**: `cargo public-api --diff` vs sealed contract; `cargo-semver-checks`; compile-fail privacy UI
   tests; build SCA + bench-lab against the patched kernel to prove the 8 typestate re-exports + facade satisfy
   consumers.
5. **Final**: full suite + `just proof` + bench sanity + dep-lint full sweep + rollback-tag audit + `cargo machete`.

---

## Open Decision (gating P00.B4)

**Distance classification — confirm:** treat `distance`/`accelerate` + `reorder` as **domain compute primitives** (
recommended — dissolves 2 violations, no facade, no `dyn`, lint scoped to `domain↛persistence/infra-IO`). Alternative:
treat `accelerate` as a driven adapter requiring a domain-owned distance facade + a reviewed `paths: exclude` (heavier,
A's original framing). This choice gates whether the dep-lint runs clean on day one.
