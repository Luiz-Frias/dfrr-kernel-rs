# DFRR Search Architecture Realignment Plan

> **Status**: Synthesized decision-complete redesign
> **Scope**: Unify the regular percentile-guided search path and the BQ1 augmentation path inside `dfrr-kernel-rs` while preserving SCA-facing kernel/config contracts
> **Date**: 2026-03-26
> **Branch context**: `feature/bq1-resilience-redesign`

---

## Executive Summary

1. **The current problem is architectural drift, not just recall drift.** The regular lane and the BQ1 lane have diverged in both strategy and implementation shape, so BQ1 is acting like a corrective fork instead of a narrow extension of the base search policy.
2. **The regular lane must become the canonical foundation again.** Before any further BQ1 probing, the shared non-BQ1 path must be brought back into parity with matched HNSW baselines so BQ1 becomes additive rather than recapture-oriented.
3. **Percentile-guided ranking should be restored as the canonical frontier surface.** The original DFRR v3 roadmap correctly treated percentile/rank surfaces as the resilience layer against data-mixture and clustering-distribution drift. Raw distance ranking should be demoted to a debug/experimental policy, not the default search core.
4. **BQ1 should become a policy overlay, not a sibling lane.** The only thing BQ1 should own is its literal threshold-learning and admission policy. Routing, rank surface selection, frontier shaping, pivot descent, and result finalization must stay shared with the regular path.
5. **The design should be explicitly decomposed into composable search primitives.** Query routing, rank-surface evaluation, frontier boundary derivation, candidate admission, and BQ1 threshold learning should be separate policy seams with narrow interfaces.
6. **Use typestate at the outer protocol and FSMs inside the runtime loop.** The builder/program assembly path should encode valid construction order at compile time, while the running search loop and ready-state coordinator should remain explicit runtime FSMs.
7. **Ownership and residency economics must be explicit.** `Arc`, cloning, and in-memory retention are allowed only when they earn their cost against borrowing, move semantics, or on-demand access. Shared immutability is preferred, but `Arc` is not “free” and must not churn in the hot loop.
8. **Configuration-driven variation must not imply hot-path dynamic dispatch.** Swappability should happen through config/env selection at construction time, then compile-time-specialized or enum-specialized executors should run the selected policy bundle without `dyn` in the hot path.
9. **Hexagonal boundaries remain hard requirements.** SCA-facing contracts such as `VectorKernel`, `DfrrKernelConfig`, `DfrrLoopConfig`, ready-state identity/fingerprint semantics, and snapshot entrypoints stay stable; the internal search architecture is free to change aggressively.
10. **No internal backward-compatibility debt should constrain this redesign.** If the refactor requires a ready-state persistence version bump or internal snapshot/schema change, that is acceptable. Compatibility with current internal DFRR artifacts is less important than ending the strategy/implementation drift.
11. **The target architecture is one search program with optional policies.** The regular presets (`s1..s5`) and BQ1 presets should be different policy bundles over the same search program, not different codepaths that happen to share some structs.
12. **Accelerate-backed BLAS should be treated as a first-class distance backend where it demonstrably helps the percentile core.** It already exists partially in the repo; the redesign should finish that integration instead of leaving scalar/build/search splits to drift independently.
13. **This redesign preserves the kmeans++ clustering and RCM locality pipeline.** The search refactor must not roll back the shift introduced by `4a42ffdcf783dd80551e0944b97568ed532f1eeb..7e12d799c19dc297f357eb40f5a017493d93676c`, and it must continue to build on:
    - k-means++ centroid seeding,
    - spherical Lloyd refinement,
    - optional balance constraint,
    - Reverse Cuthill-McKee reordering for locality.

---

## 1. Synthesis: What We Keep and What We Discard

### 1.1 Keep

- **The keyed runtime ready-state coordinator** in `kernel.rs` as the ownership model for warm/build/restore coalescing.
- **`RankIndex` as a build-time artifact** with persisted metadata and restore-time validation.
- **Query-routing centroids and cluster-aware search** as first-class, configurable concepts.
- **The existing typestate precedent** in `dfrr/search.rs` for staged search-plan assembly.
- **The algorithmic intent from `docs/DFRR_ALGO.context.md`**:
  - frontier reduction over strict global heap ordering,
  - pivotized and bucketed progression,
  - bounds/completeness as the primary structural win,
  - additive enhancements layered on a stable search kernel.
- **The current build-state pipeline shape in `kernel.rs`**:
  - graph build,
  - RCM reorder,
  - clustering,
  - rank-index build,
  as the correct preparation sequence for the search engine.
- **The post-`4a42ffdc..7e12d799` clustering design**:
  - k-means++ centroid selection,
  - spherical Lloyd refinement,
  - optional soft balance constraint,
  - precomputed centroid norms and geometry-aware assignment.
- **The current split between outer protocol safety and inner runtime orchestration**:
  - compile-time ordering where the protocol is fixed,
  - runtime FSMs where state is keyed, shared, or cancellation-aware.
- **The SCA-facing kernel/config surface**:
  - `VectorKernel`
  - `DfrrKernel`
  - `DfrrKernelConfig`
  - `DfrrLoopConfig`
  - `DfrrReadyStateConfigFingerprint`
  - ready-state persistence/restore entrypoints.
- **Determinism as a hard requirement** for fixed data, fixed config, fixed seed, and fixed collection generation.

### 1.2 Discard or Revise

- **Discard “static lane” as a synonym for “cluster 0 forever.”**
  The benchmark/product meaning of “regular lane” should be “BQ1 disabled,” not “query routing hardwired to cluster 0.”
- **Discard raw cosine distance as the canonical frontier rank surface.**
  The roadmap’s percentile-guided design should be the default DFRR search surface again.
- **Discard the current BQ1-specific creep into shared search state.**
  `SearchState` should not be a loose bag of optional BQ1 knobs for all search variants.
- **Discard monolithic `search.rs` ownership over every concern.**
  The current file mixes:
  - request validation,
  - query routing,
  - frontier shaping,
  - candidate evaluation,
  - BQ1 learning,
  - metrics,
  - finalization.
- **Discard config/preset naming that implies distinct architectural lanes.**
  The architecture should express:
  - one base search program,
  - optional overlays such as BQ1.
- **Discard any refactor that uses trait objects in hot loops just to achieve composability.**
  Config-selected composition is required; hot-swappable runtime polymorphism is not.
- **Discard casual `Arc` churn and clone-based ownership smoothing.**
  Shared immutable ownership is valuable at subsystem boundaries, but every additional atomic refcount op or heap-retained copy must justify itself against a borrow, move, or narrower owner.
- **Discard defaulting to in-memory residency when the access pattern does not earn it.**
  Residency should be policy-driven and benchmark-backed, especially once the regular percentile core is stable again.
- **Discard any “fix” that restores old recall by reverting kmeans++ or RCM.**
  Those are not search-regression scapegoats; they are part of the intended modern build pipeline and must stay in scope as preserved prerequisites.

---

## 2. Current-State Thesis

### 2.1 Strategy Drift

The current regular path and the BQ1 path no longer represent “same engine, optional enhancement.”

Instead:

- the regular path is effectively a raw-distance search program with cluster-conditioned bucket shaping,
- the benchmark canonical spec still routes every regular preset with `query_strategy: static`,
- the persisted ready-state materialized by the current canonical regular lane stores:

```json
{
  "queryStrategy": {
    "StaticCluster": {
      "cluster_id": 0
    }
  }
}
```

- BQ1 then applies additional percentile-normalized learning inside a path that is already misaligned beneath it.

That is the wrong layering.

### 2.2 Implementation Drift

The branch diff is narrow:

- `src/dfrr/rank.rs`
- `src/dfrr/search.rs`
- `src/snapshot.rs`

The regular-lane regression therefore points to drift inside the shared search architecture, not to an unrelated graph-build rewrite.

The present search core has these characteristics:

- query cluster resolved once for the whole query,
- one cluster CDF reused for bucket boundary derivation,
- frontier ordering currently based on raw distance,
- BQ1 updates grafted into the candidate evaluation path,
- config-driven mode distinctions represented largely as optional fields inside one mutable state blob.

That shape is too entangled to keep evolving safely.

### 2.3 Architectural Fault Line

The actual fault line is:

- **routing policy**
vs
- **rank surface**
vs
- **candidate admission policy**
vs
- **BQ1 threshold learning**

Those are conceptually different axes, but the current implementation lets them bleed into each other.

The redesign should make them explicit and compose them intentionally.

### 2.4 Scope Boundary

This refactor is **primarily scoped to search architecture**:

- query routing,
- rank surface selection,
- frontier shaping,
- candidate admission,
- BQ1 policy composition,
- search-program construction and execution.

It is **not** a redesign of the build pipeline fundamentals.

Specifically, it should preserve:

- HNSW graph build,
- Reverse Cuthill-McKee reorder,
- k-means++ clustering,
- spherical Lloyd refinement,
- balance-constrained cluster redistribution,
- rank-index construction from clustered assignments.

Allowed build-state changes are narrow and in service of the search redesign:

- clearer metadata persistence,
- more explicit routing/rank prerequisites,
- shared distance backend cleanup,
- benchmark/probe hooks,
- any version bump needed to persist the refactored search metadata.

---

## 3. Sharpened Target Architecture

### 3.1 One Search Program, Multiple Policy Bundles

The canonical structure should become:

```text
validated query input
  -> query routing policy
  -> rank surface binding
  -> frontier boundary policy
  -> candidate admission policy
  -> optional BQ1 policy
  -> level execution FSM
  -> finalization
```

The regular path and the BQ1 path both use the same program.

Only the policy bundle changes.

### 3.2 Policy Families

#### Query Routing Policy

Responsibility:

- map query vector to cluster context.

Examples:

- `FixedCluster`
- `NearestCentroid`
- `NearestCentroidMultiProbe`

Non-goal:

- this policy must not imply anything about BQ1 or frontier ordering.

#### Rank Surface Policy

Responsibility:

- convert `(cluster_context, raw_distance)` into the canonical frontier order key.

Target default:

- `ClusterPercentile`

Allowed secondary/debug policy:

- `RawDistance`

Future extension point:

- `UpperBoundRefinedPercentile`

#### Frontier Boundary Policy

Responsibility:

- derive bucket boundaries and refine them as the search progresses.

Examples:

- `FixedPercentileBands`
- `AdaptivePercentileBands`

Non-goal:

- must not mutate BQ1 thresholds or query-routing state.

#### Candidate Admission Policy

Responsibility:

- decide whether a candidate is:
  - sampled,
  - admitted,
  - skipped,
  - lane-tagged.

Base policy:

- `AdmitAll`

Overlay-capable policy:

- `Bq1Thresholded`

#### BQ1 Policy

Responsibility:

- only BQ1-specific learning:
  - sampling window,
  - percentile-good-candidate observation,
  - threshold tightening,
  - alpha movement.

Non-goal:

- must not own routing, frontier ordering, pivot strategy, or result finalization.

### 3.3 Product Modes

The architecture should normalize to two product modes:

1. **Base Percentile Search**
   - percentile-guided frontier
   - shared routing policy
   - no BQ1 threshold learning

2. **Base Percentile Search + BQ1**
   - identical base search program
   - identical routing policy family
   - identical percentile rank surface
   - BQ1 policy enabled

That is the additive model.

### 3.3A Two-Lane Fork Model

The intended fork is **critical path vs deferred/background path**, not “regular path vs BQ1 path.”

At the architectural level, the query program should execute as:

```text
shared percentile-guided search core
  -> critical-path lane
  -> deferred/background lane
```

Where:

- the **critical-path lane** owns work that must complete before the query result can be returned,
- the **deferred/background lane** owns work that can run in parallel, be compressed into the longest-running task, and fan-in later for:
  - metrics,
  - optional BQ1 learning artifacts,
  - report generation,
  - cache warming,
  - deferred precomputation,
  - lower-priority enrichments.

This means the architecture explicitly supports:

- fan-out at a bounded handoff point,
- shorter background tasks being folded under the duration of the longest critical-path task,
- fan-in after the user-visible result when that work is non-blocking.

The product-mode distinction still remains:

- base percentile search,
- base percentile search + BQ1 overlay,

but that is a **policy distinction**, not the primary fork model.

### 3.4 Typestate Outside, FSM Inside

#### Outer Typestate Builder

Use typestate to make invalid construction order unrepresentable:

```text
InputUnchecked
  -> InputValidated
  -> QueryPrepared
  -> RouteResolved
  -> RankSurfaceBound
  -> FrontierPolicyBound
  -> OptionalBq1Bound
  -> SearchReady
```

This belongs in a dedicated builder/program assembly layer.

#### Inner Runtime FSM

Use runtime FSMs inside the running search program:

```text
Bootstrap
UpperLevels
BaseLevel
OptionalBq1Sampling
OptionalBq1Enforced
Finalize
```

And inside kernel readiness:

```text
Absent
Restoring
Building
Ready
Failed
Cancelled
```

That respects the repo rule: typestate outside, keyed FSM inside.

### 3.5 Factory Shape

Configuration-driven modularity should happen through a factory that resolves one policy bundle once:

```text
DfrrLoopConfig + ClusteringConfig
  -> SearchVariantFactory
  -> SearchPolicyBundle
  -> concrete SearchProgramBuilder<...>
```

The factory may use:

- enums,
- match-based specialization,
- sealed constructors,

but should not introduce `dyn Trait` into the hot path.

### 3.6 Actor Opportunity

The right actor seam is not inside the inner search loop.

The right actor seams are:

- ready-state materialization,
- benchmark prewarm/materialization coordination,
- possibly report/telemetry aggregation.

The search loop itself should remain synchronous, bounded, and explicit.

### 3.6A Ownership and Residency Policy

The redesign should encode an explicit ownership/residency policy:

- **Borrow first** in hot-path query execution.
- **Own once** at subsystem construction boundaries.
- **Share immutably with `Arc` only at cross-owner boundaries**:
  - ready-state objects,
  - immutable policy bundles,
  - shared cold-path metadata.
- **Do not use `Arc` as a generic lifetime escape hatch.**
- **Do not clone to shorten borrows** unless the clone is measurably cheaper than the borrow complexity and is documented as such in the design.
- **Keep hot vectors/graph/rank handles borrowed where possible.**
- **Use on-demand disk access only when the memory budget or access pattern justifies it** and only outside the core parity-restoration step unless benchmarks show clear wins.

There is one explicit exception class:

- **branch-boundary ownership snapshots for deferred/background work**.

That means:

- if the hot path can hand off an immutable snapshot or owned copy to a lower-priority async/background branch,
- and that handoff shortens end-to-end wall-clock time by overlapping work,
- then the clone/owned transfer is allowed,
- but only at the branch boundary and only when the copied surface is bounded and justified.

Preferred order of choices at that fork:

1. borrow into the critical path,
2. share immutable state via `Arc` if the background branch only needs read-only access and the retained lifetime is justified,
3. clone or materialize an owned snapshot only when:
   - background work mutates/transforms/compresses it,
   - isolation is required,
   - or borrowing/`Arc` retention would hold hot-path ownership hostage longer than the copy costs.

The plan should treat these as design-time constraints, not as post-hoc documentation chores.

### 3.7 Hexagonal Boundary Alignment

This redesign must align to SCA contracts as hard requirements:

- DFRR remains a kernel behind the existing `VectorKernel` boundary.
- Config still resolves through the existing schema/factory path.
- Persistence stays identity/fingerprint-bound.
- No SCA caller should need to know whether:
  - rank surface is percentile,
  - BQ1 is enabled,
  - routing is nearest-centroid or fixed-cluster.

Those are kernel-internal strategy selections.

---

## 4. Opportunity Inventory by Pattern

### 4.1 Builder Pattern Opportunity

Extract:

- `SearchProgramBuilder`
- `SearchPolicyBundleBuilder`
- `Bq1PolicyBuilder`

Why it matters:

- required construction order becomes compile-time enforced,
- search variants stop mutating a half-initialized `SearchState`,
- validation and binding happen once, before hot execution begins.

### 4.2 Typestate Opportunity

Apply typestate to:

- input validation,
- query preparation,
- route resolution,
- rank-surface binding,
- final search program readiness.

Why it matters:

- no “forgot to resolve cluster before using CDF handle,”
- no “built BQ1 policy without binary vectors,”
- no runtime-invalid combinations hidden behind `Option`.

### 4.3 FSM Opportunity

Extract explicit FSMs for:

- per-query execution phase,
- BQ1 sampling/enforcement phase,
- ready-state lifecycle.

Why it matters:

- makes cancellation, retries, and observability explicit,
- gives a single place to encode legal transitions,
- avoids boolean-field drift.

### 4.4 Strategy Pattern Opportunity

Split the current monolith into strategies for:

- routing,
- rank surface,
- boundary derivation,
- candidate admission,
- BQ1 learning.

Why it matters:

- regular and BQ1 modes differ only where they should,
- later work such as PQ upper bounds becomes a new rank-surface or bound strategy,
- benchmark presets become policy bundles over a stable engine.

### 4.5 Factory Pattern Opportunity

Introduce:

- `SearchVariantFactory`
- `RankSurfaceFactory`
- `RoutingPolicyFactory`
- `Bq1PolicyFactory`

Why it matters:

- configuration/env controls remain the modularity mechanism,
- hot-path specialization remains static after construction,
- SCA-side APIs remain unchanged.

### 4.6 Actor Pattern Opportunity

Refactor current keyed ready-state logic into named coordinator pieces:

- `ReadyStateRegistry`
- `ReadyStateCoordinator`
- `ReadyStateFactory`

Why it matters:

- makes ownership and concurrency easier to reason about,
- keeps warm/restore/build semantics composable,
- preserves the “FSM inside” rule without smearing lock/condvar logic across unrelated responsibilities.

### 4.6A Ownership Pattern Opportunity

Introduce explicit ownership classes:

- `BorrowedHotPathContext`
- `OwnedSearchProgram`
- `SharedReadyState`
- `SharedPolicyBundle`
- `DeferredWorkSnapshot`

Why it matters:

- makes `Arc` placement intentional,
- gives tests a way to assert no accidental heap/reference-count growth in the hot path,
- aligns with the repo rule that invalid ownership choices should be treated as design bugs, not borrow-checker inconveniences.

### 4.6C Fan-Out / Fan-In Opportunity

Introduce explicit deferred-work orchestration primitives:

- `CriticalPathTask`
- `DeferredTask`
- `DeferredWorkSnapshot`
- `FanOutPlan`
- `FanInCollector`

Why it matters:

- makes the branch boundary explicit instead of ad hoc,
- allows bounded parallelism where shorter tasks are hidden under longer tasks,
- keeps background work from infecting the critical-path ownership model,
- creates a place to enforce:
  - payload caps,
  - allowed clone surfaces,
  - cancellation semantics,
  - result-collection timing.

### 4.6B Residency Pattern Opportunity

Introduce explicit residency choices for heavy artifacts:

- `Resident`
- `Mapped`
- `DemandLoaded`

with policy selection driven by config and benchmark gates.

Why it matters:

- makes “memory vs disk” a first-class design choice,
- prevents hidden ad hoc storage decisions from leaking into search logic,
- creates a seam for future DiskANN/tiered-storage work without infecting the regular parity-restoration step.

### 4.7 Modularization Opportunity

Split `src/dfrr/search.rs` into:

```text
src/dfrr/search/
  mod.rs
  config.rs
  context.rs
  builder.rs
  program.rs
  phases.rs
  routing.rs
  rank_surface.rs
  frontier_policy.rs
  admission.rs
  bq1.rs
  finalize.rs
  metrics.rs
```

Why it matters:

- each module gets one clear responsibility,
- tests can target the correct seam,
- later policies do not force edits across one giant file.

### 4.8 Architectural Opportunity

Re-anchor DFRR on:

- **shared percentile-guided core**
- **optional BQ1 overlay**
- **stable kernel boundary**

This is the architecture-level drift correction, not just a cleanup.

---

## 5. Non-Negotiable Decisions

### D1. BQ1 extends the base search program; it is not its own lane

Chosen:

- one canonical search engine,
- BQ1 as optional policy bundle overlay.

Rejected:

- separate BQ1 execution lane,
- separate BQ1-specific frontier program,
- BQ1-specific routing semantics.

### D2. Percentile/rank is the canonical frontier surface

Chosen:

- `ClusterPercentile` as the default rank surface,
- raw distance retained only as optional/debug policy.

Rejected:

- raw cosine distance as the default DFRR frontier order key.

### D3. Query routing is orthogonal to BQ1 enablement

Chosen:

- benchmark/product “regular vs BQ1” means:
  - BQ1 disabled vs enabled,
  - not fixed-cluster vs BQ1.

Rejected:

- overloading “static” to mean both:
  - fixed-cluster routing,
  - non-BQ1 lane.

### D4. Kmeans++ clustering and RCM reordering remain preserved prerequisites

Chosen:

- preserve the current build ordering:
  - graph build
  - RCM reorder
  - clustering
  - rank-index build
- preserve the current clustering family:
  - k-means++ initialization,
  - Lloyd refinement,
  - optional balance constraint.

Rejected:

- reverting to stride clustering as the architectural fix,
- removing RCM to simplify the search refactor,
- broad build-pipeline rollback in order to recover recall.

### D5. Config/env selection is factory-time, not hot-path dynamic dispatch

Chosen:

- config selects the policy bundle once,
- concrete executor runs the selected bundle.

Rejected:

- `dyn Trait` strategy objects inside the hot search loop.

### D6. `Arc` is boundary-scoped, not hot-loop ambient

Chosen:

- `Arc` only for shared immutable ownership across independently-owned subsystems,
- borrowed references throughout the hot query loop whenever feasible,
- clone/`Arc::clone` only when the cost is justified by concurrency or lifetime requirements.

Rejected:

- `Arc` as a universal ownership solution,
- `Arc`/clone churn in candidate evaluation or frontier operations,
- “document later” memory-cost reasoning.

### D7. Branch-boundary snapshotting is allowed only to compress wall-clock time

Chosen:

- allow owned snapshots or shared immutable handles to cross from the critical path into deferred/background work,
- require that every such handoff justify:
  - why the work is not critical-path,
  - why the chosen ownership mode (`borrow`, `Arc`, owned clone) is correct,
  - why the copy/retention cost is amortized by overlapped execution.

Rejected:

- copying hot-path state into background tasks by default,
- using async/background branching as an excuse for broad clone-based design,
- hidden task spawning without an explicit fan-out/fan-in ownership contract.

### D8. Typestate is for outer construction; FSM is for runtime orchestration

Chosen:

- compile-time staged builders,
- runtime explicit FSMs.

Rejected:

- deep typestate through keyed shared runtime caches,
- boolean-driven runtime state machines.

### D9. Residency choices must earn themselves against memory and latency budgets

Chosen:

- resident in-memory storage when repeated access materially benefits the percentile core,
- mapped or demand-loaded access when memory pressure dominates and access locality justifies it,
- explicit policy seams and benchmark gates for every residency decision.

Rejected:

- defaulting to resident copies because they are simpler,
- defaulting to disk access because it sounds architecturally pure,
- hidden clone/cache layers without a measured justification.

### D10. SCA-facing contracts are preserved; DFRR internals are free to break

Chosen:

- preserve kernel/config/snapshot entry contracts,
- allow internal schema/version bumps as needed.

Rejected:

- carrying internal compatibility debt just to preserve the current DFRR ready-state shape.

### D11. Internal persistence versioning is allowed and expected

Chosen:

- if the refactor changes the meaning of persisted rank/search metadata, bump the internal DFRR state version and rebuild.

Rejected:

- pretending the old internal snapshot shape is still authoritative.

---

## 6. Incremental Implementation Plan

### Commit 1

`refactor(search): introduce shared search vocabulary and split policy seams`

Scope:

- extract core data types from `search.rs`:
  - query context
  - cluster route
  - rank observation
  - frontier admission decision
  - BQ1 learning state
- create dedicated modules for:
  - routing
  - rank surface
  - BQ1 policy
  - metrics

Tests:

- compile-only module wiring
- existing search tests still pass with behavior unchanged

### Commit 1A

`docs(search): codify scope boundary around preserved build pipeline prerequisites`

Scope:

- document that this redesign preserves:
  - k-means++ clustering,
  - Lloyd refinement,
  - balance constraint support,
  - RCM reorder,
  - current build-state sequencing,
- link the rationale back to the `4a42ffdc..7e12d799` clustering diff and the current `kernel.rs` build sequence.

Tests:

- documentation and plan coherence review only.

### Commit 2

`refactor(search): add typestate search-program builder and runtime phase fsm`

Scope:

- replace ad hoc builder state with explicit typestate stages
- extract runtime search phases into an explicit FSM
- keep runtime behavior unchanged for now

Tests:

- unit tests for legal builder transitions
- compile-fail / `trybuild` tests for illegal construction sequences
- search regression tests unchanged

### Commit 3

`refactor(rank): restore percentile rank surface as canonical frontier ordering`

Scope:

- make percentile/rank the default `RankSurfacePolicy`
- demote raw distance to an opt-in diagnostic policy
- ensure bucket boundary derivation and frontier ordering use the same canonical surface

Tests:

- parity tests for percentile rank ordering
- deterministic cluster/rank serialization tests
- integration tests showing rank surface stability across restore

### Commit 4

`refactor(search): unify regular and bq1 execution on one shared percentile core`

Scope:

- regular path uses:
  - shared routing
  - shared percentile rank surface
  - shared frontier program
  - BQ1 disabled
- BQ1 path uses the exact same program with BQ1 policy enabled
- remove BQ1-specific bleed-through from generic state where possible

Tests:

- regular-mode search tests
- BQ1-mode search tests
- proof that regular and BQ1 share the same route/rank/frontier pipeline up to the BQ1 decision seam

### Commit 5

`refactor(kernel): extract ready-state coordinator and search variant factory`

Scope:

- isolate keyed ready-state coordination into dedicated coordinator/registry pieces
- add search variant factory resolving config/env into a concrete policy bundle
- keep `VectorKernel` and `DfrrKernelConfig` stable

Tests:

- ready-state coalescing/retry/cancellation regression tests
- factory tests for config-to-policy-bundle mapping

### Commit 6

`refactor(memory): codify arc-clone-residency policy and remove ownership drift from the search core`

Scope:

- introduce explicit ownership/residency vocabulary and module boundaries,
- move shared immutable state behind `Arc` only where cross-owner boundaries require it,
- remove or justify clones inside the search core,
- make hot-path contexts borrow-heavy by construction,
- add comments/tests for every intentional retained copy or resident cache in the search program.

Tests:

- targeted clone/ownership regression tests where practical,
- deterministic behavior unchanged,
- microbench or allocation-count checks for critical construction paths where feasible.

### Commit 7

`refactor(concurrency): introduce explicit critical-path vs deferred-work fork orchestration`

Scope:

- add explicit fan-out/fan-in structures for deferred work,
- define approved branch-boundary snapshot surfaces,
- ensure background work can overlap the critical path without broadening hot-path ownership,
- make deferred tasks bounded, cancellable, and observable.

Tests:

- fan-out/fan-in determinism tests,
- cancellation and bounded-concurrency tests,
- regression tests proving critical-path outputs do not depend on deferred-work completion unless explicitly configured.

### Commit 8

`refactor(distance): unify scalar and accelerate-backed distance backends under one policy seam`

Scope:

- promote the existing `accelerate.rs` support into an explicit distance backend seam,
- remove drift between:
  - search distance path,
  - DFRR distance path,
  - graph build distance path,
- keep scalar fallback behavior-equivalent,
- ensure backend selection is construction-time or once-per-process, never repeated in the hot loop.

Tests:

- scalar vs Accelerate parity tests,
- deterministic backend-selection tests,
- integration coverage for macOS + fallback paths.

### Commit 9

`perf(build-search): extend accelerate blas integration where it earns cost against the percentile core`

Scope:

- evaluate and integrate Accelerate-backed dot/norm usage into:
  - graph build distance computation,
  - shared distance helpers,
  - any remaining scalar-only hot path that materially affects regular-lane parity,
- explicitly reject any BLAS integration that adds copies or scratch materialization without measurable return.

Tests:

- build/search correctness parity,
- benchmark evidence for the chosen integration points,
- no-regression guard for scalar fallback.

### Commit 10

`refactor(snapshot): version ready-state persistence for refactored search metadata`

Scope:

- version or reshape internal DFRR ready-state metadata if needed
- persist only the metadata required by the refactored shared core plus optional BQ1 policy state
- ensure restore path reconstructs the same policy bundle deterministically

Tests:

- ready-state roundtrip tests
- config-fingerprint identity tests
- rebuild-on-version-mismatch tests

### Commit 11

`test(bench): add regular-lane parity gate and additive-bq1 gate`

Scope:

- add explicit gate:
  - regular `s1..s5` must reach matched-HNSW parity before BQ1 is evaluated
- add explicit gate:
  - BQ1 must improve or intentionally trade on top of the regular lane, not compensate for a weaker base lane

Tests:

- benchmark harness checks
- artifact/report generation updates

### Commit 12

`docs(dfrr): document unified search architecture and policy composition`

Scope:

- update DFRR architecture docs
- explain:
  - shared percentile-guided core
  - optional BQ1 overlay
  - typestate outside / FSM inside
  - config-selected policy bundles

Tests:

- doc examples compile where applicable

### Commit 13

`docs(dfrr): add ownership-residency decision record and accelerate backend rationale`

Scope:

- document:
  - why `Arc` exists where it does,
  - why clones remain where they do,
  - why artifacts are resident, mapped, or demand-loaded,
  - where Accelerate BLAS is used and where it is intentionally not used,
- add a short design record tying the implementation to:
  - `docs/DFRR_ALGO.context.md`
  - the percentile-guided core
  - the additive BQ1 model.

Tests:

- documentation/example checks where applicable.

---

## 7. Validation and Cutover

### 7.1 Required Wins

The redesign is successful only if it demonstrates:

- regular presets (`s1..s5`) reach or exceed matched-HNSW recall before BQ1 is considered,
- BQ1 becomes additive:
  - improves recall,
  - reduces expansions,
  - or yields an intentional recall/latency trade,
  but does not merely restore what the base lane lost,
- routing, rank-surface, and frontier policies no longer diverge between regular and BQ1 modes,
- restore/build roundtrips preserve the selected policy bundle deterministically,
- invalid search-program construction sequences fail at compile time,
- runtime phase transitions remain explicit and observable.

### 7.2 Required Test Classes

- unit tests for:
  - routing policies
  - rank surfaces
  - BQ1 policy logic
  - frontier boundary derivation
- compile-fail tests for typestate builder misuse
- integration tests for:
  - regular search
  - BQ1-augmented search
  - ready-state roundtrip
  - warm/restore/build coordinator behavior
- benchmark gates for:
  - regular-lane HNSW parity
  - additive BQ1 behavior
- deterministic snapshot/persistence tests for fixed data.

---

## 8. Final Recommendation

The right open-surgery refactor is:

- **restore percentile-guided search as the canonical DFRR foundation,**
- **stop treating BQ1 as its own architectural lane,**
- **extract the search engine into composable policies,**
- **use typestate to guarantee valid assembly order,**
- **use runtime FSMs where ownership is keyed and shared,**
- **preserve SCA contracts while allowing internal DFRR breakage where needed.**

That gives you what you asked for:

- loose coupling,
- config-selected modularity,
- compile-time safety where it actually helps,
- one base engine with additive extensions,
- and a design that is aligned with both the DFRR roadmap intent and the SCA repo’s architectural rules.
