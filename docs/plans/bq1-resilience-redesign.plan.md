# BQ1 Resilience Redesign Plan

> **Status**: Decision-complete redesign plan
> **Scope**: `dfrr-kernel-rs` BQ1 resilience under clustering-geometry changes, with deterministic bench gating before any SCA kernel-parity threading
> **Date**: 2026-03-25
> **Branch context**: follow-on to the March 2026 stride → kmeans++ transition and the March 25 benchmark collapse analysis

---

## Executive Summary

1. **The current BQ1 path is not just underperforming; it is collapsed.** Across successful recent sweeps, the `bq1_s2_t035..t095` range produces byte-identical recall, which means the threshold knob is not differentiating search behavior.
2. **The collapse is best explained by a geometry mismatch, not a simple bad constant.** The March 13-17 BQ1 tuning work was validated against stride-based clustering. After March 20, kmeans++ clustering introduced heterogeneous cluster distance distributions that broke the assumptions behind query-local adaptive alpha learning.
3. **This is not the same problem as the March 25 ready-state fingerprint bug.** The fingerprint drift in the bench prewarm helper was a separate integration bug and has already been isolated as a one-line graph-config contract mismatch. It should be treated as precondition cleanup, not as the BQ1 fix itself.
4. **The redesign should proceed in three tiers, but only two are mandatory in the first pass.**
   - Tier 1: build-time global CDF + per-cluster scale factors
   - Tier 2: query-time normalized percentile observations
   - Tier 3: optional cross-query EMA, gated and off for deterministic bench runs
5. **Retune-only is the wrong default response.** Re-running the March 13-17 parameter sweep against kmeans++ may recover some numbers, but it would preserve the same fragility to future clustering changes or corpus shifts.
6. **The immediate target is restored threshold differentiation, not feature expansion.** Before scoped-kernel filter parity or any new cluster-aware masking work lands in SCA, BQ1 must show non-collapsed threshold spread at 100K+ chunk scale.
7. **The exact-subset fallback already shipped in SCA buys time.** That means this repo can fix BQ1 in isolation, with no pressure to mix kernel-quality repair and search-scope threading into one branch.

---

## Evidence Summary

### Bench evidence

From the March 21-25 successful sweeps discussed in the bench analysis:

- March 22-23:
  - DFRR matched or beat HNSW on the then-current indexed reservoir and 3K prebuilt subsets
- March 24-25:
  - BQ1 threshold sweep collapsed
  - `bq1_s2_t035..t095` produced identical recall across the sweep
  - the largest successful indexed run still showed DFRR beating HNSW overall, which means the kernel is not broadly broken; the collapse is specific to the BQ1 adaptation path

### Timeline evidence

- March 12-17:
  - 10+ BQ1 A/B branches tuned against stride-based clustering
- March 20:
  - `experiment-kmeans-plus-plus` merged
- March 21-23:
  - bench still looked good on the earlier corpus mix
- March 24:
  - corpus composition shifted and recall regression appeared
- March 25:
  - collapse diagnosis confirmed, plus a separate prewarm fingerprint bug traced and fixed in the bench helper

### Structural evidence

The current BQ1 path:

- initializes `alpha` from a global ratio (`BQ1_ALPHA_RATIO`)
- samples the first 16 candidates
- reads percentile rank from per-cluster CDFs
- tries to learn one global alpha from those local observations
- requires “meaningful” alpha movement before quality lanes become active

That learning shape assumes cluster-local percentile observations are meaningfully comparable. Under kmeans++ they are not.

---

## Current-State Thesis

### What broke

The BQ1 path was tuned under an implicit stride-era assumption:

- clusters are roughly uniform
- cluster-local percentile ranks are roughly comparable
- a single global alpha can be learned from mixed-cluster samples

That assumption held well enough under stride and the earlier corpus mix. It does not hold robustly under kmeans++ when clusters become non-uniform in size and density.

### What did not break

- DFRR as a whole still beats HNSW at larger scale in successful runs
- non-BQ1 preset differentiation still appears at 100K+ chunk scale
- the fingerprint/prewarm bug was an adjacent issue and not the root cause of BQ1 threshold collapse

### Root architectural tension

`RankIndex` observes distances per cluster, but `record_bq1_percentile_observation` tries to learn one global cutoff from those local observations.

That is a dimensional mismatch:

- local observation surface
- global decision variable

Stride masked that mismatch. Kmeans++ exposed it.

---

## Design Decision

### Reject: Retune-only as the primary fix

Do **not** make the first pass “re-run the old March 13-17 sweep against kmeans++ and pick new constants.”

Why:

- it treats a structural mismatch as a parameter problem
- it remains fragile to future clustering changes
- it keeps BQ1 coupled to one observed corpus distribution

### Reject: Cross-query EMA as the first fix

Do **not** start with EMA.

Why:

- EMA introduces query-order dependence
- bench determinism is required right now
- EMA optimizes convergence speed, not observation comparability

### Choose: Tier 1 + Tier 2 first

Use a deterministic two-step redesign:

1. add a build-time global CDF + per-cluster scale factors
2. normalize per-cluster percentile observations before alpha learning

That keeps the current adaptive machinery but gives it comparable inputs.

### Optional later: Tier 3 EMA

Only after Tier 1 + Tier 2 restore threshold differentiation should the repo consider:

- cross-query alpha EMA
- warm-starting query-local alpha from the lagging EMA
- persistence/drift logic similar in spirit to the SCA calibration EMA

And even then:

- gate it behind config
- keep it off for bench mode

---

## Target Architecture

### Tier 1 — Build-time normalization surface

Add to `RankIndex`:

- `global_cdf`
- `cluster_scales`

Intended meaning:

- `global_cdf`: corpus-wide distance distribution for the built ready state
- `cluster_scales`: normalization factor that makes one cluster’s percentile observations comparable to another’s

Example derivation:

```text
cluster_scale(cluster_k) = median_distance(cluster_k) / median_distance(global)
```

This belongs in the build path because:

- it is derived from the current built cluster geometry
- it should be deterministic for a given ready state
- it should serialize alongside the existing rank/index metadata

### Tier 2 — Query-time normalized observation path

Current conceptual flow:

```text
raw_rank = cluster_cdf.percentile_rank(distance)
alpha <- learn_from(raw_rank)
```

Target flow:

```text
raw_rank = cluster_cdf.percentile_rank(distance)
normalized_rank = raw_rank * cluster_scale(cluster_k)
alpha <- learn_from(normalized_rank)
```

This preserves:

- query-local sampling
- adaptive alpha movement
- meaningful-alpha gating
- quality lanes

but removes the assumption that raw per-cluster percentile ranks are globally comparable.

### Tier 3 — Optional cross-query EMA

After Tier 1 + Tier 2 validate:

- add `alpha_ema`
- seed query-local alpha from EMA when warm
- continue to let per-query learning override it

This is an optimization tier, not part of the mandatory first pass.

---

## Implementation Plan

### Commit 1 — `feat(rank): add global CDF and cluster normalization factors`

Primary files:

- `src/dfrr/rank.rs`
- `src/snapshot.rs`
- relevant unit/integration tests

Changes:

- add `global_cdf` to the rank/index build output
- compute deterministic cluster normalization factors during build
- serialize the new rank metadata as part of ready-state persistence
- keep existing per-cluster CDF behavior intact

Tests:

- rank build emits deterministic global CDF for fixed data
- cluster scales are deterministic and serializable
- restore path roundtrips the new fields

### Commit 2 — `feat(bq1): normalize percentile observations before alpha learning`

Primary files:

- `src/dfrr/search.rs`
- `src/dfrr/rank.rs`
- BQ1-focused tests

Changes:

- plumb cluster scales into the BQ1 observation path
- normalize rank observations before alpha updates
- keep current alpha-learning loop otherwise unchanged
- keep current lane semantics otherwise unchanged

Tests:

- mixed-cluster observations no longer collapse to equivalent alpha movement under known synthetic heterogeneity
- meaningful-alpha gate still behaves deterministically
- no regression in unfiltered search correctness

### Bench Gate A — Threshold differentiation

After Commit 2:

- run the canonical sweep
- require non-collapsed `bq1_spread` / threshold differentiation at 100K+ chunks
- stop here and debug if the sweep is still collapsed

This gate is blocking.

### Commit 3 — `perf(bq1): add optional cross-query alpha EMA`

Primary files:

- `src/kernel.rs`
- `src/dfrr/search.rs`
- config/tests/docs as needed

Changes:

- add gated cross-query alpha EMA state
- seed query-local alpha from EMA when enabled and warm
- keep deterministic bench mode with EMA disabled
- document the determinism trade-off explicitly

Tests:

- EMA stays disabled in bench mode
- EMA warms predictably under repeated query streams
- no correctness regression when disabled

### Bench Gate B — EMA usefulness

Only required if Commit 3 lands:

- demonstrate faster convergence or better bursty-query behavior
- show deterministic bench results remain available with EMA disabled

---

## Why Not Build-Time Alpha

The tempting wrong move is:

- compute one build-time alpha and persist it as the answer

That would be too static.

Reason:

- useful alpha depends on the query neighborhood
- build-time distributions can help normalize observations
- build-time distributions cannot fully decide the query-time cutoff

So the sharp split is:

- build-time provides normalization scaffolding
- query-time still learns on live candidate observations

---

## Interaction With SCA Kernel Parity

This plan intentionally does **not** include:

- SCA adapter changes
- vector search-scope contract changes
- filter-derived cluster masks
- `FilteredExactSubset` replacement work

Those belong to the SCA/kernel parity follow-on plan in the sibling monolith.

This repo’s job in Phase 1 is simpler:

- make BQ1 robust enough that later scoped-search parity can be measured cleanly

The shipped exact-subset fallback in SCA is what allows this repo to stay isolated during the fix.

---

## Constraints

### Determinism

Bench-mode determinism remains a hard constraint.

Therefore:

- Tier 1 and Tier 2 must stay deterministic
- Tier 3 must be gated
- benchmark runs must have a deterministic-off path for EMA

### Proof lanes

The redesign must preserve the current proof-lane posture in [docs/proof-lanes.md](/Users/luizfrias/CursorAI/dfrr-kernel-rs/docs/proof-lanes.md):

- `trybuild`
- `miri`
- `loom`

Any new stateful cross-query machinery must be scoped so it does not erode the “search must not create build state” invariant.

### Scope boundary

This plan is a BQ1 resilience plan, not a DFRR product roadmap refresh.

So it should not opportunistically fold in:

- scope-mask search
- new clustering algorithms
- cone pruning
- PQ bounds work
- broader performance retuning

unless they are required to validate the Tier 1 + Tier 2 result.

---

## Acceptance Criteria

- BQ1 threshold sweep is no longer collapsed in the canonical high-scale bench lane
- the redesign remains deterministic without EMA enabled
- the fix explains the stride → kmeans++ fragility in terms of comparable observation surfaces, not just constants
- ready-state persistence remains compatible with the new rank metadata
- no new search-time build behavior is introduced

---

## Explicit Non-Goals

- do not solve SCA filter-scoped kernel parity here
- do not remove the shipped exact-subset fallback from SCA here
- do not default-enable cross-query EMA in the first deterministic fix pass
- do not treat the March 25 fingerprint bug as the main BQ1 redesign

---

## Immediate Next Move

The highest-ROI next implementation step in this repo is:

1. `feat(rank): add global CDF and cluster normalization factors`
2. `feat(bq1): normalize percentile observations before alpha learning`
3. rerun the canonical sweep and stop until the threshold spread differentiates

That is the blocking prerequisite for the later scoped-kernel parity pass in SCA.
