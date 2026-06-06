# Optimistic Query Routing Architecture Redesign Plan

> **Status**: Open redesign plan
> **Scope**: Align Phase 05 DFRR routing with percentile-native search semantics, transport-smoothed calibration, statistical priority gating, and evidence-gated default promotion
> **Date**: 2026-04-02
> **Branch context**: `open/optimistic-query-routing-architecture-plan`

> **Default-promotion rule**
> Percentile-rank routing does not become the repo default because it is aesthetically cleaner.
> It earns default status only if it demonstrates:
> 1. recall parity or better against the current raw-distance path and vanilla HNSW, and
> 2. fewer expansions per query than the raw-distance DFRR baseline on the same workloads.

---

## Executive Summary

1. **The current DFRR loop has the right outer shape, but the wrong canonical routing surface.**
   The kernel already has bucketed frontier management, pivot descent, visited-bitset traversal, and deterministic result shaping. The mismatch is that the default frontier surface still resolves to raw distance, while the roadmap and `docs/DFRR_ALGO.context.md` point toward a percentile-native routing model.
2. **Quantile normalization alone is too brittle to be the final calibration surface.**
   Plain percentile remapping amplifies local distribution noise and can increase work compared to raw distance. The redesign upgrades calibration from scalar or direct-quantile remapping to a transport-smoothed surface rooted in Wasserstein-1 and regularized by Sinkhorn-style smoothing or CDF/KDE witness comparisons.
3. **Completeness must remain a correctness claim, not a heuristic score.**
   Distribution-aware routing can decide what to bring forward, but it should not itself certify that a region is done. DFRR completeness must stay tied to `best_true` and a sound thresholding rule, while statistical routing and BQ1-derived evidence remain prioritization tools.
4. **Priority selection should become an explicit gate, not a hidden side effect of ordering.**
   `pull_small` should eventually be driven by a statistical gate over bucket state:
   `score = f(min_rank, variance, live_count, recent_win_rate, filter_pass_rate, alpha_lane_rate)`.
   This is the closest DFRR analog to gated attention: deciding what deserves compute before paying full search cost.
5. **Binary quantization should become an optimistic witness layer, not a fake proof layer.**
   BQ1 can contribute a Bloom-filter-like signal that says “there is likely good membership in this region,” but it must not be mistaken for exact completeness. It should boost or suppress routing priority, tighten sampling policy, and feed evidence gates without being allowed to terminate search on its own.
6. **The codebase-native DFRR extension depends on getting this layer right first.**
   `docs/DFRR_ALGO—CODEBASE-NATIVE.context.md` assumes a stable frontier semantics that can absorb structural priors, graph-aware routing, and module-level completeness. That future remains unstable if Phase 05 keeps raw distance as the default operational surface.

## Research Refresh — 2026-04-14

### Why this section exists

This plan needs enough context to survive a cold restart. The next calibration
steps should not depend on implicit memory from prior sessions.

### Formula anchors

#### Wasserstein-1 in 1D

For one-dimensional distributions, the transport object behind the routing
surface is:

```text
W1(F, G) = ∫ |F(x) - G(x)| dx
```

and equivalently in quantile form:

```text
W1(F, G) = ∫_0^1 |F^{-1}(u) - G^{-1}(u)| du
```

This is why the current `QuantileTransportTable` design is mathematically
reasonable as the first deterministic calibration checkpoint.

#### Sinkhorn-regularized OT

The next calibration engine beyond direct OT table lookup is the entropically
regularized transport objective:

```text
OT_ε(μ, ν) = min_{π ∈ Π(μ, ν)} <C, π> + ε KL(π || μ ⊗ ν)
```

Repo interpretation:

- `μ`: query-conditioned cluster-local distance distribution
- `ν`: comparison/global reference distribution
- `C`: transport cost over quantile support points
- `ε`: regularization / smoothing strength

#### Sinkhorn divergence

For a debiased comparison score rather than a strict transport map:

```text
S_ε(μ, ν) = OT_ε(μ, ν) - 1/2 OT_ε(μ, μ) - 1/2 OT_ε(ν, ν)
```

This is the better candidate for routing surprise / witness scoring than for
the canonical percentile lookup itself.

#### Energy distance

For the KDE/CDF witness branch, the relevant statistic is:

```text
D_E^2(X, Y) = 2 E ||X - Y|| - E ||X - X'|| - E ||Y - Y'||
```

Operationally:

- smooth the query-conditioned distribution
- smooth the prior/reference distribution
- compare them as smoothed CDFs or KDEs
- use the residual mismatch as a routing witness

### Research references

- Cuturi, *Sinkhorn Distances: Lightspeed Computation of Optimal Transport* (NeurIPS 2013)
  https://papers.neurips.cc/paper/4927-sinkhorn-distances-lightspeed-computation-of-optimal-transport.pdf
- Feydy et al., *Interpolating between Optimal Transport and MMD using Sinkhorn Divergences* (PMLR/AISTATS 2019)
  https://arxiv.org/abs/1810.08278
- Goldfeld et al., *Gaussian-Smoothed Optimal Transport: Metric Structure and Statistical Efficiency* (PMLR/AISTATS 2020)
  https://proceedings.mlr.press/v108/goldfeld20a.html
- Székely and Rizzo, *Energy distance*
  https://pages.stat.wisc.edu/~wahba/stat860public/pdf4/Energy/JSPI5102.pdf
- BED-LLM expected-information-gain action-selection framing
  https://openreview.net/pdf/c6e48ae1898c8635ccf1b764378ec52323f44b25.pdf

### Current checkpoint interpretation

Current implementation checkpoints in the repo are:

- `RawDistance`
- `ClusterPercentile + TransportNormalized`
- `ClusterPercentile + TransportSmoothed`
- `ClusterPercentile + OptimisticTransport`
- `PullPolicy::StatisticalGate`
- BQ1 witness attribution into routing

Benchmark interpretation so far:

- `TransportNormalized`: better recall, too much work / too much latency
- `TransportSmoothed`: lower latency, recall cratered
- `OptimisticTransport`: expected to interpolate between those regimes

This means the architecture is responsive and likely tuneable. The most likely
instability is in gate activation / weighting, not in the existence of the
transport family itself.

### Why full iterative Sinkhorn was not implemented first

The current smoothed transport table is a checkpoint:

- deterministic
- snapshot-stable
- cheap to rebuild and restore
- benchmarkable without introducing a numerically sensitive iterative solver

Full iterative Sinkhorn remains the next calibration engine once the routing
architecture itself is proven worth deepening.

---

## 1. Context — Why This Redesign Exists

### 1.1 Current mismatch

Today the repo has:

- a real `BucketedFrontier`
- a real DFRR loop
- a real `IndexState` hard-cutover path
- transport-style cluster normalization machinery in the rank layer

But it does **not** yet have:

- percentile-native routing as the operational default
- a principled answer to the “quantile normalization amplifies noise” problem
- a correctness-preserving split between calibration, priority gating, and completeness
- evidence strong enough to justify making percentile routing the default in SCA

### 1.2 What the algorithm docs require

`docs/DFRR_ALGO.context.md` establishes four durable constraints:

1. DFRR is a bucketed frontier algorithm, not a heap algorithm.
2. Search remains deterministic.
3. Completeness is meaningful only when tied to a sound best-distance threshold.
4. Reduced work must be demonstrated, not assumed.

`docs/DFRR_ALGO—CODEBASE-NATIVE.context.md` then extends this with:

1. richer pivot selection,
2. graph-aware priors,
3. structured completeness at the module or hypothesis level,
4. stronger agent-facing ranking stability requirements.

That extension is only safe if the base frontier surface is stable, calibrated, and evidence-backed.

### 1.3 Root problem statement

The current design tension is:

- raw distance is stable and often cheaper,
- percentile rank is more architecture-aligned across heterogeneous clusters,
- but naive percentile normalization can amplify noise and cause more work.

The redesign therefore separates the problem into three layers:

1. `calibration`: how heterogeneous cluster-local distance distributions are made comparable
2. `priority gating`: how the frontier decides which bucket or stream deserves compute next
3. `completeness`: what search claim is strong enough to stop or prune without lying

---

## 2. Architecture — Calibration, Gating, Completeness

### 2.1 Calibration surface

The calibration layer becomes:

```text
calibration: Wasserstein-1
                   |
                   *----- Sinkhorn-regularized OT ----|
                   |                                  *---- compare two smoothed KDEs
                   |                                  *---- compare two smoothed CDFs ---- energy distance
                   |
                   *----- Sinkhorn divergence   ----|
                                                      *---- compare two smoothed KDEs
                                                      *---- compare two smoothed CDFs ---- energy distance
```

### 2.2 Interpretation

#### Base object: Wasserstein-1

Use Wasserstein-1 as the conceptual anchor for mapping cluster-local exact-distance distributions onto a global comparison surface.

Why:

- in 1D, this is the correct “distance between distributions” object for CDF-based transport
- it is compatible with the existing `QuantileTransportTable` approach
- it gives a principled language for cross-cluster comparability

#### Regularized branch: Sinkhorn-regularized OT

Use this when the transport map should stay close to the observed distribution but avoid staircase artifacts from sparse or noisy empirical CDFs.

Why:

- direct quantile transport can overreact to local bumps
- entropy-regularized transport gives a smoother and more stable calibration map
- suitable when cluster-local empirical distributions are thin or jagged

#### Divergence branch: Sinkhorn divergence

Use this as a debiased comparison score between calibrated distributions when pure OT distance is too rigid or too noisy for routing.

Why:

- gives a symmetric, smoother comparison surface
- better candidate for prioritization than for strict normalization
- can drive residual-style “how surprising is this bucket” scoring

#### Witness layer: smoothed KDE/CDF comparison + energy distance

This is the exact home for the “two soundwaves meet and cancel except where forces are unequal” intuition.

Operationally:

- smooth the observed query-conditioned candidate distribution
- smooth the cluster prior distribution
- compare them either as KDEs or as smoothed CDFs
- measure residual mismatch with energy distance or a closely related witness score

That residual becomes a routing signal:

- low residual: the bucket behaves as expected
- high positive residual: this region is behaving unusually well for the query and should be pulled forward
- high negative residual: this region is likely over-ranked by naive transport and should be deprioritized

### 2.3 Priority gating

Priority gating becomes an explicit statistical gate:

```text
score = f(
  min_rank,
  variance,
  live_count,
  recent_win_rate,
  filter_pass_rate,
  alpha_lane_rate
)
```

#### Signal meanings

- `min_rank`: best visible candidate on the active calibrated surface
- `variance`: uncertainty within the bucket or stream
- `live_count`: remaining candidate mass
- `recent_win_rate`: how often recent pulls from this bucket improved `best_true` or the top-k threshold
- `filter_pass_rate`: survival rate under active metadata or structural filters
- `alpha_lane_rate`: BQ1-derived “likely-good-membership” rate among recently evaluated candidates

#### Design intent

- low `min_rank` alone is not enough
- high variance plus repeated recent wins is often more valuable than a cosmetically low rank
- this lets DFRR spend compute where the frontier is both promising and informative

This is intentionally analogous to gated attention:

- the gate does not compute the final answer
- it decides which region deserves exact compute at all

### 2.4 BQ1 as optimistic completeness witness

Binary quantization should not certify completeness.

It should provide:

- a cheap optimism signal that likely-good candidates exist in this region
- a pressure signal that the region is probably exhausted of alpha-grade candidates
- a probabilistic witness that can tighten or relax routing attention

Analogy:

- Bloom filters say “there is likely membership here”
- BQ1 should say “there is likely high-quality membership here”

This enables:

- alpha-lane routing boosts,
- suppression of obviously barren buckets,
- approximate “work-worth-doing” guidance,
- no unsound early stop.

### 2.5 Completeness contract

Completeness remains a correctness-level statement:

- a bucket or region can be marked complete only when the current search state says it cannot improve the exact top-k threshold represented by `best_true` and the active admission threshold
- calibration and BQ1 witnesses may influence routing order
- they may not, by themselves, declare a region exhausted

Phase interpretation:

- Phase 05: rank-surface completeness approximation tied to exact search threshold
- Phase 09+: UB-backed region completeness tied to explicit upper bounds

---

## 3. Design Decisions

### Decision 1: Separate calibration from completeness

**Choose**
- transport-smoothed calibration for ordering and routing

**Reject**
- using calibrated rank alone as a proof that a region is done

**Why**
- routing can be approximate
- completeness must remain sound

### Decision 2: Keep raw distance as a baseline mode until evidence is strong

**Choose**
- retain raw-distance DFRR as a baseline/debug mode during validation

**Reject**
- immediate default flip to percentile-native mode

**Why**
- the percentile path must earn the default via recall and expansion evidence

### Decision 3: Make priority selection explicit

**Choose**
- a bucket-level statistical gate over routing state

**Reject**
- pretending that k-way rank merge is already the final routing policy

**Why**
- the frontier needs an explicit compute-allocation mechanism
- this is the correct home for variance, filter behavior, and BQ1 witness rates

### Decision 4: Treat BQ1 as probabilistic witness, not proof

**Choose**
- BQ1-informed optimism and suppression

**Reject**
- BQ1-driven hard completeness or hard stop claims

**Why**
- preserves correctness
- still extracts value from binary quantization

### Decision 5: Evidence gates decide default promotion

**Choose**
- promote percentile-native routing only after benchmark-backed parity and work reduction

**Reject**
- docs-first or architecture-first default changes without evidence

**Why**
- the repo needs one canonical search contract
- that contract must be earned, not asserted

---

## 3.1 Cold-Start Reconstruction Workflow

When returning to this work from a cold session, rebuild context in this order.

### Step 1: Read the architecture context

1. `docs/DFRR_ALGO.context.md`
2. `docs/DFRR_ALGO—CODEBASE-NATIVE.context.md`
3. this plan file

### Step 2: Map the current contract surface with `rscope`

Use these commands first:

```text
rscope map src/dfrr depth=2
rscope blast_radius frontier_rank file=src/dfrr/search.rs depth=3 both
rscope blast_radius pull_small_statistical file=src/dfrr/frontier.rs depth=3 both
rscope blast_radius record_bq1_percentile_observation file=src/dfrr/search.rs depth=3 both
rscope blast_radius normalize file=src/dfrr/rank.rs depth=2 both
```

Then inspect the hot seams:

```text
rscope callers normalized_percentile_rank file=src/dfrr/rank.rs depth=2
rscope calls frontier_rank file=src/dfrr/search.rs depth=2
rscope impact frontier_quality_from_bq1 file=src/dfrr/search.rs depth=2
rscope impact record_win file=src/dfrr/frontier.rs depth=2
```

### Step 3: Verify the implementation with direct reads

Read:

- `src/dfrr/rank.rs`
  - transport tables
  - smoothed transport lookup
  - witness residual
- `src/dfrr/search.rs`
  - `SearchRankContext`
  - `GlobalRoutingStats`
  - `expand_level`
  - BQ1 witness helpers
- `src/dfrr/frontier.rs`
  - `PullPolicy`
  - `BucketStats`
  - `pull_small_statistical`
- `src/kernel.rs`
  - `build_extra_metrics`

### Step 4: Reconfirm benchmark surfaces

Control:

- `experiments/specs/canonical-bq1-lab-sweep.yaml`

Treatments:

- `transport-normalized-query-routing.yaml`
- `transport-smoothed-query-routing.yaml`
- `optimistic-query-routing.yaml`

### Step 5: Preserve branch separation

Keep these concerns separated:

- `feature/optimistic-query-routing`
  - calibration family
  - statistical gate
  - BQ1 witness
- true bidirectional scheduler
  - separate experimental branch

Do not conflate the routing architecture branch with scheduler-policy experiments.

---

## 4. New Tracking Structure

### 4.1 Linear milestone

Create a new milestone under the `dfrr-kernel-rs` project:

- `Optimistic Query Routing Architecture`

### 4.2 Parent issue

Create a parent issue in `dfrr-kernel-rs`:

- `[dfrr/routing] Optimistic Query Routing Architecture`

Issue rules:

- blocked by `FOR-13`
- blocks all downstream implementation issues in this redesign

### 4.3 Downstream issue set

Create downstream issues under the new milestone:

1. `[dfrr/rank] Transport-smoothed calibration surface for percentile-native routing`
2. `[dfrr/frontier] Statistical priority gate for bucket pull scheduling`
3. `[dfrr/bq1] Probabilistic completeness witness from binary quantization`
4. `[dfrr/bench] Evidence gates for default percentile-route promotion`

These are deliberately ordered:

```text
FOR-13
  -> parent: Optimistic Query Routing Architecture
      -> transport-smoothed calibration
      -> statistical priority gate
      -> BQ1 probabilistic witness
      -> evidence-gated default promotion
```

---

## 5. Implementation Plan

### 5.1 Calibration work

#### Goal

Replace direct percentile normalization as the only rank-alignment mechanism with a transport-smoothed calibration surface.

#### Kernel changes

- extend `RankIndex` normalization machinery to support:
  - raw transport lookup
  - smoothed transport lookup
  - divergence/witness comparison hooks
- add a calibration policy surface:
  - `RawDistance`
  - `ClusterPercentile`
  - `TransportSmoothedPercentile`
  - optional witness-scored experimental modes
- keep the public API explicit about which mode is active

#### Search changes

- route all percentile-native comparisons through the calibration policy
- make the calibrated rank surface available to:
  - frontier insertion,
  - threshold comparisons,
  - metrics,
  - benchmark traces

Default within the percentile-family modes:

- `TransportNormalized`

Repo-wide baseline until evidence gates pass:

- `RawDistance`

#### Current checkpoint

Current implemented calibration checkpoints are:

- `RawDistance`
- `ClusterPercentile + TransportNormalized`
- `ClusterPercentile + TransportSmoothed`
- `ClusterPercentile + OptimisticTransport`

Interpretation:

- `TransportNormalized`: stronger recall, often too much work / latency
- `TransportSmoothed`: lower latency, can over-prune and crater recall
- `OptimisticTransport`: intended to interpolate between those regimes

#### Next calibration play

The next calibration implementation steps are:

1. direct OT table lookup (already in place)
2. deterministic Gaussian-smoothed transport (already in place)
3. iterative Sinkhorn-regularized transport
4. Sinkhorn divergence witness score
5. energy-distance comparison over smoothed KDE/CDF residuals

Recommended order:

- first: iterative Sinkhorn-regularized transport surface
- then: Sinkhorn divergence as a routing witness/surprise score
- then: energy-distance residuals as comparison / ablation

Reason:

- improve the transport surface before deepening the witness layer
- benchmark each increment separately so calibration and gating are not conflated

### 5.2 Statistical gate work

#### Goal

Turn bucket pull selection into an explicit routing policy rather than a passive rank merge.

#### Kernel changes

- add per-bucket statistics:
  - min rank
  - running variance
  - recent win count
  - recent pull count
  - filter pass count
  - alpha-lane count
- add a gate policy that computes bucket score from those statistics
- preserve the current rank-merge behavior as fallback/baseline mode

#### Metrics

- record gate scores in trace/debug metrics
- record whether the winning bucket was selected by:
  - rank-only baseline
  - gated policy

#### Current gate shape

The gate should use the hybrid attribution split:

- Global query-level:
  - `global_filter_pass_rate`
  - `global_witness_rate`
  - `global_recent_win_rate`
  - `global_alpha_rate`

- Source bucket:
  - `recent_win_rate`
  - `filter_checks`
  - `filter_passes`
  - `witness_total`
  - `witness_positive`

- Destination bucket:
  - `min_rank`
  - `variance`
  - `live_count`
  - `alpha_lane_rate`

Warm-up / activation rule:

- collect evidence first
- keep `RankMerge` active until evidence is sufficient
- only then activate the statistical gate

### 5.3 BQ1 witness work

#### Goal

Use binary quantization to signal likely-good membership and likely-exhausted regions without overclaiming correctness.

#### Kernel changes

- surface alpha-lane rate and recent BQ1 witness quality at the frontier layer
- add an optimism witness score and a suppression witness score
- allow the gate to incorporate those scores when choosing pulls

#### Guardrails

- no hard stop from BQ1 witness alone
- no hard completeness from BQ1 witness alone
- exact search threshold remains authoritative

#### Richer adaptive-alpha policy

Current implementation has:

- `routing_stable_alpha`
- `routing_high_info_alpha`

That is only the first checkpoint. The sharper follow-on policies should be:

1. **Witness-residual driven alpha**
   - small residual -> stable alpha
   - large `|witness_residual|` -> higher alpha
2. **Improvement-delta driven alpha**
   - large `best_true` tightening -> higher alpha
3. **Variance-aware alpha**
   - under-sampled high variance -> cap alpha
   - well-sampled high variance -> allow higher alpha
4. **Prior-contradiction alpha**
   - if local bucket evidence strongly contradicts the global prior, temporarily raise alpha
5. **Combined override**

```text
alpha_effective =
  stable_alpha
  + g(
      |witness_residual|,
      threshold_improvement_delta,
      bucket_variance,
      evidence_count,
      prior_contradiction
    )
```

bounded into `[stable_alpha, high_info_alpha]`

Concrete first implementation target:

```text
let surprise_term =
  clamp01(abs(witness_residual) / witness_residual_scale);

let improvement_term =
  clamp01(threshold_improvement_delta / threshold_improvement_scale);

let variance_term =
  clamp01(bucket_variance / variance_scale);

let evidence_term =
  min(
    1,
    min(
      bucket_filter_checks / min_bucket_filter_checks,
      min(
        bucket_witness_total / min_bucket_witness_samples,
        bucket_total_pulls / min_bucket_pull_samples
      )
    )
  );

let contradiction_term =
  clamp01(abs(local_signal - global_prior_signal) / contradiction_scale);

let override_strength =
  evidence_term * (
    w_residual * surprise_term
    + w_improvement * improvement_term
    + w_variance * variance_term
    + w_contradiction * contradiction_term
  ).clamp(0, 1);

alpha_effective =
  stable_alpha
  + override_strength * (high_info_alpha - stable_alpha);
```

Recommended initial defaults:

- `w_residual = 0.40`
- `w_improvement = 0.30`
- `w_variance = 0.15`
- `w_contradiction = 0.15`

Recommended initial scales:

- `witness_residual_scale = 0.10`
- `threshold_improvement_scale = 0.05`
- `variance_scale = 0.02`
- `contradiction_scale = 0.20`

Interpretation:

- witness residual is the strongest direct measure of calibration surprise
- threshold improvement grounds adaptation in actual search progress
- variance matters, but only after evidence exists
- contradiction against the global prior prevents global averages from
  suppressing genuinely novel buckets

This is the intended next tuning direction once the warm-up gate is benchmarked.

#### Patch sequence after the next benchmark pass

1. `feat(routing): add witness-residual adaptive alpha override`
2. `feat(routing): add threshold-improvement adaptive alpha override`
3. `feat(routing): add prior-contradiction adaptive alpha override`
4. `feat(routing): combine adaptive alpha overrides behind explicit weights`
5. `test(routing): benchmark adaptive alpha variants against stabilized gate`

### 5.4 Evidence gate work

#### Goal

Define what percentile-native routing must prove before it can replace the raw-distance default.

#### Benchmark matrix

Compare:

1. vanilla HNSW baseline
2. DFRR raw-distance routing
3. DFRR percentile routing
4. DFRR transport-smoothed routing
5. gated variants where applicable

Across:

- tiny deterministic fixtures
- multi-cluster heterogeneous fixtures
- filtered workloads
- larger bench workloads that expose expansion blowups

#### Promotion gates

Percentile-native default promotion requires:

- recall parity or better vs raw-distance DFRR and HNSW
- lower or equal expansions/query vs raw-distance DFRR
- deterministic results and deterministic expansion counts
- no regression in filter-scoped search

---

## 6. Commit Plan

### Commit 1

`docs(routing): add optimistic query routing redesign plan and tracking structure`

#### Scope

- add repo-local redesign plan
- define milestone, parent issue, downstream issue structure
- document promotion gates and calibration split

#### Files

- `.cursor/plans/optimistic-query-routing-architecture.plan.md`

### Commit 2

`feat(rank): add transport-smoothed calibration policy surface`

#### Scope

- add calibration policy enum and smoothed transport hooks
- thread calibration mode through the rank surface path
- preserve existing raw-distance and direct-percentile modes

#### Files

- `src/dfrr/rank.rs`
- `src/dfrr/search.rs`
- `src/lib.rs`

#### Tests

- deterministic transport smoothing on fixed heterogeneous distributions
- smoothed calibration remains stable across snapshot roundtrip
- calibration surface selection is explicit and deterministic

### Commit 3

`feat(frontier): add statistical priority gate over bucket routing`

#### Scope

- introduce per-bucket routing statistics
- add gated score computation
- preserve current rank-merge path as baseline mode

#### Files

- `src/dfrr/frontier.rs`
- `src/dfrr/search.rs`

#### Tests

- gate scoring is deterministic for fixed traces
- fallback baseline path remains unchanged when gate disabled
- pull scheduling can differ from pure min-rank ordering when evidence supports it

### Commit 4

`feat(bq1): add probabilistic witness signals for frontier optimism and suppression`

#### Scope

- expose BQ1 witness signals to the frontier gate
- add alpha-lane and witness-rate tracking
- forbid witness-only completeness claims

#### Files

- `src/dfrr/search.rs`
- `src/dfrr/frontier.rs`

#### Tests

- witness signals influence priority only when enabled
- witness path never changes exact completeness semantics
- filtered and unfiltered paths remain deterministic

### Commit 5

`test(bench): add evidence gates for percentile-native default promotion`

#### Scope

- add A/B benchmark and integration harnesses
- compare raw-distance, percentile, and transport-smoothed modes
- record recall and expansions/query evidence

#### Files

- `tests/p05_e2e_dfrr_vs_hnsw.rs`
- `tests/p06_bridge_from_phase05.rs`
- bench or integration harness files as needed

#### Tests

- multi-cluster recall parity
- expansion reduction vs raw-distance DFRR
- filter-path stability

### Commit 6

`refactor(config): promote percentile-native routing only after evidence gate passes`

#### Scope

- flip default frontier rank surface only if evidence gate is accepted
- update SCA-facing config defaults in lockstep
- preserve raw-distance mode as explicit diagnostic policy

#### Files

- `src/dfrr/search.rs`
- sibling SCA config wiring in follow-on repo work

#### Tests

- default config reflects the approved canonical surface
- explicit raw-distance override still works

### Commit 7

`docs(routing): publish calibration, gating, and completeness contract`

#### Scope

- create a durable DFRR architecture doc for this redesign
- document calibration vs priority vs completeness
- record evidence required for default promotion

#### Files

- `docs/dfrr-hnsw.md`
- `docs/DFRR_ALGO.context.md`
- optional follow-on doc links from SCA docs

#### Tests

- doc-only

---

## 7. Validation Strategy

### 7.1 Correctness

- deterministic ranking for repeated runs
- no regressions in baseline exact-distance search behavior
- no witness-only termination behavior

### 7.2 Routing quality

- gated scheduling must not reduce recall below target parity thresholds
- witness-driven gating must improve or hold expansions/query

### 7.3 Default promotion evidence

The default flip is allowed only when:

- percentile-native or transport-smoothed mode meets recall parity against raw-distance DFRR and HNSW
- percentile-native or transport-smoothed mode reduces expansions/query relative to raw-distance DFRR
- the result is reproducible on fixed fixtures and broader bench workloads

#### Benchmark order

Use this order for future evidence collection:

1. `canonical-bq1-lab-sweep.yaml`
2. `transport-normalized-query-routing.yaml`
3. `transport-smoothed-query-routing.yaml`
4. `optimistic-query-routing.yaml`

Across at least:

- `N=10K`
- `N=25K`
- `N=100K`

Interpretation rule:

- `10K` is useful for spotting overhead and unstable gate behavior
- `25K` and `100K` are required before making claims about amortization, scaling,
  or default-promotion readiness

### 7.4 Cross-repo parity

SCA must consume the same canonical surface once default promotion is approved.

Until then:

- raw-distance remains an explicit baseline
- percentile-native modes remain evidence-gated

---

## 8. Deliverables

1. repo-local redesign plan in `.cursor/plans`
2. Linear milestone + parent issue + downstream issue chain
3. Linear document in `dfrr-kernel-rs` project based on this plan
4. project updates for:
   - `dfrr-kernel-rs`
   - `semantic-code-agents-rs`

The intended end state is not just “a more elegant rank surface.”
It is a routing architecture where:

- calibration is principled,
- priority allocation is explicit,
- binary quantization contributes real optimism signals,
- completeness remains trustworthy,
- and the default path is chosen by measured evidence rather than design preference.
