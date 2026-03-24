# DFRR Build Parity Redesign Plan

> **Status**: Decision-complete redesign plan
> **Scope**: `dfrr-kernel-rs` parity refactor to align kernel lifecycle, ready-state publication, and search behavior with the generation-first SCA architecture
> **Date**: 2026-03-24
> **Branch context**: `refactor/dfrr-build-parity-redesign-plan`

> **Benchmark dedupe rule**
> Prewarm must dedupe by ready-state fingerprint, not blindly build once per sweep config.
> In `canonical-bq1-sweep`, identical `graph_config + clustering` should collapse to one DFRR ready-state build, while the 12 `loop_config` variants reuse that state at query time.

---

## Executive Summary

1. **The current DFRR kernel still allows lazy heavyweight work on search open.** That is the wrong contract now that SCA has moved to `stage -> seal -> warm -> publish -> search`.
2. **`ensure_ready()` is still carrying two roles at once:** restore/build orchestration and search-time availability. Those must be split.
3. **Search should not build, and benchmarked search should not rely on opportunistic restore.** It should consume explicitly prewarmed ready state for a specific published generation plus DFRR config fingerprint.
4. **Benchmark Phase 4 must gain an explicit prewarm stage per DFRR ready-state fingerprint.** If a config is not prewarmed, search must fail fast with a typed “ready state missing” error rather than spending minutes building under the loader.
5. **Config identity must become first-class.** DFRR ready state must be keyed by:
   - collection identity
   - base-generation fingerprint
   - DFRR config fingerprint
6. **The sibling repos should converge on one architectural rule:** all graph construction happens post-index build, pre-search, and published ready state is restore-only at search time.
7. **Keep the repo-preferred split:** typestate/staged guarantees outside, keyed runtime FSM inside.
8. **Cancellation and proof lanes remain blocking design constraints.** The redesign must preserve cancellation-aware wait behavior and extend loom/trybuild/miri proof lanes where the new state machine needs it.
9. **Do not paper over the timeout with a larger timeout.** `vector:loader_timeout` is a symptom of the wrong contract, not the thing to optimize.
10. **The end state is explicit and enforceable:** if DFRR is active and the required ready state is absent, SCA search should error or warn immediately with an actionable missing-ready-state message.

---

## 1. Synthesis: What We Keep and What We Discard

### 1.1 Keep

- keyed runtime FSM and coalesced readiness inside [src/kernel.rs](/Users/luizfrias/CursorAI/dfrr-kernel-rs/src/kernel.rs)
- restore/build split as a conceptual model
- identity-bound persisted state via [src/snapshot.rs](/Users/luizfrias/CursorAI/dfrr-kernel-rs/src/snapshot.rs)
- proof lanes in [docs/proof-lanes.md](/Users/luizfrias/CursorAI/dfrr-kernel-rs/docs/proof-lanes.md)
- compile-time search-plan / hot-path borrowing patterns already present in DFRR internals

### 1.2 Discard or Revise

- discard “search may lazily warm/build if state is missing”
- discard fallback binding behavior that silently turns a search into a build
- discard the idea that one default snapshot dir is enough for all DFRR configs
- discard treating `loader_timeout` as just a timeout tuning problem
- revise `set_snapshot_dir()` semantics so it is not the whole readiness contract

### 1.3 Core Thesis

The remaining architectural mismatch is:

- SCA now treats publish-time warm/build as the correct lane,
- but DFRR still permits restore-or-build behavior during search open.

That mismatch is what Phase 4 exposed:

- [src/kernel.rs](/Users/luizfrias/CursorAI/dfrr-kernel-rs/src/kernel.rs) still allows `ensure_ready()` to build from live `VectorIndex` data,
- SCA search loader times out after 5 minutes in [crates/adapters/src/vectordb_local.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/adapters/src/vectordb_local.rs#L4117) because the search-open path is still too heavy.

---

## 2. Current-State Findings

### 2.1 Current DFRR Kernel Contract

The current kernel in [src/kernel.rs](/Users/luizfrias/CursorAI/dfrr-kernel-rs/src/kernel.rs):

- keeps entries keyed by collection/state identity,
- keeps warm bindings per `VectorIndexStateKey`,
- restores from snapshot when possible,
- but still falls back to building from the live `VectorIndex` on search calls.

That is visible in:

- `ensure_ready()` choosing `binding_for_search()` then `ensure_ready_for(...)`
- `binding_for_search()` falling back to `fallback_binding(...)`
- `fallback_binding(...)` deriving a live binding even without an explicit warm path
- `build_ready_state(...)` building from the active `VectorIndex`

### 2.2 Why This Is Now Wrong

That contract made sense when local indexing still relied on live online mutation. It no longer matches the SCA control plane:

```text
scan/split/embed
  -> stage exact rows
  -> seal generation
  -> warm/build kernel-ready state
  -> publish generation
  -> search opens published state
```

If DFRR can still build during search:

- loader latency becomes unbounded,
- search behavior depends on hidden first-open work,
- per-config benchmark sweeps rebuild lazily,
- loader timeouts become structural rather than incidental.

### 2.3 Concrete Symptom

Observed Phase 4 failure:

- `sca search batch error: unexpected non-retriable vector:loader_timeout: collection loader load timed out`

That is consistent with SCA’s loader timeout in [crates/adapters/src/vectordb_local.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/adapters/src/vectordb_local.rs#L4196) being hit while DFRR readiness was still doing heavyweight work.

### 2.4 Current Persistence Gap

Today, persisted state identity in DFRR does not fully encode “ready for this exact DFRR runtime config variant in this sweep.”

What is missing conceptually:

- a stable DFRR config fingerprint
- a namespaced ready-state directory per config fingerprint
- an explicit “missing ready-state for config” failure mode

Without that, one of two bad things happens:

- search rebuilds implicitly,
- or the wrong ready state can be treated as “close enough.”

---

## 3. Target Architecture

### 3.1 New Lifecycle

```text
SCA publish path
  -> exact base generation sealed
  -> DFRR prewarm requested for config fingerprint(s)
  -> DFRR builds/restores ready state under config-specific namespace
  -> DFRR marks state ready
  -> SCA activates generation

Search path
  -> resolve published generation + requested DFRR config fingerprint
  -> require explicit warmed binding / ready state
  -> search
  -> fail fast if ready state missing
```

### 3.2 Core Rule

**DFRR search never builds.**

Search may:

- resolve a binding,
- restore persisted state,
- validate identity,
- run queries.

Search may not:

- cluster,
- build graph,
- reorder graph,
- build rank index,
- persist refreshed state.

### 3.3 Ready-State Identity

DFRR ready state must be keyed by:

- collection identity
- base-generation fingerprint / state fingerprint
- node count
- dimension
- DFRR config fingerprint

That config fingerprint should cover everything that changes ready-state semantics, including at least:

- graph build config
- clustering config
- query strategy family where it changes persisted structures
- any quantization / binary-vector build assumptions

### 3.4 Directory Contract

Target DFRR layout under the SCA generation:

```text
generations/<gen>/kernels/dfrr/
  manifest.json
  configs/
    <config-fingerprint>/
      graph.bin
      vectors.bin
      binary_vectors.bin
      rank_index.json
      node_to_id.json
      dfrr_state.json
```

Optionally:

```text
    <config-fingerprint>/READY
```

But the manifest plus validated state identity can already serve as the readiness check if it stays deterministic.

### 3.5 Search Gate Behavior

If DFRR is active and the exact config fingerprint is not ready:

- benchmark mode: return a typed non-retriable “dfrr_ready_state_missing” error immediately
- CLI search mode: same typed error, plus a user-facing warning/hint if the caller is interactive
- prewarm orchestration must happen before opening search sessions, and should dedupe by ready-state fingerprint rather than loop-config count

Do **not** hide this behind a lazy build or implicit search-time restore.

---

## 4. Design Decisions

### Decision 1: Add explicit prewarm-per-config

**Choose**
- explicit Phase 4 prewarm stage per DFRR config

**Reject**
- letting `sca search` implicitly build each config on open

**Why**
- benchmark behavior becomes deterministic
- loader time becomes bounded
- failures become attributable to missing prewarm rather than hidden work

### Decision 2: Make search restore-only

**Choose**
- restore-only search contract

**Reject**
- search-time build fallback

**Why**
- matches the SCA publish-time architecture
- removes the architectural source of loader timeout

### Decision 3: Add config fingerprint to ready-state identity

**Choose**
- explicit config-fingerprint namespaces

**Reject**
- one shared DFRR ready-state namespace per collection/generation

**Why**
- benchmark sweeps and alternate query strategies require distinct ready states

### Decision 4: Preserve keyed FSM inside kernel

**Choose**
- keep keyed runtime FSM in `DfrrKernel`

**Reject**
- flattening all lifecycle coordination into SCA only

**Why**
- repo precedent favors typestate outside, FSM inside
- DFRR still owns its internal readiness orchestration

### Decision 5: Fail fast when prewarm is missing

**Choose**
- explicit typed missing-ready-state error

**Reject**
- warning and then building anyway

**Why**
- correctness of contract matters more than convenience
- benchmark and production behavior should not depend on invisible slow paths

---

## 5. New Kernel Contract

### 5.1 Split the API Semantics

Current `warm()` remains the correct contract surface, but the behavior behind it should sharpen:

- `warm(index, context, ...)`
  - may restore or build
  - may persist
  - must register config-specific ready state

- `search(index, query, ...)`
  - may only consume already-warmed state for the effective config
  - must fail if missing

### 5.2 Binding Model

`WarmBinding` should grow to include:

- ready-state key
- config fingerprint
- snapshot root
- allow-persist
- search-mode expectation (`must_exist` vs `build_allowed`) if needed internally

### 5.3 Remove fallback build from search

`fallback_binding()` or its equivalent should no longer permit “live build from search.”

It may still synthesize a read-only binding for:

- explicit dev/test fallback paths,
- or a feature-gated emergency compatibility lane,

but not for normal benchmark/production search behavior.

---

## 6. Commit Plan

### Commit 1

`refactor(kernel): add dfrr config fingerprint and namespaced ready-state identity`

#### Scope

- define a stable DFRR config fingerprint type
- thread it into ready-state identity
- update snapshot manifest/state metadata to carry it
- define config-specific directory resolution

#### Files

- `src/kernel.rs`
- `src/snapshot.rs`
- `src/config.rs`
- `src/errors.rs`

#### Tests

- same generation + different config => different fingerprint
- same config + same generation => stable fingerprint
- persisted identity mismatch on config fingerprint is rejected

### Commit 2

`refactor(kernel): separate warm/build from restore-only search readiness`

#### Scope

- split internal readiness paths so search cannot trigger full build
- preserve `warm()` as build/restore path
- make search path restore-only

#### Files

- `src/kernel.rs`

#### Tests

- `warm()` on missing state may build
- `search()` on missing state returns typed missing-ready-state error
- no search path calls graph/rank build routines

### Commit 3

`refactor(snapshot): persist dfrr ready state under config-specific namespaces`

#### Scope

- update snapshot write/load helpers for `configs/<fingerprint>/...`
- make manifest validation check config fingerprint and collection identity together
- keep stale config state isolated rather than overwritten

#### Files

- `src/snapshot.rs`
- `src/kernel.rs`

#### Tests

- two config fingerprints can coexist under one generation
- restoring wrong config fingerprint fails deterministically
- restore of correct fingerprint succeeds

### Commit 4

`feat(kernel): add missing-ready-state error contract for restore-only search`

#### Scope

- introduce typed error for missing DFRR ready state
- include collection identity, config fingerprint, snapshot dir, and hint metadata

#### Files

- `src/errors.rs`
- `src/kernel.rs`

#### Tests

- missing ready state returns exact error code
- metadata includes config fingerprint and snapshot dir

### Commit 5

`refactor(kernel): formalize entry phases around restore-only search and publish-time warm`

#### Scope

- keep keyed FSM but sharpen phases for parity with SCA expectations:
  - `Absent`
  - `Restoring`
  - `Building`
  - `Ready`
  - `Failed`
  - `Cancelled`
- ensure search can only observe `Ready`
- ensure failed/cancelled entries do not masquerade as build-eligible during search

#### Files

- `src/kernel.rs`

#### Tests

- failed restore remains failed for search
- cancelled build remains cancelled until explicit warm retry
- search never promotes `Absent` into `Building`

### Commit 6

`test(kernel): add proof lanes for config-specific readiness and no-build-on-search`

#### Scope

- extend trybuild/loom/miri coverage where needed
- add model tests for:
  - concurrent warm + search
  - missing ready state during search
  - config mismatch under shared generation root

#### Files

- `tests/*`
- `docs/proof-lanes.md`

#### Tests

- loom: search cannot observe half-published state
- loom: one config fingerprint cannot satisfy another
- trybuild: any new compile-time readiness helpers stay sealed if introduced

### Commit 7

`docs(kernel): document explicit prewarm-per-config and restore-only search contract`

#### Scope

- update docs to match final behavior
- remove any remaining “search warms lazily” language
- document benchmark prewarm requirements

#### Files

- `docs/dfrr-hnsw.md`
- `docs/DFRR_v_HNSW_BENCH.md`
- `docs/proof-lanes.md`
- `docs/PLAN.md`

#### Tests

- doc-only

---

## 7. Cross-Repo Parity Notes

This plan is intentionally aligned with SCA’s redesign:

- SCA owns generation publish and config prewarm orchestration
- DFRR owns config-specific ready-state build/restore internals
- both repos agree that search is restore-only after publish

### Explicit SCA follow-up expected

After this repo lands the new contract, SCA should add:

- explicit Phase 4 prewarm per DFRR ready-state fingerprint in the benchmark path
- a hard gate before `sca search` when DFRR ready state for the requested config is absent

That SCA work is not implemented by this doc, but this repo’s contract is designed to make it straightforward.

---

## 8. Validation Strategy

### 8.1 Kernel-local validation

- config-fingerprint stability tests
- coexistence of multiple ready states per generation
- restore-only search behavior
- no-build-on-search tests
- cancellation and failure transition tests

### 8.2 Cross-repo behavioral validation

Once SCA consumes the new contract:

- index once
- explicit DFRR prewarm for each Phase 4 config
- Phase 4 search sessions should open without loader-time builds
- missing prewarm should error immediately, not hang or timeout

### 8.3 Benchmark acceptance for parity

The redesign is correct only if:

- Phase 4 no longer times out due to lazy DFRR build
- DFRR sweep opens restore-only sessions
- no config accidentally reuses another config’s ready state

---

## 9. Final Recommendation

Implement this repo in the order above, with one architectural rule held fixed:

**If DFRR is the active kernel, and the required config-specific ready state is not already built, search must not build it.**

That keeps DFRR aligned with SCA’s publish-time architecture and removes the loader-time timeout class at the root instead of just stretching the timeout budget.
