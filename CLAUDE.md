# CLAUDE.md — dfrr-kernel-rs

## Collaboration Principles

- Present the seam before reaching for the keyboard — structural decisions first, implementation second
- Default altitude is structural, not task-level — match it without correction
- Co-design > implement-and-defend — the best decisions are made together in real-time

## Quality Gate Workflow

Run this sequence locally before every commit. It mirrors the pre-commit hook stages in `.pre-commit-config.yaml`, so a clean local pass means the commit lands first-shot with no hook churn:

```bash
cargo fmt --all                 # format (no lock contention)
prek run cargo-clippy -a        # denies warnings + unwrap/expect/panic/allow_attributes
prek run cargo-nextest-unit -a  # workspace --lib --all-features
```

Hook IDs (`cargo-fmt`, `cargo-clippy`, `cargo-nextest-unit`) are defined in `.pre-commit-config.yaml`. Do not modify that file without explicit approval — gates are guardrails for all.

Pre-push adds `cargo-nextest-all`, `cargo-test-doc`, `cargo-deny-check`, `cargo-audit`, `cargo-machete`, `cargo-trybuild`, `cargo-miri`, `cargo-loom`, `cargo-bench`.

This file provides guidance to Claude Code when working with code in this repository.

## Project Overview

**dfrr-kernel-rs** is the DFRR (Deterministic Frontier-Reduced Retrieval) search kernel — an experimental HNSW variant optimized for semantic code search. Licensed under BSL 1.1 (core IP). This is a private single-crate repository extracted from the `semantic-code-agents-rs` monolith.

The production default in the public monolith remains `hnsw_rs` in `semantic-code-vector`. This crate provides the experimental DFRR kernel with:

- Flat `Vec<u32>` adjacency graph (cache-friendly layout)
- SQ8 quantized vector storage with per-dimension scale/zero
- Rank-based bucketed frontier (distribution-invariant pruning)
- Three-lane query architecture (flat cosine → HNSW build → shadow PQ)
- Memory-mapped snapshot persistence with CRC32 integrity

## Cross-Repo Dependency Resolution

Three sibling repos share SCA crates. ALL use the same pattern:

```toml
# Declare with crates.io version string:
semantic-code-vector = "0.2.0"

# Override to local checkout for development:
[patch.crates-io]
semantic-code-vector = { path = "../semantic-code-agents-rs/crates/vector" }
```

**Never use SSH git deps in dependency declarations** — only in top-level references.
The `[patch]` section must use the same source key as the dep declaration.

| Repo | Role |
|------|------|
| `semantic-code-agents-rs` | SCA monolith (ports, adapters, vector, CLI) |
| `dfrr-kernel-rs` | DFRR search kernel (this repo, BSL-1.1) |
| `bench-lab-rs` | Benchmark lab (consumes this kernel via bench pipeline) |
| `ane-inference-rs` | Apple Neural Engine inference |

## Build & Development Commands

```bash
# Setup
just setup                    # Install all dev tools (mise, prek hooks, cargo tools)
just verify                   # Verify dev environment is complete

# Build
cargo build                   # Debug build
just build-release            # Release build

# Testing
just test-unit                # Unit tests only (nextest, fast — pre-commit)
just test                     # All targets (nextest)
just test-all                 # Full suite: nextest + doc tests (pre-push)
cargo nextest run --lib -E 'test(name_pattern)'  # Single test by name

# Linting & Formatting
just fmt                      # Format code (cargo fmt)
just clippy                   # Clippy: production + tests
just clippy-fix               # Auto-fix clippy warnings

# Quality gates
just check                    # fmt-check + clippy + test-unit (pre-commit equivalent)
just check-all                # check + test-all + deny + audit (pre-push equivalent)
just pc                       # Run prek pre-commit hooks on staged files
just pc-full                  # Full gate before pushing
```

## Architecture

Single crate with internal module structure:

```
src/
├── lib.rs              # Public API surface
├── types.rs            # NodeId, ClusterId, DfrrConfig
├── errors.rs           # GraphError, SnapshotError, SearchError
├── config.rs           # Configuration validation
├── graph.rs            # LevelGraph, FlatGraph (flat Vec<u32> adjacency)
├── vectors.rs          # VectorStore trait, QuantizedVectors, Float32Vectors
├── build.rs            # HNSW graph construction
├── search.rs           # Baseline HNSW search (greedy descent + beam search)
├── snapshot.rs         # Three-file snapshot IO (manifest + graph.bin + vectors.bin)
├── mmap.rs             # Memory-mapped file access (only unsafe code location)
├── index_state.rs      # Three-lane IndexState (Staging → Ready)
├── kernel.rs           # DfrrKernel: VectorKernel trait implementation
└── dfrr/               # DFRR-specific search components
    ├── mod.rs
    ├── rank.rs          # RankIndex: per-cluster percentile rank computation
    ├── frontier.rs      # BucketedFrontier: rank-based bucketed frontier
    ├── pivots.rs        # Pivot selection for level-to-level transitions
    ├── search.rs        # DFRR search loop with rank-based pruning
    └── distance.rs      # Distance metrics (cosine, dot)
```

### Key Design Patterns

- **Rank-based frontier**: Buckets by percentile rank within cluster (distribution-invariant), not raw distance
- **Three-lane architecture**: Lane 1 (flat cosine for instant queries), Lane 2 (background HNSW build), Lane 3 (shadow PQ measurement)
- **Hard cutover**: No two-tier merge — `IndexState::Staging → Ready` via `try_promote` with recall@k validation
- **Typestate search pipeline**: `SearchPlanBuilder::new().resolve_query_cluster().with_beam_width().build().run_search().finalize()`
- **Cache-friendly layout**: Flat `Vec<u32>` adjacency so traversal walks contiguous memory

### Dependencies

- `semantic-code-shared` — Error envelopes, Result<T>, concurrency primitives
- `semantic-code-vector` — SQ8 quantization, mmap primitives, HNSW types

Declared as crates.io version strings, resolved to local paths via `[patch.crates-io]` during development. See Cross-Repo Dependency Resolution above.

## Rust-Specific Rules

### Production Code

- **No `unwrap()` / `expect()` / `panic!()`** — enforced via `#![deny(clippy::unwrap_used)]` etc.
- **No `#[allow(clippy::*)]`** in production — enforced via `-D clippy::allow_attributes`
- **`unsafe` is denied by default**. Only `src/mmap.rs` has a scoped allow with documented safety invariants.
- Use `Result` + `?` + context everywhere.

### Test Code

- `#[allow(clippy::foo, reason = "...")]` is OK in tests — reason is **required**
- Tests use `cargo-nextest`

### Lint Config

Pedantic + nursery clippy groups are enabled as warnings. Key denials in `Cargo.toml` under `[lints]`.

## Toolchain

| Tool | Purpose |
|------|---------|
| `mise` | Version management + env vars (see `mise.toml`) |
| `just` | Task runner (`justfile`) |
| `prek` | Pre-commit hooks (Rust-based, fast) |
| `sccache` | Compilation cache (`RUSTC_WRAPPER=sccache`) |
| `bacon` | Background TUI checker |
| `cargo-nextest` | Fast test runner |

- **Rust edition**: 2024 (`rust-version = "1.96.0"`, nightly channel)
- **Incremental compilation disabled** — sccache replaces it

## Structured Tracing

Uses `tracing` crate for structured spans and events.

### Span Naming Convention

`kernel.dfrr.{operation}` — examples:
- `kernel.dfrr.search` — per-query span
- `kernel.dfrr.search_with_strategy` — typestate pipeline span
- `kernel.dfrr.build_state` — one-time initialization

## Commit Conventions

- Conventional commits enforced by `commitizen` + `gitlint` hooks
- Format: `<type>(<scope>): <subject>`
- Types: `feat|fix|docs|style|refactor|perf|test|build|ci|chore`
- Scopes: `dfrr|hnsw|quantization|mmap|distance|types|config|bench|deps|tooling|ci|docs|tests`
- Subject: max 50 chars, imperative mood, no period

## Graphite Stacked PRs

### Feature Branch as Merge Target

When a stack targets a long-lived feature branch instead of trunk (`dev`):

1. **Create the feature branch first**, push to remote
2. **`gt trunk --add <feature-branch>`** — registers server-side (local config alone is NOT enough)
3. **Then** track branches and submit the stack

Order matters: `gt trunk --add` must happen before `gt submit` creates PRs against that branch. If PRs exist before the trunk is registered server-side, Graphite's server can't resolve the topology and shows phantom "Needs restack."

### Draft-First Submission

Always submit stacks as drafts first to verify Graphite's topology is clean, then publish:

```
gt submit --stack --no-interactive          # creates draft PRs — verify in Graphite UI
gt submit --stack --no-interactive --publish # promotes to ready-for-review
```

### Stale Metadata Recovery

If Graphite shows "Needs restack" / "wrong branch" but `gt restack` says everything is clean, the server has stale metadata. Incremental fixes (force-submit, base-flip, trunk --add) often fail because `gt submit` detects "no-op" and skips the push. The nuclear fix:

1. Close PRs + delete remote branches (`gh pr close <N> --delete-branch`)
2. Rename branches locally (new names = no stale PR associations)
3. Re-track with `gt track --parent` and `gt submit --stack`

### Multi-Repo Coordination

Trunk is `dev` by default. Feature branches added via `gt trunk --add` coexist. Use `gt trunk --all` to verify. Cross-repo dependency bumps use the `/dep-bump-release` skill.

## Safety Boundary

Unsafe code is restricted to `src/mmap.rs`. The wrapper API exposes immutable bytes only and keeps mmap invariants local.

## Current Development Phase

Active development on DFRR algorithm phases. See `docs/plans/` for the full roadmap:
- **Phase 01-04**: Complete (foundations, graph, search, safety)
- **Phase 05**: Complete (rank-based frontier, three-lane architecture, pivot selection, DFRR loop)
- **Phase 06-07**: Integration, feature gating, benchmarks, observability
- **Phase 08+**: Shadow PQ instrumentation, conditional PQ bounds

## Key Files

| File | What it teaches |
|------|-----------------|
| `src/dfrr/search.rs` | DFRR search loop with rank-based bucketed frontier |
| `src/dfrr/rank.rs` | Per-cluster percentile rank computation |
| `src/dfrr/frontier.rs` | BucketedFrontier rank-based design |
| `src/index_state.rs` | Three-lane IndexState (Staging → Ready) |
| `src/kernel.rs` | VectorKernel trait implementation |
| `src/graph.rs` | Flat Vec<u32> adjacency graph |
| `src/vectors.rs` | VectorStore trait, SQ8 + f32 storage |
| `src/mmap.rs` | Safe mmap wrapper (only unsafe location) |
| `src/snapshot.rs` | Three-file snapshot IO with CRC32 |
| `docs/dfrr-hnsw.md` | Algorithm documentation and phase status |
