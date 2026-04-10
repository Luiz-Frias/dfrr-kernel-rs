# Repository Guidelines

## Project Structure & Module Organization
This repository is a single Rust crate for the DFRR/HNSW kernel. Core code lives in `src/`:
- `src/dfrr/` contains the frontier, rank, pivots, batching, and search loop.
- `src/search.rs`, `src/build.rs`, `src/index_state.rs`, and `src/kernel.rs` hold baseline search, graph build, lane architecture, and runtime integration.
- `src/pq/` contains PQ config, codebook, and error types.

Integration tests live in `tests/`, with crate-local unit tests in `src/**` and `tests/unit/`. Proof-oriented checks live in `tests/ui/`, `tests/typestate_trybuild.rs`, `tests/miri_smoke.rs`, and `tests/loom_index_state_progress.rs`. Design and architecture notes live in `docs/` and `.cursor/plans/`.

## Build, Test, and Development Commands
Tooling is managed with `mise` and `just`.
- `mise install` installs pinned toolchains.
- `just build` builds the crate.
- `just test-unit` runs fast unit coverage with `cargo nextest`.
- `just test-all` runs unit, integration, bench, and doc tests.
- `just proof` runs trybuild, miri, and loom proof lanes.
- `just pc` runs staged pre-commit checks.
- `just pc-full` is the required final gate before pushing or opening a PR.

## Coding Style & Naming Conventions
Use `rustfmt` and the strict lints in `Cargo.toml`, `clippy.toml`, and `.pre-commit-config.yaml`.
- Follow Rust naming: `snake_case` for functions/modules, `PascalCase` for types, `SCREAMING_SNAKE_CASE` for constants.
- Avoid `unwrap`, `expect`, and `panic` in production code.
- Keep public APIs explicit and typed; prefer enums/newtypes over naked primitives.
- Treat `unsafe` as forbidden unless the module contract explicitly justifies it.

## Testing Guidelines
Add tests with every behavioral change.
- Put local behavior tests in `#[cfg(test)] mod tests`.
- Put cross-module and milestone coverage in `tests/`.
- Keep tests deterministic: fixed fixtures, stable ordering, no timing-sensitive assertions.
- If you touch typestate, publication ordering, or unsafe-adjacent logic, run `just proof`.

## Commit & Pull Request Guidelines
Use Conventional Commits, e.g. `feat(dfrr): add transport-smoothed calibration` or `docs(kernel): clarify completeness semantics`. PRs should include:
- a short problem/solution summary,
- linked Linear issue(s) (`FOR-*`),
- the commands you ran, usually `just pc-full`,
- any feature-flag or benchmark implications.

## Agent-Specific Workflow
Start with `.cursor/rules/core_principles.mdc`, `.cursor/rules/rust/master-rust-ruleset.mdc`, and `.cursor/rules/rust/modules/00_rust_core_guardrails.mdc`. Prefer the loop: prototype -> test -> harden -> expand. Keep experimental behavior behind explicit config or feature gates until `just pc-full` passes.
