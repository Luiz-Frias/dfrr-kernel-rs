# Repository Guidelines

## Project Structure & Module Organization
This repository is a single Rust crate for the DFRR/HNSW kernel. Core code lives in `src/`:
- `src/dfrr/` contains the frontier, rank, pivots, batching, and search loop.
- `src/search.rs`, `src/build.rs`, `src/index_state.rs`, and `src/kernel.rs` hold baseline search, graph build, lane architecture, and runtime integration.
- `src/pq/` contains PQ config, codebook, and error types.

This repo is coupled to sibling Rust repos in the workspace, especially `semantic-code-agents-rs`. Keep shared workflow, hook behavior, branch conventions, and issue references aligned whenever a change crosses repo boundaries.

Integration tests live in `tests/`, with crate-local unit tests in `src/**` and `tests/unit/`. Proof-oriented checks live in `tests/ui/`, `tests/typestate_trybuild.rs`, `tests/miri_smoke.rs`, and `tests/loom_index_state_progress.rs`. Design and architecture notes live in `docs/` and `.cursor/plans/`.

## Build, Test, and Development Commands
Tooling is managed with `mise` and `just`.
- `mise install` installs pinned toolchains.
- `just build` builds the crate.
- `just test-unit` runs fast unit coverage with `cargo nextest`.
- `just test-all` runs unit, integration, bench, and doc tests.
- `just proof` runs trybuild, miri, and loom proof lanes.
- `just pc` is the fast staged-file gate.
- `just pc-full` is the full gate before a commit or push.
- `just commit-msg` derives the commit message from staged changes before the final commit.
- Standard commit loop: `just pc`; `just pc-full`; `just commit-msg`; `git commit -m "<generated message>"`.

## Coding Style & Naming Conventions
Use `rustfmt` and the strict lints in `Cargo.toml`, `clippy.toml`, and `.pre-commit-config.yaml`.
- Follow Rust naming: `snake_case` for functions and modules, `PascalCase` for types, `SCREAMING_SNAKE_CASE` for constants.
- Avoid `unwrap`, `expect`, and `panic` in production code.
- Keep public APIs explicit and typed; prefer enums and newtypes over naked primitives.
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

### Graphite + Linear Workflow
This repo uses Graphite for stacked PRs and Linear for issue tracking.

1. Use the Linear issue branch name when available, so commits stay tied to the ticket.
2. Create the branch and first commit with Graphite, for example `gt create -m "feat(adapters): add cache"`.
3. Submit stacks draft-first with `gt submit --stack --no-interactive`.
4. Promote to ready-for-review with `gt submit --stack --no-interactive --publish`.
5. Restack after rewrites or branch movement with `gt modify` and `gt restack`.
6. Merge through GitHub PRs and let Linear auto-close the issue.

`scripts/linear-status-update.sh` keeps Linear state aligned for `FOR-*` branches once a PR exists.

## Agent-Specific Workflow
For any task that is not trivially self-explanatory, read `.cursor/commands/keep-in-mind-rules.md` first, then the Rust policy stack and the appropriate pack or module.

This repo lives in experimental algorithm territory, so the posture is pragmatic research-engineering:
- correctness first,
- then measure the highest marginal-gain move or the smallest set of moves that removes the most uncertainty,
- treat time as scarce,
- use performance maximalism as table stakes, but not as an excuse for abstraction without evidence.

Keep experimental behavior behind explicit config or feature gates until `just pc-full` passes.
