# Nightly Toolchain Policy

This repository is pinned to `nightly-2026-02-01` in both `rust-toolchain.toml` and `mise.toml`.

## Bump cadence

- Bump cadence: monthly.
- Target window: first working week of each month.
- Bump process:
  - Update `rust-toolchain.toml` channel.
  - Update `mise.toml` Rust version to the same value.
  - Run local exit gate: `just pc-full`.
  - Commit as a dedicated toolchain bump change.

## Rollback policy

Rollback immediately to the previous pinned nightly when any of the following occurs:

- Reproducible compiler ICEs or rustc regressions.
- Critical lint/format/tooling incompatibility that blocks `pc-full`.
- Dependency breakage that cannot be fixed with a scoped patch in the same cycle.

Rollback steps:

- Revert both pin files to the last known-good nightly.
- Re-run `just pc-full`.
- Commit rollback as a dedicated change with failure context in the message.

## Ownership

- Primary maintainer performs monthly bump + rollback triage.
- Any contributor may propose a bump/rollback PR if they include full gate evidence.
