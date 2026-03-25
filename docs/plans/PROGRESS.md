# DFRR Build Parity Progress

> **Benchmark dedupe rule**
> Prewarm should dedupe by ready-state fingerprint, not blindly build 12 times.
> In `canonical-bq1-sweep`, identical `graph_config + clustering` should collapse to one DFRR ready-state build, with the 12 `loop_config` variants reusing it at query time.

## Branch

- `refactor/offline-bulk-builder-redesign`

## Active Plan

- [dfrr-build-parity-redesign.plan.md](/Users/luizfrias/CursorAI/dfrr-kernel-rs/docs/plans/dfrr-build-parity-redesign.plan.md)

## Completed

### Commit 1

- Scope: add DFRR ready-state config fingerprinting and config-specific snapshot namespaces
- Status: implemented and validated
- Key files:
  - [config.rs](/Users/luizfrias/CursorAI/dfrr-kernel-rs/src/config.rs)
  - [kernel.rs](/Users/luizfrias/CursorAI/dfrr-kernel-rs/src/kernel.rs)
  - [snapshot.rs](/Users/luizfrias/CursorAI/dfrr-kernel-rs/src/snapshot.rs)
- Validation:
  - `mise exec -- env -u RUSTUP_TOOLCHAIN cargo test ready_state_fingerprint -- --nocapture`
  - `mise exec -- env -u RUSTUP_TOOLCHAIN cargo test dfrr_state_namespaces_multiple_config_fingerprints_under_one_generation -- --nocapture`
  - `mise exec -- env -u RUSTUP_TOOLCHAIN cargo test warm_is_idempotent_for_same_binding -- --nocapture`

### Commit 2

- Scope: make search restore-only, keep warm build-capable, and codify the benchmark dedupe rule in the plan docs
- Status: implemented and validated
- Key files:
  - [kernel.rs](/Users/luizfrias/CursorAI/dfrr-kernel-rs/src/kernel.rs)
  - [lib.rs](/Users/luizfrias/CursorAI/dfrr-kernel-rs/src/lib.rs)
  - [kernel.rs](/Users/luizfrias/CursorAI/dfrr-kernel-rs/tests/unit/kernel.rs)
  - [clustering_integration.rs](/Users/luizfrias/CursorAI/dfrr-kernel-rs/tests/clustering_integration.rs)
  - [dfrr-build-parity-redesign.plan.md](/Users/luizfrias/CursorAI/dfrr-kernel-rs/docs/plans/dfrr-build-parity-redesign.plan.md)
- Validation:
  - `mise exec -- env -u RUSTUP_TOOLCHAIN cargo test --test unit dfrr_kernel_ -- --nocapture`
  - `mise exec -- env -u RUSTUP_TOOLCHAIN cargo test --test clustering_integration -- --nocapture`

### Commit 3

- Scope: require explicit warm bindings for search, tighten the missing-ready-state contract around benchmark prewarm, and lock the FSM boundary so search never creates build state
- Status: implemented and validated
- Key files:
  - [kernel.rs](/Users/luizfrias/CursorAI/dfrr-kernel-rs/src/kernel.rs)
  - [kernel.rs](/Users/luizfrias/CursorAI/dfrr-kernel-rs/tests/unit/kernel.rs)
  - [dfrr-build-parity-redesign.plan.md](/Users/luizfrias/CursorAI/dfrr-kernel-rs/docs/plans/dfrr-build-parity-redesign.plan.md)
  - [proof-lanes.md](/Users/luizfrias/CursorAI/dfrr-kernel-rs/docs/proof-lanes.md)
- Validation:
  - `mise exec -- env -u RUSTUP_TOOLCHAIN cargo test --test unit dfrr_kernel_ -- --nocapture`
  - `mise exec -- env -u RUSTUP_TOOLCHAIN cargo test --test clustering_integration -- --nocapture`
  - `mise exec -- env -u RUSTUP_TOOLCHAIN cargo test warm_is_idempotent_for_same_binding -- --nocapture`
  - `mise exec -- env -u RUSTUP_TOOLCHAIN cargo test kernel::tests::search_ -- --nocapture`

## Next

- Final repo-wide gates and any residual doc drift cleanup
