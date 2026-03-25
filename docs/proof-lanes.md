# Proof Lanes

This repository enforces three proof lanes as blocking local `pre-push` gates.

## Lanes

- `trybuild` (typestate + sealing compile checks)
  - Command: `cargo test --test typestate_trybuild`
- `miri` (UB-focused smoke checks)
  - Command: `cargo +nightly-2026-02-01 miri test --test miri_smoke`
- `loom` (interleaving model checks)
  - Command: `LOOM_MAX_PREEMPTIONS="${LOOM_MAX_PREEMPTIONS:-2}" cargo test --features loom-tests --test loom_index_state_progress -- --nocapture`

## Recipes

- `just test-trybuild`
- `just miri-setup`
- `just test-miri`
- `just test-loom`
- `just proof`

`check-all` includes `proof`, and `pc-full` executes `pre-push` hooks with all three proof lanes.

## Triage Checklist

1. Run the failing lane directly (`just test-trybuild`, `just test-miri`, `just test-loom`).
2. If `miri` setup is missing, run `just miri-setup`.
3. Keep `LOOM_MAX_PREEMPTIONS` deterministic (default `2`) unless reproducing a specific interleaving.
4. Update `trybuild` `.stderr` snapshots only when typestate/sealing intent changed.
5. Re-run full gate: `just pc-full`.

## Unstable / Experimental Surface

- Pinned nightly toolchain: `nightly-2026-02-01`.
- Nightly language features in crate root:
  - `const_trait_impl`
  - `type_alias_impl_trait`
  - `once_cell_try`
- Nightly `miri` component.
- `loom` tests behind feature flag `loom-tests`.

Why this is used now:
- Keep typestate and sealing contracts compile-time enforced.
- Catch UB early with interpreter checks.
- Model visibility/order invariants in `IndexState` publication paths.
- Keep the DFRR kernel contract honest: search must not create build state, and
  missing prewarm must remain a fast explicit failure instead of a hidden
  rebuild.

## Stabilization / Exit Path

- Keep `trybuild` lane as stable baseline invariant enforcement.
- Keep `loom` feature-gated and focused on production-relevant publication/order models.
- Keep `miri` scoped to smoke tests unless runtime cost remains acceptable for broader coverage.
- If nightly regressions block progress, apply rollback guidance in `docs/nightly-toolchain-policy.md`, then restore proof lanes on the next pinned nightly bump.
