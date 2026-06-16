<!-- Mirror of .cursor/rules/rust/modules/0105_simd_dispatch_intrinsics_and_target_features.mdc. Source of truth is the .mdc; do not delete it. -->
# SIMD Dispatch, Intrinsics & Target Features

Purpose: define safe dispatch and target-feature policy for ISA-specific SIMD paths.

## MUST
- **Detect features once, dispatch forever**:
  - Resolve implementation at startup/first use.
  - Cache selected implementation via `OnceLock` or equivalent.
- **Keep scalar fallback for every ISA-specialized path**.
- **Respect `#[target_feature]` constraints**:
  - Do not combine `#[inline(always)]` with `#[target_feature]`.
  - Keep target-specific assumptions scoped to the specialized function.
- **Unsafe SIMD must include explicit safety invariants**:
  - Bounds, alignment, aliasing/provenance, and overlap behavior for stores/scatters.
- **When scatter indices overlap, document last-writer semantics explicitly**.

## SHOULD
- Prefer algorithm-core + ISA-shell structure over copy-pasted algorithms.
- Use `std::arch` intrinsics only where portable SIMD and autovectorization do not meet budgets.
- Use feature-gated crates (`pulp`, `multiversion`) when they reduce dispatch boilerplate safely.
- Keep dispatch order aligned with product deployment targets.

## Anti-patterns to avoid
- Per-call or per-iteration feature detection in hot paths
- ISA-specific code without non-ISA fallback
- Blanket `unsafe` blocks around whole kernels
- Assuming AVX-512 width always wins on all vendors

## MAY (Advanced, gated by measurement + tests)
- AVX-512 mask-driven single-loop tails where hardware supports it
- Architecture-specific microkernels with shared scalar reference implementations
- Effect-style multiversion experiments under explicit nightly opt-in

## Experimental (opt-in only)
- See `95_experimental_opt_in.md`

## Quick checklist
- Dispatch is selected once and cached
- `target_feature` usage avoids `inline(always)` conflicts
- Every specialized path has scalar fallback
- Unsafe invariants are explicit and minimal
- Overlap behavior is documented for indexed writes
