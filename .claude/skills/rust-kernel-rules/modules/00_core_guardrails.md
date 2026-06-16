<!-- Mirror of .cursor/rules/rust/modules/00_rust_core_guardrails.mdc (alwaysApply:true in Cursor). Source of truth is the .mdc; do not delete it. -->
# Rust Core Guardrails (always load)

Purpose: minimal, high-signal constraints that prevent common agent failure modes. This module is intended to be included by every Rust pack.

## MUST
- **No `unwrap()` / `expect()` in non-test code**. Prefer `Result` + `?` + context.
  - Allowed exception: impossible states guarded by a local invariant *and* a comment explaining why it is impossible.
- **Never ignore `Result` / `JoinHandle` errors**. Either propagate, handle, or log with enough context to debug.
- **Do not “clone as a fix.”** Any `.clone()` in non-trivial paths must be justified (API boundary, ownership handoff, cache key, etc.).
- **Unsafe is gated**:
  - Each `unsafe` block must state the safety invariant(s) it relies on.
  - Encapsulate `unsafe` behind a safe API; do not leak raw pointers/UB risk across module boundaries.
- **Experimental patterns are opt-in only**.
  - Do not introduce nightly/unstable features, research patterns, or “clever” type tricks unless the file/pack explicitly opts in.
  - When a pack opts in, favor advanced patterns if they improve capability and are documented.
- **SIMD policy is explicit**.
  - `std::simd` / `portable_simd` is nightly-only and must stay feature-gated behind `cfg` + Cargo features in libraries.
  - Library defaults must keep a behavior-equivalent scalar path enabled.
  - Runtime ISA dispatch must be detect-once-dispatch-forever; no repeated hot-loop feature probing.
- **Correctness and safety > performance**.
  - Do not trade soundness for speed.
  - If an optimization introduces complexity or `unsafe`, it must be justified by measurement and guarded by tests.

## SHOULD
- **Prefer owned data first; borrow where it improves clarity/perf**. If lifetimes get complex, reconsider the design.
- **Keep APIs explicit at boundaries**:
  - Use domain errors (typed enums) in libraries; reserve `anyhow`-style dynamic errors for binaries.
  - Prefer newtypes for IDs and invariants over “naked” primitives.
- **Make invalid states unrepresentable** (types over runtime checks when practical).
- **Determinism by default** (especially in tests/benchmarks): seed RNGs, avoid time-based flakiness.

## MAY (with justification)
- Use `dyn Trait` / dynamic dispatch *only* when the flexibility is required and the performance trade-off is acceptable.
- Use `unsafe` for performance only after profiling, with tight scope and regression tests.

## Enforcement (recommended)
- `cargo fmt`
- `cargo clippy -- -D warnings -W clippy::unwrap_used -W clippy::expect_used -W clippy::await_holding_lock -W clippy::dbg_macro -W clippy::todo -W clippy::unimplemented -D unused_must_use`
- `cargo test`
- Bench regressions where relevant (e.g., Criterion)

## Quick checklist
- No `unwrap`/`expect` outside tests, unless a safety comment justifies an impossible state
- No ignored `Result`/`JoinHandle` (propagate, handle, or log)
- No "clone as fix" without a concrete rationale
- Any `unsafe` block includes a safety invariant and stays encapsulated
- Experimental patterns only when explicitly opted in
- Portable SIMD remains nightly + feature-gated with scalar fallback default
