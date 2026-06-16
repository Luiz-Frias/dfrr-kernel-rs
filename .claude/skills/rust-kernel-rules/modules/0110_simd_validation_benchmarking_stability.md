<!-- Mirror of .cursor/rules/rust/modules/0110_simd_validation_benchmarking_and_stability.mdc. Source of truth is the .mdc; do not delete it. -->
# SIMD Validation, Benchmarking & Stability

Purpose: prevent silent correctness/performance regressions in SIMD-enabled code.

## MUST
- **Maintain scalar reference parity** for every SIMD kernel.
- **Test non-ideal lengths**: `0`, `1`, `LANES-1`, `LANES`, `LANES+1`, and large primes.
- **Benchmark in release mode only** (`--release`, representative flags).
- **Enforce nightly governance for SIMD APIs**:
  - pinned toolchain when nightly features are used,
  - explicit feature gates,
  - fallback behavior defined.

## SHOULD
- Use property tests for floating edge cases (`NaN`, infinities, subnormals, signed zero).
- Validate dispatch behavior across supported target levels.
- Keep assembly spot-checks for critical kernels (`cargo-show-asm` or emitted asm checks).
- Maintain lane-width benchmark coverage to prevent accidental lane regressions.
- Use cross-target CI matrices for baseline and tuned feature sets.

## Anti-patterns to avoid
- Declaring SIMD success from a single benchmark or single CPU model
- Validating only lane-aligned lengths
- Treating autovectorization as guaranteed without inspection
- Shipping nightly SIMD without fallback and upgrade policy

## MAY (Advanced, gated by measurement + tests)
- CI-level assembly regression checks for expected instruction families
- Persisted benchmark baselines for trend-based regression alerts
- Differential testing across scalar, portable SIMD, and intrinsic paths

## Experimental (opt-in only)
- See `95_experimental_opt_in.md`

## Quick checklist
- Scalar reference exists and is tested
- Tail, edge, and odd lengths are covered
- Benchmarks are release-mode and architecture-aware
- Dispatch and asm are periodically verified
- Nightly SIMD paths are pinned, gated, and recoverable
