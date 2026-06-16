<!-- Mirror of .cursor/rules/rust/modules/70_testing_bench_fuzz.mdc. Source of truth is the .mdc; do not delete it. -->
# Testing, Benchmarks & Fuzzing

## Testing Approach (Hybrid TDD)
When to use **TDD** (test-first):
- New public APIs / trait definitions → defines the contract upfront
- Bug fixes → write failing test that reproduces, then fix
- Complex business logic with many edge cases

When to use **Test-After**:
- Prototyping / exploratory spikes → move fast, lock down before merge
- Integration / E2E tests → system must exist first
- Internal implementation details that may change

**Gate loop**: `just pc-full` runs full test suite before commit/push.

## MUST
- **Do not commit with failing tests**.
- **Tests must be deterministic**:
  - Avoid timing-dependent assertions and race-sensitive behavior.
  - Seed randomness where applicable.
- **Avoid flaky tests**: if a test is flaky, fix it or gate it explicitly.
- **Test behavior, not implementation details** (especially across module boundaries).
- **Keep tests focused**: avoid “giant test functions” that cover multiple behaviors.

## SHOULD
- Use **unit tests** (`#[test]`) for local behavior.
- Use **integration tests** (`tests/`) for cross-module contracts.
- Use **property-based testing** (e.g., `proptest`) for invariants and edge cases.
- Use clear naming and structure (`#[cfg(test)]` modules, helpers/fixtures).
- Add **async tests** (`tokio::test`) for async components; always include timeouts.
- Add **benchmarks** for critical hot paths (e.g., Criterion) and watch regressions.
- Use **snapshot testing** (e.g., `insta`) for complex outputs where it improves clarity.
- Consider **fuzzing** (`cargo-fuzz`) for parsers, boundary layers, and unsafe-adjacent code.
- Consider **mutation testing** (`cargo-mutants`) to assess test-suite effectiveness.

## Anti-patterns to avoid
- Over-mocking that tests mocks instead of behavior
- Test-order dependencies / shared global test state
- Ignoring slow test suite growth

## MAY (Advanced)
- Custom test harnesses/runners for domain-specific validation
- Contract testing for service boundaries
- Differential testing across multiple implementations

## Experimental (opt-in only)
- See `95_experimental_opt_in.md` (Testing)

## Enforcement (recommended)
- Make CI run `cargo test` on every change.
- Keep a small benchmark suite for performance-sensitive kernels.

## Quick checklist
- Tests are deterministic, focused, and behavior-driven
- Async tests include timeouts and clean shutdowns
- Benchmarks/fuzzing exist for critical or risky components
- CI runs `cargo test` (and benchmarks when relevant)

## SIMD-Specific Validation Addendum

### MUST
- Validate SIMD kernels against a scalar reference implementation (exact for integer, tolerance-bounded for float).
- Cover tail-length edge cases around lane boundaries (`0`, `1`, `LANES-1`, `LANES`, `LANES+1`, `2*LANES-1`).
- Add property tests that compare scalar and SIMD outputs across randomized inputs/distributions.
- Validate across lane counts used in production (`x4`/`x8`/`x16` or equivalent), not only a single lane width.
- Validate dispatch behavior with a detect-once policy (selected kernel remains stable across repeated calls).
- Spot-check generated assembly for hot kernels in release mode to confirm intended vectorization and no accidental scalar fallback in SIMD paths.
- Run a cross-target matrix for supported paths (baseline scalar + target-feature paths such as AVX2/NEON).

### SHOULD
- Benchmark kernel body and dispatch overhead separately.
- Track per-lane/per-target baselines so regressions are attributable.
- Include gather/scatter overlap tests that assert the documented policy (reject, preprocess, or deterministic resolution).
- Include mask-tail tests that verify no out-of-bounds reads/writes under sanitizers or equivalent checks.

### Quick checklist (SIMD)
- Scalar parity contract is explicit (exact vs tolerance)
- Tail-edge matrix includes short and non-multiple lengths
- Property tests include adversarial values where relevant (`NaN`, infinities, zeros)
- Cross-lane results are captured for each supported SIMD width
- Assembly checks are recorded for the pinned toolchain
- Cross-target results are captured for each enabled SIMD path
- Dispatch behavior is verified as detect-once-dispatch-forever
