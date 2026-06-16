<!-- Mirror of .cursor/rules/rust/modules/0100_simd_portable_core_and_memory.mdc. Source of truth is the .mdc; do not delete it. -->
# SIMD Portable Core & Memory Patterns

Purpose: establish default `std::simd`/`core::simd` practices for portable vectorized code in hot paths.

## MUST
- **Treat `std::simd` as nightly-only**:
  - Gate with `#![feature(portable_simd)]`.
  - Keep SIMD behind a cargo feature for libraries.
- **Use head/body/tail decomposition** for slices:
  - Prefer `[T]::as_simd::<LANES>()` for aligned body iteration.
  - Handle remainder lanes with masks or safe load/store helpers.
- **Mask tails instead of scalar remainder loops** when APIs allow it (`load_or_default`, `store_select`, masks).
- **Benchmark lane width choices**:
  - Do not hardcode `x16`/`x32` lanes without measurement.
  - Validate throughput on target microarchitecture.
- **Use contiguous loads as default**:
  - Use gather/scatter only for genuinely non-contiguous access.

## SHOULD
- Prefer `Simd<T, N>` and concrete aliases (`f32x8`, `i32x4`, etc.) for readability.
- Keep accumulators in vector registers; reduce once near loop exit.
- Use SoA-oriented layouts for vectorizable kernels.
- Keep alignment and bounds assumptions explicit in comments when non-obvious.

## Anti-patterns to avoid
- Repeated `from_slice` panics on variable tails
- Reducing to scalar inside inner loops
- Gather/scatter for contiguous data
- Assuming wider vectors are always faster
- Mixing branch-heavy per-lane logic into vector kernels without measuring branch penalties

## MAY (Advanced, gated by measurement + tests)
- Compile-time swizzle/interleave strategies for AoS<->SoA boundaries
- Masked gather/scatter for sparse lookup/update kernels
- Explicit lane-generic APIs (`const LANES: usize`) for architecture benchmarking

## Experimental (opt-in only)
- See `95_experimental_opt_in.md` (portable SIMD + multiversioning annex)

## Quick checklist
- SIMD path is nightly-gated and feature-gated for libraries
- Head/body/tail decomposition is explicit
- Tail handling avoids panics and scalar drift
- Lane width is benchmarked on target hardware
- Gather/scatter use is justified by non-contiguous access
