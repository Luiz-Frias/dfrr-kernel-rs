<!-- Mirror of .cursor/rules/rust/modules/28_unsafe_encapsulation.mdc. Source of truth is the .mdc; do not delete it.
Repo note: in dfrr-kernel-rs, unsafe is confined to src/mmap.rs (the only allowed location). -->
# Unsafe Code & Encapsulation

## MUST
- **Minimize unsafe surface area**: keep `unsafe` blocks as small as possible.
- **Document safety invariants** for every `unsafe` block or `unsafe fn`.
- **Encapsulate unsafe behind a safe API** that enforces preconditions.
- **Never implement `Send`/`Sync` unsafely** without a written proof of invariants.
- **No undefined behavior**: alignment, aliasing, lifetimes, and provenance rules must be respected.
- **SIMD unsafe calls require explicit invariant coverage**:
  - For pointer gather/scatter and intrinsics wrappers, state pointer validity, lane-wise bounds, and target-feature preconditions.
  - For scatter writes, either prove destination indices are non-overlapping or define deterministic conflict resolution before entering `unsafe`.
  - Do not rely on implicit hardware write ordering for overlapping scatter lanes.

## SHOULD
- Prefer safe wrappers (newtypes, RAII) that make invalid states unrepresentable.
- Use `#[repr(C)]`/`#[repr(transparent)]` for layout guarantees when needed.
- Add targeted tests for unsafe invariants (drop order, aliasing, bounds).
- Consider running `miri` or sanitizer builds for unsafe-heavy code.
- Keep unsafe intrinsics wrappers narrow and delegate API ergonomics to safe outer functions.

## Anti-patterns to avoid
- Large unsafe blocks with mixed responsibilities
- Using raw pointers when references or slices would suffice
- Unsound `Send`/`Sync` impls to silence compiler errors
- Pointer arithmetic without explicit bounds/overflow proof
- Panicking in `Drop` or leaving unsafe invariants undocumented
- Treating gather/scatter overlap behavior as "obvious" without a written aliasing policy

## MAY (Advanced)
- Custom allocators or arenas with strict invariants
- Lock-free algorithms using atomics
- SIMD intrinsics in performance-critical code
- Self-referential patterns using `Pin` with careful invariants

## Enforcement (recommended)
- Require safety comments on every `unsafe` block.
- Gate unsafe changes on review and targeted tests.

## Quick checklist
- Unsafe blocks are tiny and documented with invariants
- Safe wrappers enforce preconditions
- No unsound `Send`/`Sync` or aliasing violations
- Tests cover unsafe invariants and drop behavior
- Pointer gather/scatter + intrinsics safety comments include bounds, aliasing, and target-feature invariants
