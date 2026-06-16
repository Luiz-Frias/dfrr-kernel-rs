<!-- Mirror of .cursor/rules/rust/modules/12_smart_pointers_and_memory_mgmt.mdc. Source of truth is the .mdc; do not delete it. -->
# Smart Pointers & Memory Ownership

## MUST
- **Pick the pointer that matches ownership semantics**:
  - `Box<T>`: single owner, heap allocation (DST/recursion).
  - `Rc<T>`: shared ownership, single-threaded only.
  - `Arc<T>`: shared ownership across threads/async.
  - `Weak<T>`: break cycles; never use as primary ownership.
- **Do not use `Rc<T>` across async/threads**; use `Arc<T>`.
- **Never create reference cycles** without `Weak` to break them.
- **Guard shared mutability explicitly** (`Mutex`/`RwLock` or channels), not via unchecked aliasing.

## SHOULD
- **Keep pointer composition shallow**; avoid nested `Arc<Mutex<Arc<_>>>` patterns.
- **Use `RwLock` for read-heavy access**, `Mutex` for simple exclusive access.
- **Document ownership at API boundaries** (who owns, who borrows, who frees).
- **Treat `Arc::clone` as a cost** in hot paths; consider borrowing when possible.

## Anti-patterns to avoid
- `Arc<Mutex<Arc<Mutex<T>>>>` or deep nesting of smart pointers
- `Rc<T>` in async code or anything that may cross threads
- Leaking ownership cycles (missing `Weak`)
- Using `Box<T>` as a generic fix for type errors
- Cloning smart pointers to avoid lifetime/ownership redesign

## MAY (Advanced)
- RCU-style patterns for read-heavy concurrency
- Lock-free data structures using atomics
- Custom smart pointers with domain-specific invariants
- Object pools for allocation-heavy workloads

## Enforcement (recommended)
- Add tests that exercise drop order and cycle-breaking.

## Quick checklist
- Pointer choice matches ownership + thread-safety needs
- Cycles are broken with `Weak`
- Shared mutability uses locks or channels, not aliasing tricks
- Pointer cloning is justified in hot paths
