<!-- Mirror of .cursor/rules/rust/modules/60_perf_and_memory_hotpaths.mdc. Source of truth is the .mdc; do not delete it. -->
# Performance & Memory Hotpaths

## MUST
- **Profile before optimizing**: do not add complexity for unproven wins.
- **Minimize heap allocations in hot paths**:
  - Prefer stack allocation for small/short-lived values.
  - Pre-allocate collections with `with_capacity` when sizes are known/estimable.
- **Avoid unnecessary cloning**:
  - Treat `.clone()` as suspicious in hot paths.
  - Prefer borrowing, moving, or refactoring ownership boundaries.
- **Avoid unbounded growth**:
  - Unbounded queues/caches/collections require explicit caps and eviction strategy.
- **Avoid large stack allocations** that risk stack overflow; move large buffers to heap or reuse pooled buffers.
- **Do not use `RefCell` as a general escape hatch**; it adds runtime borrow checks and can panic.

## SHOULD
- **Zero-cost abstractions (with awareness)**:
  - Iterators and generics can be optimized well, but measure if compile time/code size becomes an issue.
- **Prefer static dispatch in performance-critical code**; use `dyn Trait` only when required.
- **Design for cache locality**:
  - Data-oriented layouts; minimize pointer chasing.
  - Consider SoA vs AoS based on access patterns.
- **Lock contention is a performance bug**:
  - Keep critical sections small.
  - Prefer read/write separation (`RwLock`) where appropriate.
- **Choose smart pointers intentionally**:
  - `Box<T>` for single-owner heap values / recursion.
  - `Rc<T>` for single-threaded shared ownership; avoid cycles (use `Weak`).
  - `Arc<T>` for cross-thread sharing.
- **Memory profiling discipline**: measure memory growth and allocation hotspots.
- **Benchmarking discipline**: critical hot paths should have micro-benchmarks to catch regressions.
- **Prefer zero-copy** where possible (borrowed parsing, `bytes::Bytes`, `Cow<'_, str>`).
- **Use small-string types** (`smol_str`, `compact_str`) when you have many short strings.
- **Reuse buffers** across iterations/requests to avoid repeated allocations.

## Anti-patterns to avoid
- Premature optimization without profiling
- `.clone()` as a workaround for ownership/borrowing
- Excessive intermediate `collect()` allocations
- “Everything is a `String`” allocation-heavy paths when `&str` suffices
- Rc reference cycles (missing `Weak`)
- Unbounded caches/queues without backpressure/eviction

## MAY (Advanced, gated by measurement + tests)
- **SIMD** (`portable_simd` nightly or carefully chosen intrinsics), with feature gating and scalar fallback parity
- **Unsafe for performance**:
  - Only to remove proven overhead (bounds checks, layout guarantees), with a documented safety proof.
  - Wrap in a safe API.
- **Custom memory layouts** (`repr(C)`, alignment) for interop/cache tuning
- **Branch-free algorithms / loop unrolling** in tight kernels
- **Arenas / bump allocators** for batch allocation + bulk deallocation
- **Memory-mapped files (mmap)** for large read-mostly datasets
- **Object pooling** for expensive allocations
- **Rayon / parallel iterators** where data parallelism is real and measured
- **PGO / LTO / codegen tuning** when the build pipeline supports it

## Experimental (opt-in only)
- See `95_experimental_opt_in.md` (Performance & memory)

## Enforcement (recommended)
- Maintain a small benchmark suite for hot kernels.
- Treat performance regressions as correctness failures where budgets exist.

---

# EXPANDED: Guardrails & Recipes

## Guardrails (Where I Mess Up)

### SIMD — I Don't Know When It's Worth It

**Decision tree**:

| Condition | Use SIMD? |
|-----------|-----------|
| Tight loop over contiguous `[f32]`/`[f64]`/`[u8]` ≥256 elements | Yes |
| Data-parallel (same op on every element) | Yes |
| Branchy logic per element | No (SIMD hates branches) |
| Non-contiguous / pointer-chasing | No |
| < 64 elements | Probably no (setup overhead) |

```rust
// WHEN TO USE: Large contiguous numeric arrays with uniform ops
use std::simd::prelude::*;

fn dot_product_simd(a: &[f32], b: &[f32]) -> f32 {
    let chunks = a.array_chunks::<8>().zip(b.array_chunks::<8>());
    let sum: f32x8 = chunks.fold(f32x8::splat(0.0), |acc, (a, b)| {
        acc + f32x8::from_array(*a) * f32x8::from_array(*b)
    });
    sum.reduce_sum()
}

// WHEN NOT TO USE: Let LLVM auto-vectorize simple loops instead
fn simple_add(a: &mut [f32], b: &[f32]) {
    a.iter_mut().zip(b).for_each(|(a, b)| *a += b);  // LLVM handles this
}
```

**Rule**: Only reach for explicit SIMD when auto-vectorization fails AND profiling shows the loop is hot.

### Custom Allocators — When Arena Makes Sense

**Triggers for arena/bump allocator**:
- Batch of allocations freed together (request scope, parse tree)
- Known allocation lifetime (phase-based processing)
- Allocation-heavy hot loop where malloc is measurable

```rust
// bumpalo crate - simple arena
use bumpalo::Bump;

fn process_batch(items: &[Input]) -> Vec<Output> {
    let arena = Bump::new();  // All allocations freed when arena drops

    let intermediate: Vec<&Node> = items.iter()
        .map(|i| arena.alloc(parse(i)))
        .collect();

    // Process intermediate...
    // Arena drops here, all Nodes freed at once
}
```

**Don't use** for: long-lived data, data that escapes the arena scope, or when normal allocation isn't the bottleneck.

### get_unchecked — The Safety Contract

```rust
// ONLY use when you can PROVE the index is valid
// Document the proof inline

let slice = &data[..];
let len = slice.len();

for i in 0..len {
    // SAFETY: i is in 0..len, slice has length len
    let val = unsafe { slice.get_unchecked(i) };
}

// NEVER use with external/user-provided indices
// NEVER use without a proof comment
```

---

## Recipes

### Pre-Allocation Pattern

```rust
// WRONG: Grow incrementally
let mut results = Vec::new();
for item in items { results.push(process(item)); }

// CORRECT: Pre-allocate
let mut results = Vec::with_capacity(items.len());
for item in items { results.push(process(item)); }

// EVEN BETTER: Collect with size hint
let results: Vec<_> = items.iter().map(process).collect();
```

### Object Pool Pattern

```rust
use parking_lot::Mutex;

pub struct Pool<T> {
    items: Mutex<Vec<T>>,
    factory: fn() -> T,
}

impl<T> Pool<T> {
    pub fn new(factory: fn() -> T, initial: usize) -> Self {
        let items = (0..initial).map(|_| factory()).collect();
        Self { items: Mutex::new(items), factory }
    }

    pub fn acquire(&self) -> PoolGuard<'_, T> {
        let item = self.items.lock().pop().unwrap_or_else(|| (self.factory)());
        PoolGuard { pool: self, item: Some(item) }
    }
}

pub struct PoolGuard<'a, T> { pool: &'a Pool<T>, item: Option<T> }

impl<T> Drop for PoolGuard<'_, T> {
    fn drop(&mut self) {
        if let Some(item) = self.item.take() {
            self.pool.items.lock().push(item);
        }
    }
}

impl<T> std::ops::Deref for PoolGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        // Invariant: PoolGuard holds Some(T) until Drop.
        self.item.as_ref().expect("pool guard always holds an item")
    }
}
```

### SmallVec for Stack-First Collections

```rust
use smallvec::SmallVec;

// Stack-allocate up to 8 items, heap after
type SmallItems = SmallVec<[Item; 8]>;

fn process(items: impl Iterator<Item = Item>) -> SmallItems {
    items.collect()  // No heap if ≤8 items
}
```

### Build-Time Performance Pipeline (Dev Speed vs Release)

```text
Dev iteration (nightly, opt-in): parallel frontend + Cranelift
Release builds: LLVM + (thin) LTO
Production hot paths: PGO, optionally BOLT for critical binaries
```

**Rule**: Use toolchain speedups only when governed by the nightly policy module and pinned toolchains.

## Quick checklist
- Hot paths are profiled before optimization
- Allocation/cloning in hot loops is minimized or justified
- Contention and unbounded growth are avoided with caps/limits
- `unsafe`/SIMD/pooling only after measurements + tests
- Zero-copy / buffer reuse / small-string patterns considered where appropriate

## SIMD Appendix (Portable + Dispatch)

### MUST
- Treat `std::simd` (`portable_simd`) as nightly-only: gate with `cfg` + Cargo features, especially in library crates.
- Keep scalar fallback behavior-equivalent and enabled by default in libraries; SIMD remains opt-in.
- Handle tails with mask-based loads/stores or a scalar remainder loop; never read past bounds.
- Benchmark lane widths per target (`x4`/`x8`/`x16`) instead of assuming wider vectors always win.
- Treat gather/scatter as high-latency paths; prefer contiguous layouts and sequential loads/stores when possible.
- For scatter writes, define overlap behavior explicitly:
  - Preferred: prove/store non-overlapping indices.
  - If overlap can occur, route through a deterministic conflict-resolution path before/around SIMD writes.
- Use detect-once-dispatch-forever for ISA selection (cache kernel pointer/function once; no per-call probing).
- Avoid `#[inline(always)]` on `#[target_feature]` kernels by default; only allow with measured wins and parity tests.

### SHOULD
- Keep SIMD kernels small and branch-light; prefer masks over per-lane branching in hot loops.
- Document dispatch order near the call site (example: AVX2 -> SSE4.2 -> scalar).
- Benchmark dispatch overhead separately from kernel body throughput.

### Quick checklist (SIMD)
- `portable_simd` usage is nightly + feature-gated; scalar fallback is default for library builds
- `portable_simd` path has scalar parity tests
- Tail lengths `0..LANES-1` are covered
- Lane choice is benchmark-backed on target CPUs
- Gather/scatter usage is justified by measured wins and overlap semantics are explicit
- Runtime dispatch is detect-once-dispatch-forever with deterministic scalar fallback
- No blanket `#[inline(always)]` on `#[target_feature]` kernels without evidence
