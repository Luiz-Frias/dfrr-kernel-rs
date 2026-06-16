<!-- Mirror of .cursor/rules/rust/modules/15_modern_stdlib.mdc. Source of truth is the .mdc; do not delete it. -->
# 15 · Modern Stdlib

> These replace older patterns. Prefer stdlib over external crates when available.

## Quick Reference

| Old Pattern | New Stdlib | Use When |
|-------------|------------|----------|
| `lazy_static!` | `std::sync::LazyLock` | Global static with init |
| `once_cell::sync::Lazy` | `std::sync::LazyLock` | Same |
| `once_cell::sync::OnceCell` | `std::sync::OnceLock` | One-time init, explicit |
| `once_cell::unsync::OnceCell` | `std::cell::OnceCell` | Single-threaded one-time init |
| `once_cell::unsync::Lazy` | `std::cell::LazyCell` | Single-threaded lazy |
| Manual `MaybeUninit` + init | `OnceLock::get_or_init` | Safe one-time init |

---

## Patterns

### LazyLock — Global Statics with Init

```rust
use std::collections::HashMap;
use std::sync::LazyLock;

// Replace lazy_static! with this
static DEFAULTS: LazyLock<Config> = LazyLock::new(Config::default);

static LUT: LazyLock<HashMap<&'static str, u32>> = LazyLock::new(|| {
    HashMap::from([("alpha", 1), ("beta", 2)])
});

fn use_config() {
    let c = &*DEFAULTS;  // Initialized on first access
}
```

### OnceLock — Explicit One-Time Init

```rust
use std::sync::OnceLock;

static DB_POOL: OnceLock<Pool> = OnceLock::new();

fn init_db(url: &str) -> Result<(), InitError> {
    let pool = Pool::connect(url)?;
    DB_POOL.set(pool).map_err(|_| InitError::AlreadyInitialized)
}

fn get_db() -> Result<&'static Pool, InitError> {
    DB_POOL.get().ok_or(InitError::NotInitialized)
}
```

**Use `OnceLock` over `LazyLock` when**: init requires runtime values (not just const expressions).

### OnceLock + Function Pointer — Detect Once, Dispatch Forever

```rust
use std::sync::OnceLock;

type Kernel = fn(&[f32], &[f32]) -> f32;
static DOT_KERNEL: OnceLock<Kernel> = OnceLock::new();

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let kernel = DOT_KERNEL.get_or_init(select_dot_kernel);
    kernel(a, b)
}
```

Use this pattern for runtime SIMD dispatch selection so feature detection is done once, not inside hot loops.

### OnceCell (unsync) — Single-Threaded

```rust
use std::cell::OnceCell;

struct Parser {
    cache: OnceCell<ParsedData>,
}

impl Parser {
    fn get_or_parse(&self, input: &str) -> &ParsedData {
        self.cache.get_or_init(|| expensive_parse(input))
    }
}
```

### LazyCell — Single-Threaded Lazy

```rust
use std::cell::LazyCell;

struct Processor {
    // Initialized on first access, single-threaded only
    compiled: LazyCell<CompiledExpr>,
}
```

---

## Migration Checklist

```rust
// Before (external crate)
use lazy_static::lazy_static;
lazy_static! { static ref FOO: Foo = Foo::new(); }

// After (stdlib)
use std::sync::LazyLock;
static FOO: LazyLock<Foo> = LazyLock::new(Foo::new);

// Before
use once_cell::sync::OnceCell;

// After
use std::sync::OnceLock;
```

**Note**: Check your MSRV for `LazyLock`, `OnceLock`, and `LazyCell`. If unavailable, use `once_cell`/`lazy_static` with the same ownership rules.
`std::simd` (`portable_simd`) is still nightly-only policy in this repo and is not part of this stable-stdlib migration guidance.

---

## Recent Stdlib Additions (1.92+)

> Use when MSRV allows; prefer std over external crates.

### `MaybeUninit` Slice APIs
Use the safe slice helpers instead of manual pointer arithmetic.

```rust
use std::mem::MaybeUninit;

let mut buf: [MaybeUninit<u8>; 128] = [MaybeUninit::uninit(); 128];
let (init, uninit) = buf.split_at_mut(64);

// Initialize part, then assume-init for the initialized prefix only.
for (i, slot) in init.iter_mut().enumerate() {
    slot.write(i as u8);
}
let initialized = unsafe { MaybeUninit::slice_assume_init_ref(init) };
```

### `VecDeque::pop_front_if` / `pop_back_if`
Use conditional pops instead of peek + pop.

```rust
use std::collections::VecDeque;

let mut q = VecDeque::from([1, 2, 3]);
q.pop_front_if(|v| *v == 1);
```

### `fmt::from_fn`
Build lightweight formatters without newtypes.

```rust
use std::fmt;

let value = 42;
let rendered = format!("{}", fmt::from_fn(|f| write!(f, "value={value}")));
```

## Quick checklist
- Prefer `LazyLock`/`OnceLock`/`LazyCell` over external crates when MSRV allows
- Use `OnceLock::set` or explicit init to surface errors instead of hiding them
- Avoid `LazyLock` when init needs runtime input; use `OnceLock` + init function
- Single-threaded initialization uses `std::cell::OnceCell`/`LazyCell`, not sync types
- Use `OnceLock`/`LazyLock` for detect-once-dispatch-forever patterns when runtime dispatch is required
