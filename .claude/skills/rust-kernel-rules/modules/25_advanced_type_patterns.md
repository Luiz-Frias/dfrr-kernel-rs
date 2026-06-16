<!-- Mirror of .cursor/rules/rust/modules/25_advanced_type_patterns.mdc. Source of truth is the .mdc; do not delete it. -->
# 25 · Advanced Type Patterns

## Triggers (When to Reach for These)

| Signal | Pattern | Quick Reference |
|--------|---------|-----------------|
| "Return reference borrowing from `&self`" | GAT | `type Item<'a> where Self: 'a` |
| "Array size known at compile time" | Const generic | `fn f<const N: usize>(arr: [T; N])` |
| "Compute a value at compile time inside an expression" | Inline const | `const { N * 2 }` |
| "Prevent external trait impls" | Sealed trait | Private supertrait in private mod |
| "Type-level state with zero runtime cost" | ZST + PhantomData | `PhantomData<State>` |
| "Wrap primitive for type safety" | Newtype | `struct Id(u64)` |

---

## Guardrails (Where I Mess Up)

### Variance — I Misapply This

`&'a T` is covariant (can shorten `'a`). `&'a mut T` is **invariant** (cannot change `'a`).

```rust
// If struct holds &mut, it's invariant. If that breaks your API, rethink ownership.
struct Bad<'a, T>(&'a mut T);   // Invariant in 'a
struct Good<'a, T>(&'a T);      // Covariant in 'a
```

### Sealed Trait — The Idiom

```rust
mod private { pub trait Sealed {} }
pub trait Public: private::Sealed { fn method(&self); }
impl private::Sealed for MyType {}
impl Public for MyType { fn method(&self) {} }
```

### GATs — Concrete Pattern

```rust
trait LendingIterator {
    type Item<'a> where Self: 'a;
    fn next(&mut self) -> Option<Self::Item<'_>>;
}
```

**Don't use** if `Item` doesn't borrow from `self`—regular associated types are simpler.

### Never Type (`!`) — Readiness

Use `!` to express diverging paths and impossible error cases, rather than relying on implicit
coercions to `()`.

```rust
fn abort(msg: &str) -> ! {
    panic!("{msg}");
}

fn parse() -> Result<u32, !> {
    Ok(42)
}
```

**Rule**: Avoid “never-to-unit” fallback where it hides control-flow mistakes; keep `!` explicit.

---

## Recipes (see separate files for full examples)

- **Typestate builder**: See `35_state_machines_builders.md`
- **Witness/proof types**: witness pattern *(create reference if needed)*
- **HRTBs**: `F: for<'a> Fn(&'a T) -> &'a T` — use when closure must work for ANY lifetime

---

## Advanced (Opt-In Only)

<details>
<summary>PhantomData Variance Control</summary>

```rust
use std::marker::PhantomData;

struct Covariant<'a, T>(PhantomData<&'a T>);      // Covariant in 'a and T
struct Contravariant<'a, T>(PhantomData<fn(&'a T)>); // Contravariant
struct Invariant<'a, T>(PhantomData<fn(&'a T) -> &'a T>); // Invariant
```
</details>

<details>
<summary>Const Generic Limitations</summary>

- No arithmetic: `[T; N + 1]` unstable
- No complex expressions in const position
- Stick to simple `const N: usize` for array sizes
</details>

<details>
<summary>Inline Const Notes</summary>

- Use `const { ... }` for small, compile-time computations inside expressions.
- Keep the body simple; if it grows, prefer an associated const or a `const fn`.
</details>

## Quick checklist
- Use GATs only when `Item` truly borrows from `self`
- Prefer associated types over extra generics when the type is unique
- Keep variance explicit; avoid `&mut` in public structs unless invariance is intended
- Use sealed traits to control external impls and preserve invariants
