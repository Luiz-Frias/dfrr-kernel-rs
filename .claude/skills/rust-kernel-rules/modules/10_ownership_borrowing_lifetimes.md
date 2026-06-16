<!-- Mirror of .cursor/rules/rust/modules/10_ownership_borrowing_lifetimes.mdc. Source of truth is the .mdc; do not delete it. -->
# Ownership, Borrowing & Lifetimes

## MUST
- **Use move semantics by default**: design APIs around ownership transfer; don’t hide ownership moves behind incidental clones.
- **Borrowing rules are design constraints, not obstacles**:
  - Use `&T` for shared read access.
  - Use `&mut T` for exclusive write access.
  - Prefer designs where aliasing/mutation rules are obvious from the signature.
- **Avoid interior mutability abuse**: `Cell`/`RefCell`/`UnsafeCell` are for *specific* patterns; if you reach for them broadly, the design likely needs refactoring.
- **Avoid reference-heavy structs**: don’t store references in structs unless there’s a proven need; excessive lifetimes usually indicate an API boundary problem.
- **Don’t “clone to satisfy the borrow checker.”** If the borrow checker complains, first attempt to change ownership boundaries (split structs, shorten borrows, move values, restructure scopes).

## SHOULD
- **Lean on lifetime elision**; add explicit lifetimes only when the compiler can’t infer what you intend.
- **Use reborrowing intentionally** (especially when passing `&mut T` down the stack without moving the reference).
- **Use `Copy` for small, stack-only value types** where bitwise copying is correct and beneficial.
- **Be aware of move costs**: moving large structs can be expensive; consider `Box`, `Arc`, or restructured data layout for frequently-moved large values.

## Anti-patterns to avoid
- **Fighting the borrow checker**: cloning, `Rc<RefCell<_>>` everywhere, or contorting control-flow instead of fixing ownership.
- **Excessive lifetime annotations**: complex lifetime graphs where owned data (or `Arc`) is simpler.
- **Borrowing when ownership transfer is better**: single-use temporaries often read clearer as owned.
- **Lifetime proliferation in structs**: lifetime-parameter explosion is usually architectural smell.
- **Premature lifetime “optimization”**: do not sacrifice ergonomics for theoretical wins—profile first.

## MAY (Advanced, with clear motivation)
- **HRTBs**: `for<'a>` bounds for lifetime-polymorphic APIs (e.g., closure traits).
- **Phantom lifetimes**: `PhantomData<&'a T>` to model variance/borrowing without storing references.
- **Variance-aware API design**: covariant/contravariant/invariant lifetimes in generics.
- **NLL-aware borrowing**: take advantage of non-lexical lifetimes by limiting borrow scopes.
- **Arena allocation patterns**: bump/arena allocators for bulk deallocation and short-lived graphs.
- **Pin for self-referential/state-machine types**: `Pin<Box<_>>` and careful pin-invariant APIs.
- **Lifetime-parameterized state machines**: type-state patterns that encode borrow-valid transitions.

## Experimental (opt-in only)
- See `95_experimental_opt_in.md` (Ownership & lifetimes)

## Enforcement (recommended)
- Prefer designs where misuse fails to compile (ownership as API).
- Add small unit tests that exercise ownership boundaries (especially around arenas/pinning).

## Quick checklist
- Ownership boundaries are explicit in signatures (move/borrow intent is clear)
- No clone-to-satisfy-borrow-checker; refactor ownership instead
- References in structs are justified; lifetimes are minimal
- Interior mutability is local and narrowly scoped
