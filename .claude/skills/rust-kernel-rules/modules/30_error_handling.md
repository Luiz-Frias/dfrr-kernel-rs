<!-- Mirror of .cursor/rules/rust/modules/30_error_handling.mdc. Source of truth is the .mdc; do not delete it. -->
# Error Handling

## MUST
- **No `unwrap()` / `expect()` in non-test code**.
- **Never discard errors**: do not ignore `Result` values; either handle, propagate, or log with context.
- **Use `Result<T, E>` for recoverable failures** and propagate with `?`.
- **Use `Option<T>` for absence**; avoid “sentinel” values.
- **Avoid stringly-typed errors**: prefer domain error enums/structs over `String`.
- **Don’t panic for expected failures**:
  - Panics are for programmer errors / violated invariants.
  - Libraries should avoid panicking on inputs/environment.
- **Async tasks must not swallow errors**:
  - If you `spawn`, you must observe/propagate/log task failures.
- **Avoid nested `Result<Option<T>>` unless justified**: prefer a single, clear failure/absence model.

## SHOULD
- **Design error handling as part of API design**:
  - Libraries: prefer typed errors (enums) that allow exhaustive handling.
  - Binaries: dynamic error types can be acceptable at the top-level.
- **Preserve context** at each boundary:
  - Wrap lower-level errors with domain context.
  - Avoid losing causality when mapping errors.
- **Use type-safe conversions** (`From` / `Into`) for clean error propagation across layers.
- **Be performance-conscious on hot paths**:
  - Don’t allocate in error paths unnecessarily.
  - Prefer lightweight error representations where appropriate.

## MAY (Common tools/patterns)
- **`thiserror`** for ergonomic, typed library errors.
- **`anyhow`** for application/binary entrypoints and glue code.
- Error downcasting when recovery depends on a concrete underlying error.
- Error aggregation for batch operations (collect multiple failures).

## Anti-patterns to avoid
- Using `Box<dyn Error>` at public library boundaries when a specific error model is practical
- Returning `String`/`&'static str` as errors in non-trivial code
- “Panic as control flow”
- Ignoring status/semantic meaning at boundaries (e.g., mapping everything to one opaque error)

## Experimental (opt-in only)
- See `95_experimental_opt_in.md` (Error handling)

## Enforcement (recommended)
- Treat unused `Result` warnings as errors.
- Add tests that assert error variants + context at key boundaries.

---

# EXPANDED: Guardrails & Recipes

## Guardrails (Where I Mess Up)

### anyhow vs thiserror vs error-stack — Decision Tree

| Context | Use | Why |
|---------|-----|-----|
| Library public API | `thiserror` | Callers need typed errors |
| Binary/CLI | `anyhow` | Convenience, context chaining |
| Complex debugging needs | `error-stack` | Rich context, attachments |
| Hot path | Custom lightweight enum | No allocation |

```rust
// I default to anyhow everywhere - WRONG for libraries
// Library: thiserror
#[derive(Debug, thiserror::Error)]
pub enum ParseError {
    #[error("invalid token at {0}")]
    InvalidToken(usize),
    #[error("unexpected EOF")]
    UnexpectedEof,
}

// Binary: anyhow
fn main() -> anyhow::Result<()> {
    let config = load_config().context("failed to load config")?;
    Ok(())
}

// Complex tracing: error-stack
use error_stack::{Report, ResultExt};

fn process() -> Result<(), Report<ProcessError>> {
    parse_input()
        .change_context(ProcessError::Parse)
        .attach_printable("while processing user request")?;
    Ok(())
}
```

### JoinError Handling — I Forget Tasks Can Panic

```rust
// WRONG: Ignore JoinError
let result = tokio::spawn(work()).await.unwrap();

// CORRECT: Handle panic vs cancellation
let handle = tokio::spawn(work());
match handle.await {
    Ok(result) => handle_result(result),
    Err(e) if e.is_panic() => {
        // Task panicked - log and recover
        tracing::error!("task panicked: {:?}", e.into_panic());
    }
    Err(e) if e.is_cancelled() => {
        // Task was cancelled - usually fine
        tracing::debug!("task cancelled");
    }
    Err(e) => {
        // Shouldn't happen, but handle gracefully
        tracing::error!("task failed: {e}");
    }
}
```

### Error Context — I Lose Causality

```rust
// WRONG: Maps away the original error
fs::read(path).map_err(|_| MyError::ReadFailed)?;

// CORRECT: Preserve cause with context
fs::read(path)
    .map_err(|e| MyError::ReadFailed { path: path.clone(), source: e })?;

// OR with anyhow
fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
```

---

## Recipes

### Typed Error Enum (Library Pattern)

```rust
#[derive(Debug, thiserror::Error)]
pub enum ServiceError {
    #[error("not found: {0}")]
    NotFound(String),

    #[error("validation failed: {0}")]
    Validation(String),

    #[error("database error")]
    Database(#[from] sqlx::Error),

    #[error("internal error")]
    Internal(#[source] anyhow::Error),
}

// Conversion from internal errors
impl From<anyhow::Error> for ServiceError {
    fn from(e: anyhow::Error) -> Self {
        Self::Internal(e)
    }
}
```

### error-stack Pattern (Rich Context)

```rust
use error_stack::{Report, ResultExt, Context};

#[derive(Debug)]
struct ProcessingError;
impl Context for ProcessingError {}
impl std::fmt::Display for ProcessingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("processing failed")
    }
}

fn process(id: u64) -> Result<Output, Report<ProcessingError>> {
    let data = fetch(id)
        .change_context(ProcessingError)
        .attach_printable_lazy(|| format!("fetching id={id}"))?;

    let parsed = parse(&data)
        .change_context(ProcessingError)
        .attach_printable("during parsing")?;

    Ok(parsed)
}
```

### Result Extension for Logging

```rust
trait ResultExt<T, E> {
    fn log_err(self) -> Result<T, E>;
}

impl<T, E: std::fmt::Debug> ResultExt<T, E> for Result<T, E> {
    fn log_err(self) -> Result<T, E> {
        if let Err(ref e) = self {
            tracing::error!(?e, "operation failed");
        }
        self
    }
}

// Usage
let result = do_thing().log_err()?;
```

## Quick checklist
- All errors are handled or propagated with context
- Libraries use typed errors; binaries can use `anyhow` at the top level
- No `unwrap`/`expect` in non-test code; panics only for invariants
- Async task failures are observed and logged or propagated
