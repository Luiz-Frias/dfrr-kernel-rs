//! Raw-primitive setters on config builders return `Result`, not `Self`.
//!
//! `DfrrLoopConfigBuilder::ef_search_raw`, `max_iterations_raw`, and
//! `bq1_threshold_raw` tunnel user-supplied primitives through the
//! underlying newtype's `TryFrom`. They MUST NOT silently swallow
//! validation failures, so their return type is
//! `Result<Self, DfrrLoopConfigError>`.
//!
//! This test verifies that misusing a raw setter as if it were an
//! infallible chained setter is a compile error — callers must handle
//! the fallibility via `?` or explicit match.

use semantic_code_dfrr_hnsw::DfrrLoopConfigBuilder;

fn chained_raw_setter_rejects_direct_method_call() {
    // Error: `ef_search_raw(u32)` returns `Result<_, _>`, not `Self`.
    // Attempting to call a builder method directly on the return value
    // without unwrapping the `Result` first must fail to compile.
    let _ = DfrrLoopConfigBuilder::new().ef_search_raw(64).finish();
}

fn main() {}
