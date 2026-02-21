//! Minimal harness for debugging the DFRR kernel search data flow.
//!
//! Exercises: DfrrKernel::search → ensure_ready → build_dfrr_state →
//! dfrr_search_with_strategy → VectorSearchOutput (with KernelSearchStats).
//!
//! Run: `cargo build --example debug_search_flow`
//! Debug: load the binary into ferroscope and set breakpoints.

use semantic_code_dfrr_hnsw::DfrrKernel;
use semantic_code_vector::{
    HnswParams, VectorIndex, VectorKernel, VectorKernelKind, VectorRecord, VectorSearchBackend,
};

fn main() {
    // 1. Create the DFRR kernel.
    let kernel = DfrrKernel::with_defaults();

    // 2. Build a small index with 4 vectors.
    let mut index =
        VectorIndex::new(2, HnswParams::default()).expect("failed to create VectorIndex");

    index
        .insert(vec![
            VectorRecord {
                id: "a".into(),
                vector: vec![1.0, 0.0],
            },
            VectorRecord {
                id: "b".into(),
                vector: vec![0.0, 1.0],
            },
            VectorRecord {
                id: "c".into(),
                vector: vec![0.9, 0.1],
            },
            VectorRecord {
                id: "d".into(),
                vector: vec![0.3, 0.7],
            },
        ])
        .expect("failed to insert records");

    // 3. Search — this is the full data-flow path we want to trace.
    let query = &[0.95_f32, 0.05];
    let results = kernel
        .search(&index, query, 2, VectorSearchBackend::F32Hnsw)
        .expect("search failed");

    // 4. Print stats to verify propagation.
    println!("kernel:     {:?}", results.stats.kernel);
    println!("expansions: {:?}", results.stats.expansions);
    println!("matches:    {}", results.matches.len());
    for m in &results.matches {
        println!("  id={} score={:.4}", m.id, m.score);
    }

    // 5. Assertions (same as test — crash if data flow is broken).
    assert_eq!(results.stats.kernel, VectorKernelKind::Dfrr);
    assert!(
        results.stats.expansions.is_some(),
        "expansions must be Some"
    );
    assert!(results.stats.expansions > Some(0), "expansions must be > 0");
    println!("\nAll stats assertions passed.");
}
