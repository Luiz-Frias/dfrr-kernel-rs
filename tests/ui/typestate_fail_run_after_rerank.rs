//! Invalid typestate: rerank phase cannot run search again.

use semantic_code_dfrr_hnsw::dfrr::search::{DfrrSearchPlan, ReadyToRerank};
use semantic_code_dfrr_hnsw::VectorStore;

fn invalid<'a, V: VectorStore>(plan: DfrrSearchPlan<'a, V, ReadyToRerank>) {
    let _ = plan.run_search();
}

fn main() {}
