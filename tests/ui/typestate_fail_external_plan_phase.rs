//! Invalid typestate: external plan phases must not satisfy sealed bounds.

use semantic_code_dfrr_hnsw::dfrr::search::DfrrSearchPlan;
use semantic_code_dfrr_hnsw::VectorStore;

struct ExternalPhase;

fn invalid<'a, V: VectorStore>(plan: DfrrSearchPlan<'a, V, ExternalPhase>) {
    let _ = plan;
}

fn main() {}
