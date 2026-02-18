//! Invalid typestate: finalize before search must not compile.

use semantic_code_dfrr_hnsw::dfrr::search::{DfrrSearchPlan, ReadyToSearch};
use semantic_code_dfrr_hnsw::VectorStore;

fn invalid<'a, V: VectorStore>(plan: DfrrSearchPlan<'a, V, ReadyToSearch>) {
    let _ = plan.finalize();
}

fn main() {}
