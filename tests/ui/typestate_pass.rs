//! Valid typestate transitions compile.

use semantic_code_dfrr_hnsw::dfrr::search::{
    BeamWidthSet, DfrrSearchPlan, QueryClusterSet, ReadyToRerank, ReadyToSearch,
    SearchPlanBuilder,
};
use semantic_code_dfrr_hnsw::VectorStore;

fn accepts_build<'a, V: VectorStore>(builder: SearchPlanBuilder<'a, V, QueryClusterSet, BeamWidthSet>) {
    let _ = builder.build();
}

fn accepts_run_search<'a, V: VectorStore>(plan: DfrrSearchPlan<'a, V, ReadyToSearch>) {
    let _ = plan.run_search();
}

fn accepts_finalize<'a, V: VectorStore>(plan: DfrrSearchPlan<'a, V, ReadyToRerank>) {
    let _ = plan.finalize();
}

fn main() {}
