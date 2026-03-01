//! Invalid typestate: external cluster-state marker must not satisfy sealed bounds.

use semantic_code_dfrr_hnsw::dfrr::search::{BeamWidthSet, SearchPlanBuilder};
use semantic_code_dfrr_hnsw::VectorStore;

struct ExternalCluster;

fn invalid<'a, V: VectorStore>(builder: SearchPlanBuilder<'a, V, ExternalCluster, BeamWidthSet>) {
    let _ = builder;
}

fn main() {}
