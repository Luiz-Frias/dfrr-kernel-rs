//! Invalid typestate: build before query-cluster resolution must not compile.

use semantic_code_dfrr_hnsw::dfrr::search::{BeamWidthSet, QueryClusterUnset, SearchPlanBuilder};
use semantic_code_dfrr_hnsw::VectorStore;

fn invalid<'a, V: VectorStore>(builder: SearchPlanBuilder<'a, V, QueryClusterUnset, BeamWidthSet>) {
    let _ = builder.build();
}

fn main() {}
