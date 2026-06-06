//! All kernel config builders reach the `Build` trait via setter chains.
//!
//! These builders are pure-optional (no `Need` markers) because every field
//! of every config carries a serde default. The pattern's value is version-
//! stable field addition and an ergonomic fluent alternative to struct
//! literals. This test documents that shape at the type level:
//! `Builder::new().setter_a(...).setter_b(...).finish()` must compile.

use semantic_code_dfrr_hnsw::builders::Build;
use semantic_code_dfrr_hnsw::{
    BalanceConstraintBuilder, ClusterRankingConfigBuilder, ClusterRankingStrategy,
    ClusteringAlgorithm, ClusteringConfigBuilder, ConeConfigBuilder, DfrrConfigBuilder,
    DfrrKernelConfigBuilder, DfrrLoopConfigBuilder, DfrrVectorRuntimePathKind, EfSearch,
    FrontierConfigBuilder, LandmarkConfig, LandmarkConfigBuilder, LandmarkUsePolicy, MaxIterations,
    PQBoundConfigBuilder, PQConfigBuilder, PercentileTransportMode, PivotConfigBuilder, PqScoringMode,
    PullPolicy, QueryRankStrategyKind, ShadowPQConfig, ShadowPQConfigBuilder,
};

fn loop_config_builder_chain_compiles() {
    let _ = DfrrLoopConfigBuilder::new()
        .ef_search(EfSearch::DEFAULT)
        .max_iterations(MaxIterations::DEFAULT)
        .pq_scoring_mode(PqScoringMode::Immediate)
        .percentile_transport_mode(PercentileTransportMode::TransportNormalized)
        .landmark_use(LandmarkUsePolicy::Off)
        .build()
        .unwrap_or_else(|e| {
            let _: std::convert::Infallible = e;
            unreachable!();
        });
}

fn kernel_config_builder_chain_compiles() {
    let _ = DfrrKernelConfigBuilder::new()
        .vector_runtime_path(DfrrVectorRuntimePathKind::SegmentedSourceV1)
        .landmark(Some(LandmarkConfig::default()))
        .build()
        .unwrap_or_else(|e| {
            let _: std::convert::Infallible = e;
            unreachable!();
        });
}

fn graph_config_builder_chain_compiles() {
    let _ = DfrrConfigBuilder::new()
        .max_neighbors(32)
        .ef_construction(200)
        .ef_search(50)
        .max_levels(16)
        .build()
        .unwrap_or_else(|_| unreachable!());
}

fn clustering_builder_chain_compiles() {
    let _ = ClusteringConfigBuilder::new()
        .algorithm(ClusteringAlgorithm::KMeansPlusPlus)
        .query_strategy(QueryRankStrategyKind::NearestCentroid)
        .balance_constraint_from_builder(BalanceConstraintBuilder::new().max_imbalance_ratio(2.0))
        .build()
        .unwrap_or_else(|e| {
            let _: std::convert::Infallible = e;
            unreachable!();
        });
}

fn frontier_builder_chain_compiles() {
    let _ = FrontierConfigBuilder::new()
        .bucket_count(8)
        .pull_size(4)
        .pull_policy(PullPolicy::RankMerge)
        .build()
        .unwrap_or_else(|e| {
            let _: std::convert::Infallible = e;
            unreachable!();
        });
}

fn pivot_builder_chain_compiles() {
    let _ = PivotConfigBuilder::new().pivot_count(4).build();
}

fn cone_builder_chain_compiles() {
    let _ = ConeConfigBuilder::new()
        .enabled(false)
        .adaptive(true)
        .build();
}

fn landmark_builder_chain_compiles() {
    let _ = LandmarkConfigBuilder::new()
        .enabled(true)
        .n_landmarks(20)
        .build()
        .unwrap_or_else(|e| {
            let _: std::convert::Infallible = e;
            unreachable!();
        });
}

fn cluster_ranking_builder_chain_compiles() {
    let _ = ClusterRankingConfigBuilder::new()
        .strategy(ClusterRankingStrategy::Off)
        .cluster_budget(None)
        .exploration_floor(1)
        .build()
        .unwrap_or_else(|e| {
            let _: std::convert::Infallible = e;
            unreachable!();
        });
}

fn pq_bound_builder_chain_compiles() {
    let _ = PQBoundConfigBuilder::new()
        .enabled(true)
        .safety_margin(1.0)
        .build();
}

fn pq_config_builder_chain_compiles() {
    let _ = PQConfigBuilder::new()
        .n_sub(48)
        .n_centroids(256)
        .sub_dim(8)
        .build()
        .unwrap_or_else(|e| {
            let _: std::convert::Infallible = e;
            unreachable!();
        });
}

fn shadow_pq_builder_chain_compiles() {
    let base = ShadowPQConfig::for_dimension(384).unwrap_or_else(|_| unreachable!());
    let _ = ShadowPQConfigBuilder::from_config(base)
        .enabled(false)
        .sample_rate(0.5)
        .build()
        .unwrap_or_else(|e| {
            let _: std::convert::Infallible = e;
            unreachable!();
        });
}

fn main() {
    loop_config_builder_chain_compiles();
    kernel_config_builder_chain_compiles();
    graph_config_builder_chain_compiles();
    clustering_builder_chain_compiles();
    frontier_builder_chain_compiles();
    pivot_builder_chain_compiles();
    cone_builder_chain_compiles();
    landmark_builder_chain_compiles();
    cluster_ranking_builder_chain_compiles();
    pq_bound_builder_chain_compiles();
    pq_config_builder_chain_compiles();
    shadow_pq_builder_chain_compiles();
}
