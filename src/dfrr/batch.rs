//! Bounded producer/consumer helpers for segment-batch scoring.
//!
//! This module adds the composable primitive requested for the segmented
//! vector runtime: a bounded queue between a producer that emits per-segment
//! batches and a consumer that scores those batches with `rayon`.

use crate::dfrr::distance::cosine_distance_from_components;
use crate::types::NodeId;
use crate::vectors::{SegmentedFloatVectors, VectorStore};
use crossbeam_channel::{Receiver, Sender, bounded};
use rayon::prelude::*;
use thiserror::Error;

/// Configuration for the bounded segment-batch pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentBatchPipelineConfig {
    /// Maximum number of in-flight batches in the queue.
    pub channel_capacity: usize,
}

impl SegmentBatchPipelineConfig {
    /// Default bounded queue capacity.
    pub const DEFAULT_CHANNEL_CAPACITY: usize = 4;
}

impl Default for SegmentBatchPipelineConfig {
    fn default() -> Self {
        Self {
            channel_capacity: Self::DEFAULT_CHANNEL_CAPACITY,
        }
    }
}

/// One batch of logical nodes expected to live in the same physical segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentScoreBatch {
    /// Physical segment shared by every node in the batch.
    pub segment_id: crate::SegmentId,
    /// Logical nodes to score.
    pub nodes: Vec<NodeId>,
}

/// Scored result for one node emitted by the batch pipeline.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentScore {
    /// Logical node id.
    pub node: NodeId,
    /// Cosine distance from the query to this node.
    pub distance: f32,
}

/// Errors emitted by the segment-batch pipeline.
#[derive(Debug, Error, PartialEq)]
pub enum SegmentBatchPipelineError {
    /// Queue capacity must be greater than zero.
    #[error("segment batch channel capacity must be greater than zero (got {capacity})")]
    InvalidChannelCapacity {
        /// Invalid configured capacity.
        capacity: usize,
    },
    /// Query dimension does not match the vector store.
    #[error("query dimension mismatch: expected {expected}, found {found}")]
    DimensionMismatch {
        /// Expected dimension.
        expected: usize,
        /// Provided query dimension.
        found: usize,
    },
    /// Query has zero or non-finite norm.
    #[error("query vector has zero or non-finite norm")]
    InvalidQueryVector,
    /// Segment batch references a node that resolves to a different segment.
    #[error(
        "batch node segment mismatch for node={node}: expected segment {expected_segment}, found {found_segment}"
    )]
    BatchNodeSegmentMismatch {
        /// Node that mismatched.
        node: u32,
        /// Segment declared by the batch.
        expected_segment: u32,
        /// Actual segment resolved from the manifest.
        found_segment: u32,
    },
    /// Channel closed unexpectedly.
    #[error("segment batch pipeline channel closed during {stage}")]
    ChannelClosed {
        /// Pipeline stage that observed the closed channel.
        stage: &'static str,
    },
    /// Producer thread panicked.
    #[error("segment batch producer thread panicked")]
    ProducerPanicked,
    /// Underlying vector storage failed.
    #[error(transparent)]
    VectorStore(#[from] crate::VectorStoreError),
}

/// Build a bounded sender/receiver pair for segment batches.
pub fn bounded_batch_channel(
    config: SegmentBatchPipelineConfig,
) -> Result<(Sender<SegmentScoreBatch>, Receiver<SegmentScoreBatch>), SegmentBatchPipelineError> {
    if config.channel_capacity == 0 {
        return Err(SegmentBatchPipelineError::InvalidChannelCapacity {
            capacity: config.channel_capacity,
        });
    }
    Ok(bounded(config.channel_capacity))
}

/// Score a sequence of segment batches with bounded producer/consumer handoff.
pub fn score_segment_batches(
    vectors: &SegmentedFloatVectors,
    query: &[f32],
    batches: &[SegmentScoreBatch],
    config: SegmentBatchPipelineConfig,
) -> Result<Vec<SegmentScore>, SegmentBatchPipelineError> {
    if query.len() != vectors.dimension() {
        return Err(SegmentBatchPipelineError::DimensionMismatch {
            expected: vectors.dimension(),
            found: query.len(),
        });
    }

    let mut query_norm_sq = 0.0_f32;
    for value in query {
        query_norm_sq += value * value;
    }
    if !query_norm_sq.is_finite() || query_norm_sq <= 0.0 {
        return Err(SegmentBatchPipelineError::InvalidQueryVector);
    }

    let (tx, rx) = bounded_batch_channel(config)?;

    std::thread::scope(
        |scope| -> Result<Vec<SegmentScore>, SegmentBatchPipelineError> {
            let producer_tx = tx.clone();
            let producer = scope.spawn(move || -> Result<(), SegmentBatchPipelineError> {
                for batch in batches {
                    producer_tx
                        .send(batch.clone())
                        .map_err(|_| SegmentBatchPipelineError::ChannelClosed { stage: "send" })?;
                }
                Ok(())
            });
            drop(tx);

            let mut scored = Vec::new();
            while let Ok(batch) = rx.recv() {
                let mut batch_scores = batch
                    .nodes
                    .par_iter()
                    .map(|&node| {
                        let address = vectors.node_address(node)?;
                        if address.segment_id != batch.segment_id {
                            return Err(SegmentBatchPipelineError::BatchNodeSegmentMismatch {
                                node: node.as_u32(),
                                expected_segment: batch.segment_id.as_u32(),
                                found_segment: address.segment_id.as_u32(),
                            });
                        }
                        let vector = match vectors.vector_slice(node)? {
                            crate::StoredVectorSlice::F32(values) => values,
                            crate::StoredVectorSlice::U8(_) => {
                                return Err(SegmentBatchPipelineError::VectorStore(
                                    crate::VectorStoreError::UnsupportedBackend {
                                        operation: "score_segment_batches_expected_f32",
                                    },
                                ));
                            },
                        };
                        Ok(SegmentScore {
                            node,
                            distance: cosine_distance_from_components(query, query_norm_sq, vector),
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                scored.append(&mut batch_scores);
            }

            producer
                .join()
                .map_err(|_| SegmentBatchPipelineError::ProducerPanicked)??;
            Ok(scored)
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SegmentId;
    use crate::vectors::{Float32Vectors, SegmentedFloatVectors, VectorStore};

    fn node(raw: u32) -> Result<NodeId, SegmentBatchPipelineError> {
        NodeId::new(raw)
            .map_err(crate::VectorStoreError::from)
            .map_err(SegmentBatchPipelineError::from)
    }

    #[test]
    fn bounded_batch_channel_rejects_zero_capacity() {
        let error = bounded_batch_channel(SegmentBatchPipelineConfig {
            channel_capacity: 0,
        });
        assert!(matches!(
            error,
            Err(SegmentBatchPipelineError::InvalidChannelCapacity { capacity: 0 })
        ));
    }

    #[test]
    fn bounded_batch_channel_applies_backpressure() -> Result<(), SegmentBatchPipelineError> {
        let (tx, _rx) = bounded_batch_channel(SegmentBatchPipelineConfig {
            channel_capacity: 1,
        })?;
        tx.try_send(SegmentScoreBatch {
            segment_id: SegmentId::new(0).map_err(crate::VectorStoreError::from)?,
            nodes: vec![node(0)?],
        })
        .map_err(|_| SegmentBatchPipelineError::ChannelClosed {
            stage: "try_send_first",
        })?;

        let result = tx.try_send(SegmentScoreBatch {
            segment_id: SegmentId::new(0).map_err(crate::VectorStoreError::from)?,
            nodes: vec![node(1)?],
        });
        assert!(matches!(
            result,
            Err(crossbeam_channel::TrySendError::Full(_))
        ));
        Ok(())
    }

    #[test]
    fn score_segment_batches_matches_direct_scoring() -> Result<(), SegmentBatchPipelineError> {
        let legacy = Float32Vectors::from_f32(&[
            vec![1.0_f32, 0.0_f32],
            vec![0.0_f32, 1.0_f32],
            vec![0.5_f32, 0.5_f32],
        ])
        .map_err(SegmentBatchPipelineError::from)?;
        let segmented = SegmentedFloatVectors::from_legacy_contiguous(&legacy, &[2, 1])
            .map_err(SegmentBatchPipelineError::from)?;
        let query = [1.0_f32, 0.0_f32];
        let scores = score_segment_batches(
            &segmented,
            &query,
            &[
                SegmentScoreBatch {
                    segment_id: SegmentId::new(0).map_err(crate::VectorStoreError::from)?,
                    nodes: vec![node(0)?, node(1)?],
                },
                SegmentScoreBatch {
                    segment_id: SegmentId::new(1).map_err(crate::VectorStoreError::from)?,
                    nodes: vec![node(2)?],
                },
            ],
            SegmentBatchPipelineConfig {
                channel_capacity: 1,
            },
        )?;

        let direct = [node(0)?, node(1)?, node(2)?]
            .into_iter()
            .map(|node| {
                let vector = match segmented.vector_slice(node)? {
                    crate::StoredVectorSlice::F32(values) => values,
                    crate::StoredVectorSlice::U8(_) => {
                        return Err(SegmentBatchPipelineError::VectorStore(
                            crate::VectorStoreError::UnsupportedBackend {
                                operation: "direct_segment_score_expected_f32",
                            },
                        ));
                    },
                };
                Ok(SegmentScore {
                    node,
                    distance: cosine_distance_from_components(&query, 1.0, vector),
                })
            })
            .collect::<Result<Vec<_>, SegmentBatchPipelineError>>()?;

        assert_eq!(scores, direct);
        Ok(())
    }
}
