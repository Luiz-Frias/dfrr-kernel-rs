//! PQ tightness report and decision gate.
//!
//! The shadow PQ collector accumulates `(true_distance, pq_distance)` pairs
//! and produces a [`PQTightnessReport`] with percentile statistics. The report
//! drives the Phase 09 decision gate via [`PQDecision`].

use serde::{Deserialize, Serialize};

/// Minimum samples required for a statistically reliable decision.
const MIN_SAMPLES_FOR_DECISION: usize = 500;

/// Decision gate output based on shadow PQ tightness measurements.
///
/// Thresholds are applied to the median UB ratio (`pq_distance / true_distance`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PQDecision {
    /// `median_ratio < 1.5` — Full PQ integration (Phase 09A).
    Integrate,
    /// `1.5 <= median_ratio < 2.5` — PQ intra-cluster + cone cross-cluster (Phase 09B).
    Partial,
    /// `median_ratio >= 2.5` — Skip PQ bounds, rank-based sufficient (Phase 09C).
    Skip,
    /// Insufficient samples for a reliable decision.
    Insufficient,
}

/// Per-category percentile statistics for UB ratio.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RatioStats {
    /// Number of observations in this category.
    pub count: usize,
    /// Median UB ratio.
    pub median: f32,
    /// 95th percentile UB ratio.
    pub p95: f32,
    /// 99th percentile UB ratio.
    pub p99: f32,
}

impl RatioStats {
    /// Build statistics from a mutable slice of ratios. Sorts in place.
    pub(crate) fn from_ratios(ratios: &mut [f32]) -> Self {
        let count = ratios.len();
        if count == 0 {
            return Self {
                count: 0,
                median: 0.0,
                p95: 0.0,
                p99: 0.0,
            };
        }

        ratios.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        Self {
            count,
            median: percentile(ratios, 500),
            p95: percentile(ratios, 950),
            p99: percentile(ratios, 990),
        }
    }
}

/// PQ tightness report with percentile statistics.
///
/// Built by [`ShadowPQCollector::report`](super::shadow::ShadowPQCollector::report).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PQTightnessReport {
    /// Total observations collected.
    pub sample_count: usize,
    /// Overall ratio statistics (all observations).
    pub overall: RatioStats,
    /// Intra-cluster observations (candidate in same cluster as query).
    pub intra_cluster: RatioStats,
    /// Cross-cluster observations (candidate in different cluster from query).
    pub cross_cluster: RatioStats,
    /// Embedding model identifier, if known.
    pub embedding_model: Option<String>,
}

impl PQTightnessReport {
    /// Evaluate the decision gate based on overall median ratio.
    #[must_use]
    pub fn decision(&self) -> PQDecision {
        if self.sample_count < MIN_SAMPLES_FOR_DECISION {
            return PQDecision::Insufficient;
        }

        let median = self.overall.median;
        if median < 1.5 {
            PQDecision::Integrate
        } else if median < 2.5 {
            PQDecision::Partial
        } else {
            PQDecision::Skip
        }
    }

    /// Minimum sample count for a valid decision.
    #[must_use]
    pub const fn min_samples_for_decision() -> usize {
        MIN_SAMPLES_FOR_DECISION
    }

    /// Persist this report as JSON to the given directory.
    ///
    /// Writes `pq_tightness_report.json` into `dir` atomically by writing to a
    /// temporary file first and then renaming it. Creates the directory if it
    /// does not exist.
    ///
    /// # Errors
    ///
    /// Returns an IO-wrapped error if directory creation, file write, or rename fails.
    pub fn persist_to_dir(&self, dir: &std::path::Path) -> Result<(), PQReportPersistError> {
        std::fs::create_dir_all(dir).map_err(|e| PQReportPersistError::Io {
            path: dir.to_path_buf(),
            source: e,
        })?;
        let final_path = dir.join(PQ_REPORT_FILE_NAME);
        let temp_path = dir.join(format!("{PQ_REPORT_FILE_NAME}.tmp"));
        let json =
            serde_json::to_string_pretty(self).map_err(|e| PQReportPersistError::Serialize {
                reason: e.to_string(),
            })?;
        std::fs::write(&temp_path, json).map_err(|e| PQReportPersistError::Io {
            path: temp_path.clone(),
            source: e,
        })?;
        std::fs::rename(&temp_path, &final_path).map_err(|e| PQReportPersistError::Io {
            path: final_path,
            source: e,
        })
    }

    /// Load a previously persisted report from the given directory.
    ///
    /// Returns `Ok(None)` if the report file does not exist.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the file fails for any reason other than
    /// the file not being present, or if the file contains invalid JSON.
    pub fn load_from_dir(dir: &std::path::Path) -> Result<Option<Self>, PQReportPersistError> {
        let path = dir.join(PQ_REPORT_FILE_NAME);
        let json = match std::fs::read_to_string(&path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(PQReportPersistError::Io { path, source: e });
            },
        };
        let report =
            serde_json::from_str(&json).map_err(|e| PQReportPersistError::Deserialize {
                path,
                reason: e.to_string(),
            })?;
        Ok(Some(report))
    }
}

/// File name for persisted PQ tightness reports.
pub const PQ_REPORT_FILE_NAME: &str = "pq_tightness_report.json";

/// Errors for PQ report persistence.
#[derive(Debug, thiserror::Error)]
pub enum PQReportPersistError {
    /// IO error reading or writing the report file.
    #[error("PQ report IO error at {}: {source}", path.display())]
    Io {
        /// File or directory path.
        path: std::path::PathBuf,
        /// Underlying IO error.
        source: std::io::Error,
    },
    /// Serialization error.
    #[error("PQ report serialization failed: {reason}")]
    Serialize {
        /// Error description.
        reason: String,
    },
    /// Deserialization error.
    #[error("PQ report deserialization failed at {}: {reason}", path.display())]
    Deserialize {
        /// File path.
        path: std::path::PathBuf,
        /// Error description.
        reason: String,
    },
}

/// Nearest-rank percentile from a sorted slice.
///
/// `p_thousandths` is the percentile × 1000 (e.g., 500 = median, 950 = p95).
/// Uses nearest-rank formula: rank = ceil(p/1000 * n), index = rank - 1.
/// Pure integer arithmetic — no float-to-int casts.
fn percentile(sorted: &[f32], p_thousandths: usize) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    if p_thousandths == 0 {
        return sorted.first().copied().unwrap_or(0.0);
    }

    let n = sorted.len();
    let p = p_thousandths.min(1000);

    // Nearest-rank: rank = ceil(p/1000 * n) = (p * n + 999) / 1000.
    let rank = (p * n).div_ceil(1000);
    let idx = rank.saturating_sub(1);

    sorted.get(idx.min(n - 1)).copied().unwrap_or(0.0)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decision_insufficient_below_threshold() {
        let report = PQTightnessReport {
            sample_count: 100,
            overall: RatioStats {
                count: 100,
                median: 1.2,
                p95: 1.8,
                p99: 2.1,
            },
            intra_cluster: RatioStats {
                count: 60,
                median: 1.1,
                p95: 1.5,
                p99: 1.8,
            },
            cross_cluster: RatioStats {
                count: 40,
                median: 1.4,
                p95: 2.0,
                p99: 2.5,
            },
            embedding_model: None,
        };
        assert_eq!(report.decision(), PQDecision::Insufficient);
    }

    #[test]
    fn decision_integrate_when_tight() {
        let report = PQTightnessReport {
            sample_count: 1000,
            overall: RatioStats {
                count: 1000,
                median: 1.2,
                p95: 1.8,
                p99: 2.1,
            },
            intra_cluster: RatioStats {
                count: 600,
                median: 1.1,
                p95: 1.5,
                p99: 1.8,
            },
            cross_cluster: RatioStats {
                count: 400,
                median: 1.4,
                p95: 2.0,
                p99: 2.5,
            },
            embedding_model: Some("minilm-v6".to_owned()),
        };
        assert_eq!(report.decision(), PQDecision::Integrate);
    }

    #[test]
    fn decision_partial_when_moderate() {
        let report = PQTightnessReport {
            sample_count: 1000,
            overall: RatioStats {
                count: 1000,
                median: 1.8,
                p95: 3.0,
                p99: 4.0,
            },
            intra_cluster: RatioStats {
                count: 500,
                median: 1.5,
                p95: 2.5,
                p99: 3.0,
            },
            cross_cluster: RatioStats {
                count: 500,
                median: 2.1,
                p95: 3.5,
                p99: 4.5,
            },
            embedding_model: None,
        };
        assert_eq!(report.decision(), PQDecision::Partial);
    }

    #[test]
    fn decision_skip_when_loose() {
        let report = PQTightnessReport {
            sample_count: 1000,
            overall: RatioStats {
                count: 1000,
                median: 3.5,
                p95: 5.0,
                p99: 7.0,
            },
            intra_cluster: RatioStats {
                count: 500,
                median: 3.0,
                p95: 4.5,
                p99: 6.0,
            },
            cross_cluster: RatioStats {
                count: 500,
                median: 4.0,
                p95: 5.5,
                p99: 8.0,
            },
            embedding_model: None,
        };
        assert_eq!(report.decision(), PQDecision::Skip);
    }

    #[test]
    fn ratio_stats_from_empty_slice() {
        let stats = RatioStats::from_ratios(&mut []);
        assert_eq!(stats.count, 0);
        assert!((stats.median - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn ratio_stats_from_single_value() {
        let stats = RatioStats::from_ratios(&mut [1.5]);
        assert_eq!(stats.count, 1);
        assert!((stats.median - 1.5).abs() < f32::EPSILON);
        assert!((stats.p95 - 1.5).abs() < f32::EPSILON);
    }

    #[test]
    fn ratio_stats_sorts_and_computes_percentiles() {
        let mut ratios: Vec<f32> = (1..=100).map(|i| i as f32 / 10.0).collect();
        ratios.reverse(); // unsorted input
        let stats = RatioStats::from_ratios(&mut ratios);

        assert_eq!(stats.count, 100);
        // median of 0.1..10.0 is around 5.0
        assert!((stats.median - 5.0).abs() < 0.5);
        assert!(stats.p95 > stats.median);
        assert!(stats.p99 > stats.p95);
    }

    #[test]
    fn report_json_roundtrip() {
        let report = PQTightnessReport {
            sample_count: 500,
            overall: RatioStats {
                count: 500,
                median: 1.3,
                p95: 1.7,
                p99: 2.0,
            },
            intra_cluster: RatioStats {
                count: 300,
                median: 1.2,
                p95: 1.5,
                p99: 1.8,
            },
            cross_cluster: RatioStats {
                count: 200,
                median: 1.5,
                p95: 2.0,
                p99: 2.3,
            },
            embedding_model: Some("test-model".to_owned()),
        };

        let json = serde_json::to_string_pretty(&report).unwrap();
        let deserialized: PQTightnessReport = serde_json::from_str(&json).unwrap();
        assert_eq!(report, deserialized);
    }

    #[test]
    fn persist_and_load_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let report = PQTightnessReport {
            sample_count: 100,
            overall: RatioStats {
                count: 100,
                median: 1.3,
                p95: 1.7,
                p99: 2.0,
            },
            intra_cluster: RatioStats {
                count: 60,
                median: 1.2,
                p95: 1.5,
                p99: 1.8,
            },
            cross_cluster: RatioStats {
                count: 40,
                median: 1.5,
                p95: 2.0,
                p99: 2.3,
            },
            embedding_model: Some("test-persist".to_owned()),
        };

        report.persist_to_dir(dir.path()).unwrap();
        let loaded = PQTightnessReport::load_from_dir(dir.path())
            .unwrap()
            .unwrap();
        assert_eq!(report, loaded);
    }

    #[test]
    fn load_from_empty_dir_returns_none() {
        let dir = tempfile::tempdir().unwrap();
        let loaded = PQTightnessReport::load_from_dir(dir.path()).unwrap();
        assert!(loaded.is_none());
    }
}
