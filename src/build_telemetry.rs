//! Private helpers for build-stage telemetry.
//!
//! This module stays crate-private and narrowly scoped to long-running DFRR
//! build substages. It centralizes elapsed timing and threshold-based heartbeat
//! policy without adding a public progress API.

use std::time::{Duration, Instant};

const DEFAULT_HEARTBEAT_AFTER: Duration = Duration::from_secs(15);
const DEFAULT_HEARTBEAT_EVERY: Duration = Duration::from_secs(15);

/// Internal heartbeat policy for build-stage telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageTelemetryConfig {
    heartbeat_after: Duration,
    heartbeat_every: Duration,
}

impl StageTelemetryConfig {
    /// Production heartbeat policy.
    #[must_use]
    pub const fn production() -> Self {
        Self {
            heartbeat_after: DEFAULT_HEARTBEAT_AFTER,
            heartbeat_every: DEFAULT_HEARTBEAT_EVERY,
        }
    }

    #[cfg(test)]
    #[must_use]
    pub const fn new(heartbeat_after: Duration, heartbeat_every: Duration) -> Self {
        Self {
            heartbeat_after,
            heartbeat_every,
        }
    }
}

/// Tracks elapsed time and threshold-based heartbeat cadence for one stage.
#[derive(Debug, Clone)]
pub struct StageTelemetry {
    started_at: Instant,
    config: StageTelemetryConfig,
    next_heartbeat_after: Duration,
}

impl StageTelemetry {
    /// Start a new build-stage timer.
    #[must_use]
    pub fn new() -> Self {
        let config = current_stage_telemetry_config();
        Self {
            started_at: Instant::now(),
            config,
            next_heartbeat_after: config.heartbeat_after,
        }
    }

    /// Elapsed time in milliseconds, saturating at `u64::MAX`.
    #[must_use]
    pub fn elapsed_ms(&self) -> u64 {
        duration_to_elapsed_ms(self.started_at.elapsed())
    }

    /// Emit one heartbeat when the configured threshold has been crossed.
    ///
    /// Missed intervals are skipped rather than replayed so slow checkpoints do
    /// not cause a burst of catch-up heartbeat events.
    pub fn maybe_emit_heartbeat<F>(&mut self, emit: F)
    where
        F: FnOnce(u64),
    {
        let elapsed = self.started_at.elapsed();
        if elapsed < self.next_heartbeat_after {
            return;
        }

        emit(duration_to_elapsed_ms(elapsed));

        let heartbeat_every = if self.config.heartbeat_every.is_zero() {
            Duration::from_millis(1)
        } else {
            self.config.heartbeat_every
        };
        self.next_heartbeat_after = elapsed.saturating_add(heartbeat_every);
    }
}

fn duration_to_elapsed_ms(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).map_or(u64::MAX, |value| value)
}

#[cfg(test)]
thread_local! {
    static TEST_STAGE_TELEMETRY_CONFIG: std::cell::Cell<Option<StageTelemetryConfig>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(not(test))]
const fn current_stage_telemetry_config() -> StageTelemetryConfig {
    StageTelemetryConfig::production()
}

#[cfg(test)]
fn current_stage_telemetry_config() -> StageTelemetryConfig {
    #[cfg(test)]
    if let Some(config) = TEST_STAGE_TELEMETRY_CONFIG.with(std::cell::Cell::get) {
        return config;
    }

    StageTelemetryConfig::production()
}

#[cfg(test)]
pub fn with_stage_telemetry_config<T>(config: StageTelemetryConfig, f: impl FnOnce() -> T) -> T {
    TEST_STAGE_TELEMETRY_CONFIG.with(|slot| {
        let previous = slot.replace(Some(config));
        let result = f();
        slot.set(previous);
        result
    })
}

#[cfg(test)]
mod tests {
    use super::{StageTelemetry, StageTelemetryConfig, with_stage_telemetry_config};
    use std::time::Duration;

    #[test]
    fn heartbeat_waits_for_threshold() {
        with_stage_telemetry_config(
            StageTelemetryConfig::new(Duration::from_millis(25), Duration::from_millis(25)),
            || {
                let mut telemetry = StageTelemetry::new();
                let mut emitted = false;
                telemetry.maybe_emit_heartbeat(|_| emitted = true);
                assert!(!emitted, "heartbeat should not emit before threshold");
            },
        );
    }

    #[test]
    fn heartbeat_repeats_after_interval() {
        with_stage_telemetry_config(
            StageTelemetryConfig::new(Duration::ZERO, Duration::from_millis(1)),
            || {
                let mut telemetry = StageTelemetry::new();
                let mut elapsed = Vec::new();

                telemetry.maybe_emit_heartbeat(|elapsed_ms| elapsed.push(elapsed_ms));
                std::thread::sleep(Duration::from_millis(2));
                telemetry.maybe_emit_heartbeat(|elapsed_ms| elapsed.push(elapsed_ms));

                assert_eq!(elapsed.len(), 2);
                assert!(
                    elapsed[1] >= elapsed[0],
                    "heartbeat elapsed_ms should be monotonic"
                );
            },
        );
    }
}
