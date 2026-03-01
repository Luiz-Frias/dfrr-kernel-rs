//! Loom model checks for index progress visibility guarantees.

#![cfg(feature = "loom-tests")]

use loom::sync::Arc;
use loom::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use loom::thread;

/// Model the `IndexState::Building` publication pattern:
/// progress updates happen before ready-state publication.
#[test]
fn ready_publication_observes_latest_progress() {
    loom::model(|| {
        let progress = Arc::new(AtomicUsize::new(0));
        let ready = Arc::new(AtomicBool::new(false));

        let progress_writer = Arc::clone(&progress);
        let ready_writer = Arc::clone(&ready);
        let writer = thread::spawn(move || {
            progress_writer.store(1, Ordering::Release);
            progress_writer.store(2, Ordering::Release);
            ready_writer.store(true, Ordering::Release);
        });

        let progress_reader = Arc::clone(&progress);
        let ready_reader = Arc::clone(&ready);
        let reader = thread::spawn(move || {
            if ready_reader.load(Ordering::Acquire) {
                // If ready is visible, all prior progress writes from the
                // publishing thread must be visible as well.
                assert_eq!(progress_reader.load(Ordering::Acquire), 2);
            }
        });

        writer.join().expect("writer must join");
        reader.join().expect("reader must join");
    });
}
