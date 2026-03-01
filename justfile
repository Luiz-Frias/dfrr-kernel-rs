# =============================================================================
# JUSTFILE — dfrr-kernel-rs (single crate)
# =============================================================================

set shell := ["bash", "-cu"]

# Import local development workflows
import? 'justfile.local'

# Default recipe - show help
default:
    @just --list --unsorted

# =============================================================================
# QUALITY GATES
# =============================================================================

check: fmt-check clippy test-unit
    @echo "✓ All quality checks passed"

check-all: check test-all proof deny audit
    @echo "✓ All pre-push checks passed"

fmt:
    cargo fmt

fmt-check:
    @echo "→ Checking formatting..."
    cargo fmt -- --check

clippy:
    @echo "→ Running clippy (production)..."
    cargo clippy --lib --bins --all-features -- \
        -D warnings -D clippy::unwrap_used -D clippy::expect_used \
        -D clippy::panic -D clippy::allow_attributes \
        -W clippy::await_holding_lock -W clippy::dbg_macro \
        -W clippy::todo -W clippy::unimplemented -D unused_must_use
    @echo "→ Running clippy (tests)..."
    cargo clippy --tests --benches -- \
        -D warnings -D clippy::allow_attributes_without_reason \
        -W clippy::await_holding_lock -W clippy::dbg_macro

clippy-fix:
    cargo clippy --lib --bins --all-features --fix --allow-dirty -- \
        -D warnings -D clippy::unwrap_used -D clippy::expect_used \
        -D clippy::panic -D clippy::allow_attributes \
        -W clippy::await_holding_lock -W clippy::dbg_macro \
        -W clippy::todo -W clippy::unimplemented -D unused_must_use

# =============================================================================
# TESTING
# =============================================================================

test-unit:
    @echo "→ Running unit tests..."
    cargo nextest run --lib

test:
    @echo "→ Running tests..."
    cargo nextest run --lib --tests --benches

test-all:
    @echo "→ Running all tests..."
    cargo nextest run --lib --tests --benches
    cargo test --doc

test-trybuild:
    @echo "→ Running trybuild proof lane..."
    cargo test --test typestate_trybuild

miri-setup:
    @echo "→ Setting up miri for nightly-2026-02-01..."
    cargo +nightly-2026-02-01 miri setup

test-miri: miri-setup
    @echo "→ Running miri proof lane..."
    cargo +nightly-2026-02-01 miri test --test miri_smoke

test-loom:
    @echo "→ Running loom proof lane..."
    LOOM_MAX_PREEMPTIONS=${LOOM_MAX_PREEMPTIONS:-2} \
        cargo test --features loom-tests --test loom_index_state_progress -- --nocapture

proof: test-trybuild test-miri test-loom
    @echo "✓ All proof lanes passed"

# =============================================================================
# SECURITY & DEPENDENCIES
# =============================================================================

deny:
    @echo "→ Running cargo deny..."
    cargo deny check

audit:
    @echo "→ Running security audit..."
    cargo audit

# =============================================================================
# BUILD
# =============================================================================

build:
    cargo build

build-release:
    cargo build --release

doc:
    cargo doc --no-deps --open

# =============================================================================
# SETUP
# =============================================================================

setup:
    @echo "→ Installing tools..."
    mise install
    cargo install cargo-audit cargo-deny cargo-nextest cargo-machete
    prek install && prek install-hooks
    @echo "✓ Ready"

verify:
    @command -v cargo >/dev/null 2>&1 || { echo "✗ cargo not found"; exit 1; }
    @command -v cargo-nextest >/dev/null 2>&1 || { echo "✗ nextest not found"; exit 1; }
    @command -v prek >/dev/null 2>&1 || { echo "✗ prek not found"; exit 1; }
    @echo "✓ All tools found"
