#!/usr/bin/env bash
# profile-memory.sh — RSS + footprint profiling for DFRR vs HNSW graph builds.
#
# Iterates over vector counts and modes (dfrr, hnsw), captures peak RSS via
# /usr/bin/time -l, and collects JSON metrics from the Rust profiler binary.
#
# Usage:
#   ./scripts/profile-memory.sh [--sizes "1000 5000 10000"] [--dim 384]
#
# Requires: cargo build --release --example memory_profile

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Defaults
SIZES="${SIZES:-1000 5000 10000 25000 50000}"
DIM="${DIM:-384}"
BINARY=""
OUT_DIR="/tmp/dfrr-memory-profile-$(date +%Y%m%dT%H%M%S)"

# Parse args
while [[ $# -gt 0 ]]; do
  case "$1" in
    --sizes)  SIZES="$2"; shift 2 ;;
    --dim)    DIM="$2"; shift 2 ;;
    --binary) BINARY="$2"; shift 2 ;;
    *)        echo "Unknown arg: $1"; exit 1 ;;
  esac
done

# Build release binary if not specified
if [[ -z "$BINARY" ]]; then
  echo "Building memory_profile example (release)..."
  cd "$REPO_ROOT"
  cargo build --release --example memory_profile 2>&1 | tail -3
  BINARY="$REPO_ROOT/target/release/examples/memory_profile"
fi

if [[ ! -x "$BINARY" ]]; then
  echo "ERROR: binary not found or not executable: $BINARY"
  exit 1
fi

mkdir -p "$OUT_DIR"
RESULTS_FILE="$OUT_DIR/results.jsonl"
REPORT_FILE="$OUT_DIR/report.md"
> "$RESULTS_FILE"

echo "============================================================"
echo "  DFRR vs HNSW Memory Profile"
echo "  dim=$DIM  sizes=($SIZES)"
echo "  output: $OUT_DIR"
echo "============================================================"
echo ""

for COUNT in $SIZES; do
  for MODE in dfrr hnsw; do
    SNAP_DIR="$OUT_DIR/snapshot-${MODE}-${COUNT}"
    rm -rf "$SNAP_DIR"
    mkdir -p "$SNAP_DIR"

    echo "--- $MODE @ $COUNT vectors (dim=$DIM) ---"

    # Run under /usr/bin/time to get external peak RSS measurement.
    # Capture stdout (JSON) to file, stderr (diagnostics + time) to another file.
    JSON_FILE="$OUT_DIR/json-${MODE}-${COUNT}.txt"
    TIME_LOG="$OUT_DIR/time-${MODE}-${COUNT}.txt"
    /usr/bin/time -l "$BINARY" \
      --count "$COUNT" --dim "$DIM" --mode "$MODE" \
      --snapshot-dir "$SNAP_DIR" \
      >"$JSON_FILE" 2>"$TIME_LOG" || true
    JSON_OUT=$(cat "$JSON_FILE")

    # Extract peak RSS from /usr/bin/time output (macOS format).
    EXTERNAL_RSS_BYTES=$(grep 'maximum resident set size' "$TIME_LOG" | awk '{print $1}' || echo "0")
    EXTERNAL_RSS_KB=$((EXTERNAL_RSS_BYTES / 1024))

    echo "  internal JSON: $JSON_OUT"
    echo "  external peak RSS: ${EXTERNAL_RSS_KB} KB (${EXTERNAL_RSS_BYTES} bytes)"

    # Augment JSON with external RSS and write to results.
    echo "${JSON_OUT}" | sed "s/}$/,\"external_rss_kb\":${EXTERNAL_RSS_KB}}/" >> "$RESULTS_FILE"
    echo ""
  done
done

echo "Results written to: $RESULTS_FILE"
echo ""

# ── Generate markdown report ──────────────────────────────────────────
echo "Generating report..."

cat > "$REPORT_FILE" << 'HEADER'
# DFRR vs HNSW Memory Profile Report

## Method

- **Tool**: `memory_profile.rs` example in `dfrr-kernel-rs`
- **RSS measurement**: Dual approach:
  - Internal: `libc::getrusage(RUSAGE_SELF)` → `ru_maxrss` (process high-water mark)
  - External: `/usr/bin/time -l` (confirms internal measurement)
- **Vectors**: Synthetic normalized f32 via Splitmix64 PRNG (deterministic seed `0xD4F6_59DE_0A97_2B4F`)
- **Graph params**: `max_neighbors=16, ef_construction=200, max_levels=16` (matches production)
- **Platform**: macOS ARM64

## Summary Table

| mode | count | dim | peak_rss_mb | build_time_sec | external_rss_mb |
|------|-------|-----|-------------|----------------|-----------------|
HEADER

# Parse JSONL and produce table rows.
while IFS= read -r line; do
  mode=$(echo "$line" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['mode'])")
  count=$(echo "$line" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['count'])")
  dim=$(echo "$line" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['dim'])")
  rss_kb=$(echo "$line" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['peak_rss_kb'])")
  build_ms=$(echo "$line" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['build_time_ms'])")
  ext_rss_kb=$(echo "$line" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('external_rss_kb',0))")

  rss_mb=$(python3 -c "print(f'{$rss_kb/1024:.1f}')")
  ext_mb=$(python3 -c "print(f'{$ext_rss_kb/1024:.1f}')")
  build_sec=$(python3 -c "print(f'{$build_ms/1000:.2f}')")

  echo "| $mode | $count | $dim | $rss_mb | $build_sec | $ext_mb |" >> "$REPORT_FILE"
done < "$RESULTS_FILE"

# Index footprint table (DFRR only).
cat >> "$REPORT_FILE" << 'FOOTPRINT_HEADER'

## Index Footprint (DFRR snapshots)

| count | dim | file | size_bytes | % of raw vectors |
|-------|-----|------|------------|------------------|
FOOTPRINT_HEADER

for COUNT in $SIZES; do
  SNAP_DIR="$OUT_DIR/snapshot-dfrr-${COUNT}"
  if [[ -d "$SNAP_DIR" ]]; then
    RAW_BYTES=$((COUNT * DIM * 4))
    for FNAME in manifest.json graph.bin vectors.bin; do
      FPATH="$SNAP_DIR/$FNAME"
      if [[ -f "$FPATH" ]]; then
        FBYTES=$(stat -f%z "$FPATH" 2>/dev/null || stat --printf="%s" "$FPATH" 2>/dev/null || echo 0)
        PCT=$(python3 -c "print(f'{$FBYTES/$RAW_BYTES*100:.1f}')" 2>/dev/null || echo "?")
        echo "| $COUNT | $DIM | $FNAME | $FBYTES | ${PCT}% |" >> "$REPORT_FILE"
      fi
    done
    # Total row
    TOTAL=$(python3 -c "
import os, sys
total = sum(os.path.getsize(os.path.join('$SNAP_DIR', f))
            for f in os.listdir('$SNAP_DIR') if os.path.isfile(os.path.join('$SNAP_DIR', f)))
print(total)
")
    TOTAL_PCT=$(python3 -c "print(f'{$TOTAL/$RAW_BYTES*100:.1f}')" 2>/dev/null || echo "?")
    echo "| $COUNT | $DIM | **TOTAL** | **$TOTAL** | **${TOTAL_PCT}%** |" >> "$REPORT_FILE"
  fi
done

cat >> "$REPORT_FILE" << 'FOOTER'

## Limitations

- **Synthetic vectors only**: Splitmix64-generated vectors have uniform random distributions.
  Real embedding manifolds (from ONNX/ANE models) produce clustered structures that may
  yield different memory access patterns and graph topology.
- **Peak RSS is process-wide**: Includes vector generation memory, Rust runtime overhead,
  and any transient allocations during build. The "build-only" RSS delta would be smaller.
- **Single-threaded builds**: Both DFRR `build_graph` and `hnsw_rs` insertion are
  single-threaded. Multi-threaded builds may show different RSS profiles.
- **Extrapolation**: Graph memory scales as O(N × levels × neighbors) for adjacency
  plus O(N × dim) for vectors. The HNSW wrapper (`hnsw_rs`) has additional per-node
  overhead (Arc, PointWithOrder structs) that scales linearly.

## Reproducibility

```bash
cd ~/CursorAI/dfrr-kernel-rs
cargo build --release --example memory_profile
./scripts/profile-memory.sh --sizes "1000 5000 10000 25000 50000" --dim 384
```
FOOTER

echo ""
echo "Report written to: $REPORT_FILE"
echo "Raw JSONL results: $RESULTS_FILE"
