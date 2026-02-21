#!/usr/bin/env bash
# bench-scaling-sweep.sh — Sequential N-sweep for DFRR vs HNSW benchmark
#
# Usage:
#   ./scripts/bench-scaling-sweep.sh
#
# Environment variables (all optional):
#   REPO_PATHS       Comma-separated repo paths (default: includes dspy, pytorch, langchain, fastapi, sqlmodel, pydantic)
#   DIMENSION        Vector dimension (default: 384 for ONNX, override for hash mode)
#   QUERIES          Number of queries per run (default: 200)
#   TOP_K            Top-K for recall (default: 10)
#   SEED             Deterministic seed (default: 15401181094845556365)
#   SIZES            Space-separated corpus sizes (default: "1000 5000 10000 25000 50000 100000")
#   OUTPUT_DIR       Output directory (default: benchmarks/data/scaling)
#   BINARY           Path to pre-built binary (default: ./target/release/examples/dfrr_bench_compare)
#   ONNX_MODEL_DIR   Path to ONNX model directory (default: .context/models/onnx/Xenova-all-MiniLM-L6-v2)
#   EMBED_MODE       Embedding strategy: onnx or hash (default: onnx)
#   EMBED_BATCH_SIZE Batch size for ONNX embedding (default: 64)
#   GOLDEN_QUERIES   Path to golden queries JSON (default: benchmarks/golden_queries.json)
set -euo pipefail

# Configuration with defaults
REPO_PATHS="${REPO_PATHS:-tmp/dspy/dspy,tmp/pytorch/pytorch,tmp/langchain/langchain,tmp/fastapi/fastapi,tmp/sqlmodel/sqlmodel,tmp/pydantic/pydantic}"
DIMENSION="${DIMENSION:-384}"
QUERIES="${QUERIES:-200}"
TOP_K="${TOP_K:-10}"
SEED="${SEED:-15401181094845556365}"
SIZES="${SIZES:-1000 5000 10000 25000 50000 100000}"
OUTPUT_DIR="${OUTPUT_DIR:-benchmarks/data/scaling}"
BINARY="${BINARY:-./target/release/examples/dfrr_bench_compare}"
ONNX_MODEL_DIR="${ONNX_MODEL_DIR:-.context/models/onnx/Xenova-all-MiniLM-L6-v2}"
EMBED_MODE="${EMBED_MODE:-onnx}"
EMBED_BATCH_SIZE="${EMBED_BATCH_SIZE:-64}"
GOLDEN_QUERIES="${GOLDEN_QUERIES:-benchmarks/golden_queries.json}"

# Convert REPO_PATHS to array and build --repo arguments
IFS=',' read -ra REPO_ARRAY <<<"$REPO_PATHS"
REPO_ARGS=()
for repo in "${REPO_ARRAY[@]}"; do
  REPO_ARGS+=(--repo "$repo")
done

# Verify binary exists
if [[ ! -f "$BINARY" ]]; then
  echo "Error: Binary not found at $BINARY" >&2
  echo "Please build it first with: cargo build --release --example dfrr_bench_compare" >&2
  exit 1
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Convert SIZES to array
read -ra SIZE_ARRAY <<<"$SIZES"
TOTAL_RUNS="${#SIZE_ARRAY[@]}"

echo "=== DFRR vs HNSW Scaling Sweep ===" >&2
echo "Repos: $REPO_PATHS" >&2
echo "Dimension: $DIMENSION, Queries: $QUERIES, Top-K: $TOP_K, Seed: $SEED" >&2
echo "Embed: mode=$EMBED_MODE, model=$ONNX_MODEL_DIR, batch=$EMBED_BATCH_SIZE" >&2
echo "Golden queries: $GOLDEN_QUERIES" >&2
echo "Sizes: $SIZES" >&2
echo "Output: $OUTPUT_DIR" >&2
echo "Binary: $BINARY" >&2
echo "" >&2

SWEEP_START=$(date +%s)
RUN_INDEX=0

for SIZE in "${SIZE_ARRAY[@]}"; do
  RUN_INDEX=$((RUN_INDEX + 1))
  RUN_START=$(date +%s)

  OUTPUT_FILE="$OUTPUT_DIR/bench_N${SIZE}.json"

  echo "[$RUN_INDEX/$TOTAL_RUNS] Running N=$SIZE..." >&2

  # Run benchmark and capture stdout to JSON file, stderr to terminal.
  # Note: hnsw_rs may print debug lines to stdout (e.g. "setting number of
  # points"), so we pipe through a sed filter to strip non-JSON prefix lines.
  "$BINARY" \
    "${REPO_ARGS[@]}" \
    --max-chunks "$SIZE" \
    --dim "$DIMENSION" \
    --queries "$QUERIES" \
    --top-k "$TOP_K" \
    --seed "$SEED" \
    --embed-mode "$EMBED_MODE" \
    --onnx-model-dir "$ONNX_MODEL_DIR" \
    --embed-batch-size "$EMBED_BATCH_SIZE" \
    --golden-queries "$GOLDEN_QUERIES" \
    --json |
    sed -n '/^{/,$p' \
      >"$OUTPUT_FILE"

  RUN_END=$(date +%s)
  RUN_ELAPSED=$((RUN_END - RUN_START))

  # Calculate estimated remaining time
  COMPLETED=$RUN_INDEX
  REMAINING=$((TOTAL_RUNS - COMPLETED))

  if [[ $COMPLETED -gt 0 ]] && [[ $REMAINING -gt 0 ]]; then
    TOTAL_ELAPSED=$((RUN_END - SWEEP_START))
    AVG_PER_RUN=$((TOTAL_ELAPSED / COMPLETED))
    EST_REMAINING=$((AVG_PER_RUN * REMAINING))

    # Format estimated remaining time
    EST_MIN=$((EST_REMAINING / 60))
    EST_SEC=$((EST_REMAINING % 60))

    echo "[$RUN_INDEX/$TOTAL_RUNS] N=$SIZE done in ${RUN_ELAPSED}s (est. remaining: ${EST_MIN}m ${EST_SEC}s)" >&2
  else
    echo "[$RUN_INDEX/$TOTAL_RUNS] N=$SIZE done in ${RUN_ELAPSED}s" >&2
  fi

  echo "" >&2
done

SWEEP_END=$(date +%s)
TOTAL_ELAPSED=$((SWEEP_END - SWEEP_START))
TOTAL_MIN=$((TOTAL_ELAPSED / 60))
TOTAL_SEC=$((TOTAL_ELAPSED % 60))

echo "=== Sweep Complete ===" >&2
echo "Total time: ${TOTAL_MIN}m ${TOTAL_SEC}s" >&2
echo "Results written to: $OUTPUT_DIR" >&2
