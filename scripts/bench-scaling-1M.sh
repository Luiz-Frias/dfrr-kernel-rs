#!/usr/bin/env bash
# bench-scaling-1M.sh — Run the DFRR vs HNSW benchmark at N=1M
#
# Uses proportional sampling across all repos (pytorch dominates at ~80%).
# Expects repos already cloned under tmp/ (see bench-run-all.sh step 1).
#
# Usage:
#   ./scripts/bench-scaling-1M.sh                    # Full ONNX run
#   EMBED_MODE=hash ./scripts/bench-scaling-1M.sh    # Fast hash-mode test
#
# Environment variables (all optional, same as bench-scaling-sweep.sh):
#   REPO_PATHS       Comma-separated repo paths (default: all 6 repos)
#   EMBED_MODE       onnx or hash (default: onnx)
#   QUERIES          Number of queries (default: 200)
#   SEED             Deterministic seed (default: 15401181094845556365)
#   OUTPUT_DIR       Output directory (default: benchmarks/data/scaling)
#   BINARY           Path to pre-built binary
#   ONNX_MODEL_DIR   Path to ONNX model directory
#   EMBED_BATCH_SIZE Batch size for ONNX embedding (default: 64)
#   GOLDEN_QUERIES   Path to golden queries JSON (default: benchmarks/golden_queries.json)
set -euo pipefail

# Delegate to the sweep script with SIZES=1000000.
export SIZES="${SIZES:-1000000}"
export REPO_PATHS="${REPO_PATHS:-tmp/dspy/dspy,tmp/pytorch/pytorch,tmp/langchain/langchain,tmp/fastapi/fastapi,tmp/sqlmodel/sqlmodel,tmp/pydantic/pydantic}"
export EMBED_MODE="${EMBED_MODE:-onnx}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== DFRR vs HNSW @ N=1M ===" >&2
echo "This run will take a while (pytorch alone has 3M+ lines to read)." >&2
echo "Embed mode: $EMBED_MODE" >&2
echo "" >&2

exec "$SCRIPT_DIR/bench-scaling-sweep.sh"
