#!/usr/bin/env bash
# bench-run-all.sh — Full DFRR vs HNSW benchmark pipeline
#
# Runs: repo clone check → release build → scaling sweep → analysis → charts
#
# Usage:
#   ./scripts/bench-run-all.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

echo "=== Step 1: Ensure repos cloned ==="
for repo_spec in \
  "pytorch/pytorch:tmp/pytorch/pytorch" \
  "langchain-ai/langchain:tmp/langchain/langchain" \
  "fastapi/fastapi:tmp/fastapi/fastapi" \
  "tiangolo/sqlmodel:tmp/sqlmodel/sqlmodel" \
  "pydantic/pydantic:tmp/pydantic/pydantic"; do
  repo_url="${repo_spec%%:*}"
  repo_dir="${repo_spec##*:}"
  if [ ! -d "$repo_dir" ]; then
    echo "Cloning $repo_url into $repo_dir..."
    mkdir -p "$(dirname "$repo_dir")"
    git clone --depth 1 "https://github.com/${repo_url}.git" "$repo_dir"
  else
    echo "Found $repo_dir (skipping clone)"
  fi
done

# Verify dspy exists (should already be cloned)
if [ ! -d "tmp/dspy/dspy" ]; then
  echo "WARNING: tmp/dspy/dspy not found. Clone it first:"
  echo "  git clone --depth 1 https://github.com/stanfordnlp/dspy.git tmp/dspy/dspy"
  echo "Continuing without dspy..."
fi

echo ""
echo "=== Step 2: Build release binary ==="
cargo build --release --example dfrr_bench_compare
echo "Binary built: ./target/release/examples/dfrr_bench_compare"

echo ""
echo "=== Step 3: Run scaling sweep ==="
"$SCRIPT_DIR/bench-scaling-sweep.sh"

echo ""
echo "=== Step 4: Compute derived metrics ==="
python3 "$SCRIPT_DIR/bench-analyze-tables.py" \
  --input benchmarks/data/scaling/ \
  --output benchmarks/data/scaling/

echo ""
echo "=== Step 5: Generate charts ==="
# Ensure matplotlib is available
if ! python3 -c "import matplotlib" 2>/dev/null; then
  echo "Installing matplotlib..."
  if command -v uv &>/dev/null; then
    uv pip install matplotlib
  else
    pip install matplotlib
  fi
fi
python3 "$SCRIPT_DIR/bench-analyze-charts.py" \
  --input benchmarks/data/scaling/ \
  --output benchmarks/data/scaling/charts/

echo ""
echo "=== Done ==="
echo "Report:  benchmarks/data/scaling/report.md"
echo "Charts:  benchmarks/data/scaling/charts/"
echo ""
echo "Quick view:"
echo "  cat benchmarks/data/scaling/report.md"
echo "  open benchmarks/data/scaling/charts/pareto_frontier.png"
