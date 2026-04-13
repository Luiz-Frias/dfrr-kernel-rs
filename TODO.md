# TODO

## Parallel Phase-2 Evaluation Follow-ups

- Add thread-local evaluated-neighbor buffers so Rayon workers can accumulate results without reallocating per task.
- Replace the current per-item `par_iter()` scheduling with chunked work scheduling sized to cache-friendly batches.
- Preserve deterministic ordered apply by tagging evaluated chunks with stable batch-local indices before merge.
- Explore a loser-tree or k-way merge over thread-local evaluated chunks if chunked scheduling produces measurable merge overhead.
- Benchmark the staged parallel evaluator against the pre-parallel baseline at `N=25K` and `N=100K`, tracking:
  - mean expansions
  - mean pulls
  - mean cone/cluster-routing selectivity
  - p50 / p95 latency
- Only consider shared mutable frontier updates after the deterministic ordered-apply path is proven to be a bottleneck.
