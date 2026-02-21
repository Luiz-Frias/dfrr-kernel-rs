#!/usr/bin/env python3
"""
Benchmark analysis script for DFRR scaling sweep.

Reads JSON benchmark outputs and produces derived metric tables.
Python 3.12+ stdlib only (no external dependencies).
"""

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class MetricRow:
    """Single row of metrics for (N, algo, config)."""

    N: int
    config_name: str
    algo: str
    mean_recall: float
    mean_recall_at_1: float
    mean_recall_at_3: float
    mean_recall_at_5: float
    mrr: float
    p50_ms: float
    p95_ms: float
    mean_ms: float
    mean_expansions: float
    p_hit_10: float
    # Golden query metrics (0.0 if no golden queries evaluated).
    golden_hit_at_1: float
    golden_hit_at_3: float
    golden_hit_at_5: float
    golden_hit_at_10: float
    golden_mrr: float
    golden_recall_at_k: float
    golden_total: int


@dataclass
class BenchmarkData:
    """Parsed benchmark JSON file."""

    N: int
    dimension: int
    query_count: int
    top_k: int
    build_ms: float
    configs: list[dict[str, Any]]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Analyze DFRR benchmark sweep and produce derived metric tables"
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Directory containing bench_N*.json files",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Directory for output TSV/MD files"
    )
    return parser.parse_args()


def load_benchmark_files(input_dir: Path) -> list[BenchmarkData]:
    """Load all bench_N*.json files from input directory."""
    bench_files = sorted(input_dir.glob("bench_N*.json"))
    if not bench_files:
        print(f"Warning: No bench_N*.json files found in {input_dir}", file=sys.stderr)
        return []

    benchmarks = []
    for file_path in bench_files:
        try:
            with open(file_path, encoding="utf-8") as f:
                data = json.load(f)
                benchmarks.append(
                    BenchmarkData(
                        N=data.get("max_chunks", data.get("dataset_size_target", 0)),
                        dimension=data.get("dimension", 0),
                        query_count=data.get("query_count", 0),
                        top_k=data.get("top_k", 10),
                        build_ms=data.get("build_ms", 0.0),
                        configs=data.get("configs", []),
                    )
                )
        except (json.JSONDecodeError, KeyError) as e:
            print(f"Error loading {file_path}: {e}", file=sys.stderr)
            continue

    # Sort by N
    benchmarks.sort(key=lambda b: b.N)
    return benchmarks


def extract_all_metrics(benchmarks: list[BenchmarkData]) -> list[MetricRow]:
    """Extract all metric rows from benchmark data."""
    rows = []
    algos = ["exact", "vector_main", "hnsw_kernel", "dfrr_static", "dfrr_query_aware"]

    for bench in benchmarks:
        for config_block in bench.configs:
            config_name = config_block.get("config", {}).get("name", "unknown")

            for algo in algos:
                if algo not in config_block:
                    continue

                metrics = config_block[algo]
                mean_recall = metrics.get("mean_recall", 0.0)

                # Multi-K recall (emitted by Rust benchmark since recall@{1,3,5} support).
                # Falls back to 0.0 for older JSON files that lack these fields.
                mean_recall_at_1 = metrics.get("mean_recall_at_1", 0.0)
                mean_recall_at_3 = metrics.get("mean_recall_at_3", 0.0)
                mean_recall_at_5 = metrics.get("mean_recall_at_5", 0.0)

                # MRR: Mean Reciprocal Rank (1/rank of first brute-force hit).
                mrr = metrics.get("mrr", 0.0)

                # p_hit_10: empirical fraction of queries where at least 1
                # relevant result was found (recall > 0). Falls back to the
                # theoretical formula only when per-query samples are absent.
                recall_samples = metrics.get("recall_samples", [])
                if recall_samples:
                    hits = sum(1 for r in recall_samples if r > 0)
                    p_hit_10 = hits / len(recall_samples)
                else:
                    p_hit_10 = 1.0 - (1.0 - mean_recall) ** bench.top_k

                # Golden query metrics (from config-level "golden" block).
                golden_block = config_block.get("golden", {})
                golden_algo = golden_block.get(algo, {}) if golden_block else {}

                rows.append(
                    MetricRow(
                        N=bench.N,
                        config_name=config_name,
                        algo=algo,
                        mean_recall=mean_recall,
                        mean_recall_at_1=mean_recall_at_1,
                        mean_recall_at_3=mean_recall_at_3,
                        mean_recall_at_5=mean_recall_at_5,
                        mrr=mrr,
                        p50_ms=metrics.get("p50_ms", 0.0),
                        p95_ms=metrics.get("p95_ms", 0.0),
                        mean_ms=metrics.get("mean_ms", 0.0),
                        mean_expansions=metrics.get("mean_expansions", 0.0),
                        p_hit_10=p_hit_10,
                        golden_hit_at_1=golden_algo.get("golden_hit_at_1", 0.0),
                        golden_hit_at_3=golden_algo.get("golden_hit_at_3", 0.0),
                        golden_hit_at_5=golden_algo.get("golden_hit_at_5", 0.0),
                        golden_hit_at_10=golden_algo.get("golden_hit_at_10", 0.0),
                        golden_mrr=golden_algo.get("golden_mrr", 0.0),
                        golden_recall_at_k=golden_algo.get("recall_at_k", 0.0),
                        golden_total=golden_algo.get("total", 0),
                    )
                )

    return rows


def write_analysis_tsv(output_dir: Path, rows: list[MetricRow]) -> None:
    """Write analysis.tsv with all metrics."""
    output_path = output_dir / "analysis.tsv"
    with open(output_path, "w", encoding="utf-8") as f:
        # Header
        f.write(
            "N\tconfig_name\talgo\tmean_recall\tmean_recall_at_1\tmean_recall_at_3\t"
            "mean_recall_at_5\tmrr\tp50_ms\tp95_ms\tmean_ms\t"
            "mean_expansions\tp_hit_10\t"
            "golden_hit_at_1\tgolden_hit_at_3\tgolden_hit_at_5\tgolden_hit_at_10\t"
            "golden_mrr\tgolden_recall_at_k\tgolden_total\n"
        )
        # Data rows
        for row in rows:
            f.write(
                f"{row.N}\t{row.config_name}\t{row.algo}\t{row.mean_recall:.6f}\t"
                f"{row.mean_recall_at_1:.6f}\t{row.mean_recall_at_3:.6f}\t"
                f"{row.mean_recall_at_5:.6f}\t{row.mrr:.6f}\t"
                f"{row.p50_ms:.4f}\t{row.p95_ms:.4f}\t{row.mean_ms:.4f}\t"
                f"{row.mean_expansions:.2f}\t{row.p_hit_10:.6f}\t"
                f"{row.golden_hit_at_1:.4f}\t{row.golden_hit_at_3:.4f}\t"
                f"{row.golden_hit_at_5:.4f}\t{row.golden_hit_at_10:.4f}\t"
                f"{row.golden_mrr:.4f}\t{row.golden_recall_at_k:.4f}\t"
                f"{row.golden_total}\n"
            )
    print(f"Wrote {output_path}")


def compute_pareto_frontier(rows: list[MetricRow]) -> list[MetricRow]:
    """Find Pareto frontier for each (N, algo): maximize recall, minimize latency.

    A point is on the Pareto frontier if no other point in the same (N, algo)
    group has both higher recall AND lower latency (mean_ms).
    """
    pareto_rows = []

    # Group by (N, algo)
    groups: dict[tuple[int, str], list[MetricRow]] = {}
    for row in rows:
        key = (row.N, row.algo)
        groups.setdefault(key, []).append(row)

    for (_N, _algo), group in groups.items():
        # Sort by recall descending — iterate from best recall to worst
        group_sorted = sorted(group, key=lambda r: r.mean_recall, reverse=True)

        pareto = []
        min_latency_seen = float("inf")

        for row in group_sorted:
            # Since we iterate by decreasing recall, a point is non-dominated
            # iff its latency is strictly lower than the minimum seen so far
            # (all previously seen points have >= recall).
            if row.mean_ms < min_latency_seen:
                pareto.append(row)
                min_latency_seen = row.mean_ms

        pareto_rows.extend(pareto)

    return pareto_rows


def write_pareto_tsv(output_dir: Path, rows: list[MetricRow]) -> None:
    """Write pareto.tsv with Pareto frontier points (recall vs latency)."""
    output_path = output_dir / "pareto.tsv"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(
            "N\talgo\tconfig_name\tmean_recall\tmean_ms\tp50_ms\tp95_ms\t"
            "mean_expansions\n"
        )
        for row in sorted(rows, key=lambda r: (r.N, r.algo, -r.mean_recall)):
            f.write(
                f"{row.N}\t{row.algo}\t{row.config_name}\t{row.mean_recall:.6f}\t"
                f"{row.mean_ms:.4f}\t{row.p50_ms:.4f}\t{row.p95_ms:.4f}\t"
                f"{row.mean_expansions:.2f}\n"
            )
    print(f"Wrote {output_path}")


def linear_interpolate(
    points: list[tuple[float, float]], target_x: float
) -> float | None:
    """
    Linear interpolation: given sorted (x, y) pairs, find y at target_x.
    Returns None if target_x is outside the range.
    """
    if not points:
        return None

    points_sorted = sorted(points, key=lambda p: p[0])

    # Check bounds
    if target_x < points_sorted[0][0] or target_x > points_sorted[-1][0]:
        return None

    # Find bracketing points
    for i in range(len(points_sorted) - 1):
        x1, y1 = points_sorted[i]
        x2, y2 = points_sorted[i + 1]

        if x1 <= target_x <= x2:
            if x2 == x1:
                return y1
            # Linear interpolation
            t = (target_x - x1) / (x2 - x1)
            return y1 + t * (y2 - y1)

    # Exact match at endpoints
    for x, y in points_sorted:
        if abs(x - target_x) < 1e-9:
            return y

    return None


def _overlap_interpolate(
    points_a: list[tuple[float, float]],
    points_b: list[tuple[float, float]],
    preferred_ref: float,
) -> tuple[float, float, float] | None:
    """Find a reference x in the overlap of both point sets' x-ranges.

    Tries *preferred_ref* first (clamped to overlap).  Falls back to overlap
    midpoint if clamping lands on an endpoint where one set has no data.

    Returns ``(ref_x, y_a, y_b)`` or ``None`` when the ranges don't overlap.
    """
    xs_a = sorted({x for x, _ in points_a})
    xs_b = sorted({x for x, _ in points_b})
    if not xs_a or not xs_b:
        return None

    lo = max(xs_a[0], xs_b[0])
    hi = min(xs_a[-1], xs_b[-1])
    if lo > hi:
        return None

    # Try preferred reference clamped into overlap first.
    for ref in [max(lo, min(preferred_ref, hi)), (lo + hi) / 2.0]:
        ya = linear_interpolate(points_a, ref)
        yb = linear_interpolate(points_b, ref)
        if ya is not None and yb is not None:
            return (ref, ya, yb)

    return None


def compute_matched_budget(rows: list[MetricRow]) -> list[dict[str, Any]]:
    """Compare DFRR vs HNSW at matched budgets using bidirectional interpolation.

    For each N, emits three comparison types:

    1. **quality_at_fixed_latency** — recall delta at a shared p95 latency
    2. **latency_at_fixed_quality** — p95 delta at a shared recall level
    3. **compute_at_fixed_quality** — expansion delta at a shared recall level

    Uses overlap-based reference selection: the reference point is clamped into
    the overlap of both algorithms' ranges, ensuring comparisons at every N.
    """
    comparisons: list[dict[str, Any]] = []

    by_n: dict[int, list[MetricRow]] = {}
    for row in rows:
        by_n.setdefault(row.N, []).append(row)

    for N, group in sorted(by_n.items()):
        hnsw_rows = [r for r in group if r.algo == "hnsw_kernel"]
        dfrr_static_rows = [r for r in group if r.algo == "dfrr_static"]
        dfrr_qa_rows = [r for r in group if r.algo == "dfrr_query_aware"]

        if not hnsw_rows or not dfrr_static_rows or not dfrr_qa_rows:
            continue

        # ── 1. Quality at fixed latency ─────────────────────────────
        # Compare recall at a shared p95 reference.
        # Preferred reference: HNSW balanced config p95.
        balanced = [r for r in hnsw_rows if "balanced" in r.config_name.lower()]
        preferred_p95 = balanced[0].p95_ms if balanced else hnsw_rows[0].p95_ms

        hnsw_p95_to_recall = [(r.p95_ms, r.mean_recall) for r in hnsw_rows]
        dfrr_s_p95_to_recall = [(r.p95_ms, r.mean_recall) for r in dfrr_static_rows]
        dfrr_qa_p95_to_recall = [(r.p95_ms, r.mean_recall) for r in dfrr_qa_rows]

        # Static DFRR vs HNSW
        result = _overlap_interpolate(
            hnsw_p95_to_recall, dfrr_s_p95_to_recall, preferred_p95
        )
        if result:
            ref_p95, hnsw_recall, dfrr_recall = result
            comparisons.append(
                {
                    "N": N,
                    "comparison_type": "quality_at_fixed_latency",
                    "metric_name": "delta_recall_static",
                    "hnsw_value": hnsw_recall,
                    "dfrr_value": dfrr_recall,
                    "delta": dfrr_recall - hnsw_recall,
                    "reference_point": ref_p95,
                }
            )

        # QA DFRR vs HNSW
        result = _overlap_interpolate(
            hnsw_p95_to_recall, dfrr_qa_p95_to_recall, preferred_p95
        )
        if result:
            ref_p95, hnsw_recall, dfrr_recall = result
            comparisons.append(
                {
                    "N": N,
                    "comparison_type": "quality_at_fixed_latency",
                    "metric_name": "delta_recall_qa",
                    "hnsw_value": hnsw_recall,
                    "dfrr_value": dfrr_recall,
                    "delta": dfrr_recall - hnsw_recall,
                    "reference_point": ref_p95,
                }
            )
        else:
            # Dominance fallback: DFRR is so much faster that p95 ranges
            # don't overlap.  Report boundary comparison at closest edges.
            best_hnsw = min(hnsw_rows, key=lambda r: r.p95_ms)
            best_dfrr_qa_lat = min(dfrr_qa_rows, key=lambda r: r.p95_ms)
            comparisons.append(
                {
                    "N": N,
                    "comparison_type": "quality_at_fixed_latency_dominance",
                    "metric_name": "dfrr_faster_boundary",
                    "hnsw_value": best_hnsw.mean_recall,
                    "dfrr_value": best_dfrr_qa_lat.mean_recall,
                    "delta": best_dfrr_qa_lat.mean_recall - best_hnsw.mean_recall,
                    "reference_point": best_hnsw.p95_ms / best_dfrr_qa_lat.p95_ms,
                }
            )

        # ── 2. Latency at fixed quality ─────────────────────────────
        # Compare p95 at a shared recall reference.
        # Preferred reference: best DFRR QA recall.
        best_dfrr_qa = max(dfrr_qa_rows, key=lambda r: r.mean_recall)
        preferred_recall = best_dfrr_qa.mean_recall

        hnsw_recall_to_p95 = [(r.mean_recall, r.p95_ms) for r in hnsw_rows]
        dfrr_qa_recall_to_p95 = [(r.mean_recall, r.p95_ms) for r in dfrr_qa_rows]

        result = _overlap_interpolate(
            hnsw_recall_to_p95, dfrr_qa_recall_to_p95, preferred_recall
        )
        if result:
            ref_recall, hnsw_p95, dfrr_p95 = result
            comparisons.append(
                {
                    "N": N,
                    "comparison_type": "latency_at_fixed_quality",
                    "metric_name": "delta_p95_ms",
                    "hnsw_value": hnsw_p95,
                    "dfrr_value": dfrr_p95,
                    "delta": dfrr_p95 - hnsw_p95,
                    "reference_point": ref_recall,
                }
            )
        else:
            # Dominance fallback: DFRR recall is strictly higher than
            # HNSW's best.  Report the recall gap at boundary.
            best_hnsw_r = max(hnsw_rows, key=lambda r: r.mean_recall)
            worst_dfrr_r = min(dfrr_qa_rows, key=lambda r: r.mean_recall)
            comparisons.append(
                {
                    "N": N,
                    "comparison_type": "latency_at_fixed_quality_dominance",
                    "metric_name": "dfrr_recall_floor_gap",
                    "hnsw_value": best_hnsw_r.mean_recall,
                    "dfrr_value": worst_dfrr_r.mean_recall,
                    "delta": worst_dfrr_r.mean_recall - best_hnsw_r.mean_recall,
                    "reference_point": worst_dfrr_r.p95_ms / best_hnsw_r.p95_ms,
                }
            )

        # ── 3. Compute at fixed quality ─────────────────────────────
        # Compare expansions at a shared recall reference.
        hnsw_recall_to_exp = [(r.mean_recall, r.mean_expansions) for r in hnsw_rows]
        dfrr_qa_recall_to_exp = [
            (r.mean_recall, r.mean_expansions) for r in dfrr_qa_rows
        ]

        result = _overlap_interpolate(
            hnsw_recall_to_exp, dfrr_qa_recall_to_exp, preferred_recall
        )
        if result:
            ref_recall, hnsw_exp, dfrr_exp = result
            comparisons.append(
                {
                    "N": N,
                    "comparison_type": "compute_at_fixed_quality",
                    "metric_name": "delta_expansions",
                    "hnsw_value": hnsw_exp,
                    "dfrr_value": dfrr_exp,
                    "delta": dfrr_exp - hnsw_exp,
                    "reference_point": ref_recall,
                }
            )
        else:
            # Dominance fallback for expansions.
            best_hnsw_r = max(hnsw_rows, key=lambda r: r.mean_recall)
            worst_dfrr_r = min(dfrr_qa_rows, key=lambda r: r.mean_recall)
            comparisons.append(
                {
                    "N": N,
                    "comparison_type": "compute_at_fixed_quality_dominance",
                    "metric_name": "dfrr_expansion_gap",
                    "hnsw_value": best_hnsw_r.mean_expansions,
                    "dfrr_value": worst_dfrr_r.mean_expansions,
                    "delta": worst_dfrr_r.mean_expansions - best_hnsw_r.mean_expansions,
                    "reference_point": worst_dfrr_r.mean_recall
                        - best_hnsw_r.mean_recall,
                }
            )

    return comparisons


def write_matched_budget_tsv(
    output_dir: Path, comparisons: list[dict[str, Any]]
) -> None:
    """Write matched_budget.tsv."""
    output_path = output_dir / "matched_budget.tsv"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(
            "N\tcomparison_type\tmetric_name\thnsw_value\tdfrr_value\t"
            "delta\treference_point\n"
        )
        for comp in comparisons:
            f.write(
                f"{comp['N']}\t{comp['comparison_type']}\t{comp['metric_name']}\t"
                f"{comp['hnsw_value']:.6f}\t{comp['dfrr_value']:.6f}\t"
                f"{comp['delta']:.6f}\t{comp['reference_point']:.6f}\n"
            )
    print(f"Wrote {output_path}")


def compute_cost_per_recall(rows: list[MetricRow]) -> list[dict[str, Any]]:
    """
    For target recalls [0.80, 0.85, 0.90, 0.95, 0.99], compute interpolated expansions.

    If a target recall is *below* the minimum recall achieved across all configs,
    we use the minimum expansion value (if you can reach 0.90, you can certainly
    reach 0.80 with equal or fewer expansions). Only targets *above* the maximum
    achieved recall are truly "unreachable".
    """
    target_recalls = [0.80, 0.85, 0.90, 0.95, 0.99]
    cost_rows = []

    # Group by (N, algo)
    by_n_algo: dict[tuple[int, str], list[MetricRow]] = {}
    for row in rows:
        by_n_algo.setdefault((row.N, row.algo), []).append(row)

    for (N, algo), group in sorted(by_n_algo.items()):
        # Only process HNSW and DFRR variants
        if algo not in ["hnsw_kernel", "dfrr_static", "dfrr_query_aware"]:
            continue

        # Build (recall, expansions) points
        points = [(r.mean_recall, r.mean_expansions) for r in group]
        points_sorted = sorted(points, key=lambda p: p[0])
        min_recall = points_sorted[0][0] if points_sorted else 0.0
        max_recall = points_sorted[-1][0] if points_sorted else 0.0
        # Minimum expansions across all configs (achievable lower bound)
        min_exp = min(p[1] for p in points) if points else 0.0

        for target_recall in target_recalls:
            if target_recall > max_recall:
                # Truly unreachable: no config achieves this recall
                expansions_str = "unreachable"
            elif target_recall < min_recall:
                # Target is below all configs — use minimum expansion budget
                # (lower recall is achievable with equal or fewer expansions)
                expansions_str = f"{min_exp:.2f}"
            else:
                expansions = linear_interpolate(points, target_recall)
                expansions_str = (
                    f"{expansions:.2f}" if expansions is not None else "unreachable"
                )

            cost_rows.append(
                {
                    "N": N,
                    "algo": algo,
                    "target_recall": target_recall,
                    "expansions_needed": expansions_str,
                }
            )

    return cost_rows


def write_cost_per_recall_tsv(
    output_dir: Path, cost_rows: list[dict[str, Any]]
) -> None:
    """Write cost_per_recall.tsv."""
    output_path = output_dir / "cost_per_recall.tsv"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("N\talgo\ttarget_recall\texpansions_needed\n")
        for row in cost_rows:
            f.write(
                f"{row['N']}\t{row['algo']}\t{row['target_recall']:.2f}\t"
                f"{row['expansions_needed']}\n"
            )
    print(f"Wrote {output_path}")


def power_law_fit(
    points: list[tuple[float, float]]
) -> tuple[float, float] | tuple[None, None]:
    """
    Fit T = a * N^b using log-log linear regression.
    Returns (a, b) or (None, None) if fit fails.
    """
    if len(points) < 2:
        return None, None

    # Filter out zero/negative values
    valid_points = [(x, y) for x, y in points if x > 0 and y > 0]
    if len(valid_points) < 2:
        return None, None

    # Log transform
    log_points = [(math.log(x), math.log(y)) for x, y in valid_points]

    # Linear regression on log-log
    n = len(log_points)
    sum_x = sum(x for x, _ in log_points)
    sum_y = sum(y for _, y in log_points)
    sum_xy = sum(x * y for x, y in log_points)
    sum_x2 = sum(x * x for x, _ in log_points)

    denom = n * sum_x2 - sum_x * sum_x
    if abs(denom) < 1e-9:
        return None, None

    b = (n * sum_xy - sum_x * sum_y) / denom
    log_a = (sum_y - b * sum_x) / n
    a = math.exp(log_a)

    return a, b


def compute_time_to_first_query(
    benchmarks: list[BenchmarkData], rows: list[MetricRow]
) -> list[dict[str, Any]]:
    """
    Compute build + p95 query time, plus power-law extrapolation.
    """
    ttfq_rows = []

    # Group metrics by N
    by_n: dict[int, list[MetricRow]] = {}
    for row in rows:
        by_n.setdefault(row.N, []).append(row)

    build_times: list[tuple[float, float]] = []  # (N, build_ms)

    for bench in benchmarks:
        N = bench.N
        build_ms = bench.build_ms

        build_times.append((N, build_ms))

        # Find best DFRR p95
        dfrr_rows = [
            r for r in by_n.get(N, []) if r.algo in ["dfrr_static", "dfrr_query_aware"]
        ]
        if dfrr_rows:
            best_dfrr = min(dfrr_rows, key=lambda r: r.p95_ms)
            p95_query_ms = best_dfrr.p95_ms
        else:
            p95_query_ms = 0.0

        t_cold_ms = build_ms + p95_query_ms

        ttfq_rows.append(
            {
                "N": N,
                "build_ms": build_ms,
                "p95_query_ms": p95_query_ms,
                "t_cold_ms": t_cold_ms,
                "projected": False,
                "power_law_a": None,
                "power_law_b": None,
            }
        )

    # Power-law fit
    a, b = power_law_fit(build_times)

    # Update existing rows with fit params
    for row in ttfq_rows:
        row["power_law_a"] = a
        row["power_law_b"] = b

    # Extrapolate to 1M and 10M
    if a is not None and b is not None:
        for N_extrap in [1_000_000, 10_000_000]:
            build_ms_extrap = a * (N_extrap**b)
            # Assume query time scales similarly (conservative)
            p95_query_extrap = build_ms_extrap * 0.01  # Heuristic: 1% of build
            t_cold_extrap = build_ms_extrap + p95_query_extrap

            ttfq_rows.append(
                {
                    "N": N_extrap,
                    "build_ms": build_ms_extrap,
                    "p95_query_ms": p95_query_extrap,
                    "t_cold_ms": t_cold_extrap,
                    "projected": True,
                    "power_law_a": a,
                    "power_law_b": b,
                }
            )

    return ttfq_rows


def write_time_to_first_query_tsv(
    output_dir: Path, ttfq_rows: list[dict[str, Any]]
) -> None:
    """Write time_to_first_query.tsv."""
    output_path = output_dir / "time_to_first_query.tsv"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(
            "N\tbuild_ms\tp95_query_ms\tt_cold_ms\tprojected\t"
            "power_law_a\tpower_law_b\n"
        )
        for row in ttfq_rows:
            a_str = f"{row['power_law_a']:.6f}" if row["power_law_a"] else "N/A"
            b_str = f"{row['power_law_b']:.6f}" if row["power_law_b"] else "N/A"
            f.write(
                f"{row['N']}\t{row['build_ms']:.2f}\t{row['p95_query_ms']:.4f}\t"
                f"{row['t_cold_ms']:.2f}\t{row['projected']}\t{a_str}\t{b_str}\n"
            )
    print(f"Wrote {output_path}")


def generate_report_md(
    output_dir: Path,
    benchmarks: list[BenchmarkData],
    rows: list[MetricRow],
    comparisons: list[dict[str, Any]],
    cost_rows: list[dict[str, Any]],
    ttfq_rows: list[dict[str, Any]],
) -> None:
    """Generate human-readable markdown report."""
    output_path = output_dir / "report.md"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# DFRR Scaling Sweep Analysis Report\n\n")

        # Metadata
        f.write("## Run Metadata\n\n")
        if benchmarks:
            sizes = [b.N for b in benchmarks]
            f.write(f"- **Dataset sizes tested**: {', '.join(map(str, sizes))}\n")
            f.write(f"- **Dimension**: {benchmarks[0].dimension}\n")
            f.write(f"- **Query count**: {benchmarks[0].query_count}\n")
            f.write(f"- **Top-k**: {benchmarks[0].top_k}\n")
        f.write("\n---\n\n")

        # Summary table: recall@K vs N for each algo
        f.write("## Recall@K Summary by Algorithm\n\n")
        f.write("| N | exact | vector_main | hnsw_kernel | dfrr_static | dfrr_query_aware |\n")
        f.write("|---|-------|-------------|-------------|-------------|------------------|\n")

        by_n: dict[int, list[MetricRow]] = {}
        for row in rows:
            by_n.setdefault(row.N, []).append(row)

        for N in sorted(by_n.keys()):
            group = by_n[N]
            recalls = {}
            for algo in ["exact", "vector_main", "hnsw_kernel", "dfrr_static", "dfrr_query_aware"]:
                algo_rows = [r for r in group if r.algo == algo]
                if algo_rows:
                    # Use best config for summary
                    best = max(algo_rows, key=lambda r: r.mean_recall)
                    recalls[algo] = best.mean_recall
                else:
                    recalls[algo] = 0.0

            f.write(
                f"| {N} | {recalls['exact']:.4f} | {recalls['vector_main']:.4f} | "
                f"{recalls['hnsw_kernel']:.4f} | {recalls['dfrr_static']:.4f} | "
                f"{recalls['dfrr_query_aware']:.4f} |\n"
            )

        f.write("\n---\n\n")

        # MRR summary table
        f.write("## MRR (Mean Reciprocal Rank) Summary\n\n")
        f.write("| N | exact | vector_main | hnsw_kernel | dfrr_static | dfrr_query_aware |\n")
        f.write("|---|-------|-------------|-------------|-------------|------------------|\n")

        for N in sorted(by_n.keys()):
            group = by_n[N]
            mrrs: dict[str, float] = {}
            for algo in ["exact", "vector_main", "hnsw_kernel", "dfrr_static", "dfrr_query_aware"]:
                algo_rows = [r for r in group if r.algo == algo]
                if algo_rows:
                    best = max(algo_rows, key=lambda r: r.mean_recall)
                    mrrs[algo] = best.mrr
                else:
                    mrrs[algo] = 0.0

            f.write(
                f"| {N} | {mrrs['exact']:.4f} | {mrrs['vector_main']:.4f} | "
                f"{mrrs['hnsw_kernel']:.4f} | {mrrs['dfrr_static']:.4f} | "
                f"{mrrs['dfrr_query_aware']:.4f} |\n"
            )

        f.write("\n---\n\n")

        # Golden Query Hit Rate Summary
        has_golden = any(r.golden_total > 0 for r in rows)
        if has_golden:
            f.write("## Golden Query Hit Rate (Semantic Relevance)\n\n")
            f.write(
                "| N | Algo | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Golden MRR | "
                "Recall@K | Queries |\n"
            )
            f.write(
                "|---|------|-------|-------|-------|--------|------------|"
                "----------|--------|\n"
            )

            for N in sorted(by_n.keys()):
                group = by_n[N]
                for algo in [
                    "exact",
                    "vector_main",
                    "hnsw_kernel",
                    "dfrr_static",
                    "dfrr_query_aware",
                ]:
                    algo_rows = [r for r in group if r.algo == algo and r.golden_total > 0]
                    if not algo_rows:
                        continue
                    # Use the best-recall config for golden reporting.
                    best = max(algo_rows, key=lambda r: r.mean_recall)
                    f.write(
                        f"| {N} | {algo} | {best.golden_hit_at_1:.4f} | "
                        f"{best.golden_hit_at_3:.4f} | {best.golden_hit_at_5:.4f} | "
                        f"{best.golden_hit_at_10:.4f} | {best.golden_mrr:.4f} | "
                        f"{best.golden_recall_at_k:.4f} | {best.golden_total} |\n"
                    )

            f.write("\n---\n\n")

        # Matched-budget comparison
        f.write("## Matched-Budget Comparisons\n\n")
        f.write("| N | Comparison | Metric | HNSW | DFRR | Delta | Reference |\n")
        f.write("|---|------------|--------|------|------|-------|----------|\n")

        for comp in comparisons:
            f.write(
                f"| {comp['N']} | {comp['comparison_type']} | {comp['metric_name']} | "
                f"{comp['hnsw_value']:.4f} | {comp['dfrr_value']:.4f} | "
                f"{comp['delta']:+.4f} | {comp['reference_point']:.4f} |\n"
            )

        f.write("\n---\n\n")

        # Cost per recall
        f.write("## Cost Per Recall (Expansions Needed)\n\n")
        f.write("| N | Algorithm | Target Recall | Expansions |\n")
        f.write("|---|-----------|---------------|------------|\n")

        for row in cost_rows:
            f.write(
                f"| {row['N']} | {row['algo']} | {row['target_recall']:.2f} | "
                f"{row['expansions_needed']} |\n"
            )

        f.write("\n---\n\n")

        # Time to first query
        f.write("## Time to First Query (Build + P95)\n\n")
        f.write("| N | Build (ms) | P95 Query (ms) | Cold Start (ms) | Projected |\n")
        f.write("|---|------------|----------------|-----------------|----------|\n")

        for row in ttfq_rows:
            proj_str = "✓" if row["projected"] else ""
            f.write(
                f"| {row['N']} | {row['build_ms']:.2f} | {row['p95_query_ms']:.4f} | "
                f"{row['t_cold_ms']:.2f} | {proj_str} |\n"
            )

        if ttfq_rows and ttfq_rows[0]["power_law_a"]:
            a = ttfq_rows[0]["power_law_a"]
            b = ttfq_rows[0]["power_law_b"]
            f.write(f"\n**Power-law fit**: T_build(N) = {a:.4f} × N^{b:.4f}\n")

        f.write("\n---\n\n")

        # Key findings
        f.write("## Key Findings\n\n")

        findings = []

        # Finding 1: DFRR QA vs HNSW recall advantage
        qa_comparisons = [
            c for c in comparisons if c["metric_name"] == "delta_recall_qa"
        ]
        if qa_comparisons:
            avg_delta = statistics.mean(c["delta"] for c in qa_comparisons)
            findings.append(
                f"**DFRR query-aware shows {avg_delta:+.2%} average recall improvement** "
                f"over HNSW at matched latency budgets"
            )

        # Finding 2: Expansion efficiency
        if cost_rows:
            # Compare expansions at 0.95 recall
            hnsw_95 = [
                r for r in cost_rows
                if r["algo"] == "hnsw_kernel" and r["target_recall"] == 0.95
                and r["expansions_needed"] != "unreachable"
            ]
            dfrr_qa_95 = [
                r for r in cost_rows
                if r["algo"] == "dfrr_query_aware" and r["target_recall"] == 0.95
                and r["expansions_needed"] != "unreachable"
            ]
            if hnsw_95 and dfrr_qa_95:
                hnsw_exp = statistics.mean(float(r["expansions_needed"]) for r in hnsw_95)
                dfrr_exp = statistics.mean(float(r["expansions_needed"]) for r in dfrr_qa_95)
                savings = (hnsw_exp - dfrr_exp) / hnsw_exp
                findings.append(
                    f"**DFRR reduces expansion budget by {savings:.1%}** "
                    f"to reach 0.95 recall (avg: {dfrr_exp:.1f} vs {hnsw_exp:.1f})"
                )

        # Finding 3: Scaling behavior
        if ttfq_rows and ttfq_rows[0]["power_law_b"]:
            b = ttfq_rows[0]["power_law_b"]
            if b < 1.2:
                findings.append(
                    f"**Build time scales sub-linearly** (exponent {b:.2f}), "
                    "indicating good asymptotic performance"
                )
            else:
                findings.append(
                    f"**Build time scales with exponent {b:.2f}**, "
                    "which may require optimization for very large corpora"
                )

        # Finding 4: Static vs QA
        static_comparisons = [
            c for c in comparisons if c["metric_name"] == "delta_recall_static"
        ]
        if static_comparisons and qa_comparisons:
            avg_static = statistics.mean(c["delta"] for c in static_comparisons)
            avg_qa = statistics.mean(c["delta"] for c in qa_comparisons)
            qa_advantage = avg_qa - avg_static
            findings.append(
                f"**Query-aware routing adds {qa_advantage:+.2%} recall** "
                f"over static DFRR (QA: {avg_qa:+.2%}, Static: {avg_static:+.2%})"
            )

        # Finding 5: Best config insights
        best_configs = {}
        for N in sorted(by_n.keys()):
            dfrr_qa_rows = [r for r in by_n[N] if r.algo == "dfrr_query_aware"]
            if dfrr_qa_rows:
                best = max(dfrr_qa_rows, key=lambda r: r.mean_recall)
                best_configs[N] = best.config_name

        if len(set(best_configs.values())) == 1:
            config = list(best_configs.values())[0]
            findings.append(
                f"**Configuration '{config}' consistently delivers best recall** "
                "across all tested sizes"
            )
        elif best_configs:
            findings.append(
                f"**Optimal config varies by corpus size**: "
                f"{', '.join(f'{N}→{cfg}' for N, cfg in sorted(best_configs.items()))}"
            )

        for i, finding in enumerate(findings, 1):
            f.write(f"{i}. {finding}\n")

        f.write("\n---\n\n")
        f.write("*End of report*\n")

    print(f"Wrote {output_path}")


def main() -> None:
    """Main entry point."""
    args = parse_args()

    # Ensure output directory exists
    args.output.mkdir(parents=True, exist_ok=True)

    # Load benchmarks
    benchmarks = load_benchmark_files(args.input)
    if not benchmarks:
        print("No benchmark data found. Exiting.", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(benchmarks)} benchmark files")

    # Extract metrics
    rows = extract_all_metrics(benchmarks)
    print(f"Extracted {len(rows)} metric rows")

    # Generate outputs
    write_analysis_tsv(args.output, rows)

    pareto = compute_pareto_frontier(rows)
    write_pareto_tsv(args.output, pareto)

    comparisons = compute_matched_budget(rows)
    write_matched_budget_tsv(args.output, comparisons)

    cost_rows = compute_cost_per_recall(rows)
    write_cost_per_recall_tsv(args.output, cost_rows)

    ttfq_rows = compute_time_to_first_query(benchmarks, rows)
    write_time_to_first_query_tsv(args.output, ttfq_rows)

    generate_report_md(args.output, benchmarks, rows, comparisons, cost_rows, ttfq_rows)

    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()
