#!/usr/bin/env python3
"""Evaluate P06.C1.06 adoption criteria from bench + profile artifacts."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class BenchPoint:
    size: int
    best_config: str
    mean_ms: float
    mean_recall: float


@dataclass
class RecallComparison:
    size: int
    baseline_recall: float
    current_recall: float
    regression_pp: float
    pass_threshold: bool


@dataclass
class GateReport:
    wall_reduction_pct: float
    materialization_reduction_pct: float
    wall_pass: bool
    materialization_pass: bool
    recall_checks: list[RecallComparison]
    recall_pass: bool
    all_pass: bool


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_dfrr_point(path: Path) -> BenchPoint:
    data = load_json(path)
    configs = data.get("configs") or []
    best_name = data.get("best_query_aware_config")

    selected = None
    if best_name is not None:
        for config in configs:
            if (config.get("config") or {}).get("name") == best_name:
                selected = config
                break

    if selected is None and configs:
        # Fallback: choose highest recall, then lowest latency.
        selected = sorted(
            configs,
            key=lambda cfg: (
                -float(((cfg.get("dfrr_query_aware") or {}).get("mean_recall") or 0.0)),
                float(((cfg.get("dfrr_query_aware") or {}).get("mean_ms") or 1e18)),
            ),
        )[0]
        best_name = (selected.get("config") or {}).get("name") or "<unknown>"

    if selected is None:
        raise ValueError(f"no configs in benchmark file: {path}")

    query_metrics = selected.get("dfrr_query_aware") or {}
    size = int(data.get("max_chunks") or 0)
    return BenchPoint(
        size=size,
        best_config=str(best_name),
        mean_ms=float(query_metrics.get("mean_ms") or 0.0),
        mean_recall=float(query_metrics.get("mean_recall") or 0.0),
    )


def evaluate_gate(args: argparse.Namespace) -> GateReport:
    profile = load_json(args.profile_report_json)

    current_materialization_pct = float(profile.get("materialization_pct") or 0.0)
    current_dfrr_wall_ms = float(profile.get("dfrr_wall_ms") or 0.0)

    wall_reduction_pct = (
        (args.baseline_dfrr_wall_ms - current_dfrr_wall_ms) / args.baseline_dfrr_wall_ms * 100.0
        if args.baseline_dfrr_wall_ms > 0
        else 0.0
    )
    materialization_reduction_pct = (
        (args.baseline_materialization_pct - current_materialization_pct)
        / args.baseline_materialization_pct
        * 100.0
        if args.baseline_materialization_pct > 0
        else 0.0
    )

    recall_checks: list[RecallComparison] = []
    for size in args.sizes:
        baseline_path = args.baseline_bench_dir / f"bench_N{size}.json"
        current_path = args.current_bench_dir / f"bench_N{size}.json"
        baseline = load_dfrr_point(baseline_path)
        current = load_dfrr_point(current_path)

        regression_pp = (baseline.mean_recall - current.mean_recall) * 100.0
        recall_checks.append(
            RecallComparison(
                size=size,
                baseline_recall=baseline.mean_recall,
                current_recall=current.mean_recall,
                regression_pp=regression_pp,
                pass_threshold=regression_pp <= args.recall_tolerance_pp,
            )
        )

    wall_pass = wall_reduction_pct >= args.wall_reduction_threshold_pct
    materialization_pass = (
        materialization_reduction_pct >= args.materialization_reduction_threshold_pct
    )
    recall_pass = all(check.pass_threshold for check in recall_checks)
    all_pass = wall_pass and materialization_pass and recall_pass and args.determinism_pass

    return GateReport(
        wall_reduction_pct=wall_reduction_pct,
        materialization_reduction_pct=materialization_reduction_pct,
        wall_pass=wall_pass,
        materialization_pass=materialization_pass,
        recall_checks=recall_checks,
        recall_pass=recall_pass,
        all_pass=all_pass,
    )


def print_report(args: argparse.Namespace, report: GateReport) -> None:
    verdict = "PASS" if report.all_pass else "FAIL"
    print("---")
    print("P06.C1.06 Adoption Gate")
    print()
    print(f"Verdict: {verdict}")
    print()
    print("Criteria")
    print(
        f"- Wall-time reduction vs baseline profile ({args.baseline_dfrr_wall_ms:.1f} ms): "
        f"{report.wall_reduction_pct:+.1f}% "
        f"(threshold >= {args.wall_reduction_threshold_pct:.1f}%) "
        f"-> {'PASS' if report.wall_pass else 'FAIL'}"
    )
    print(
        f"- Materialization reduction vs baseline profile ({args.baseline_materialization_pct:.1f}%): "
        f"{report.materialization_reduction_pct:+.1f}% "
        f"(threshold >= {args.materialization_reduction_threshold_pct:.1f}%) "
        f"-> {'PASS' if report.materialization_pass else 'FAIL'}"
    )

    print(
        f"- Recall regression tolerance: <= {args.recall_tolerance_pp:.2f} pp "
        f"-> {'PASS' if report.recall_pass else 'FAIL'}"
    )
    for check in report.recall_checks:
        print(
            f"  size={check.size}: baseline={check.baseline_recall:.4f}, "
            f"current={check.current_recall:.4f}, regression={check.regression_pp:+.2f} pp "
            f"-> {'PASS' if check.pass_threshold else 'FAIL'}"
        )

    print(
        f"- Deterministic ordering regression test status supplied: "
        f"{'PASS' if args.determinism_pass else 'FAIL'}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate P06.C1 adoption criteria from benchmark/profile artifacts"
    )
    parser.add_argument(
        "--baseline-bench-dir",
        type=Path,
        default=Path("benchmarks/data/scaling"),
        help="Directory containing baseline bench_N{size}.json files",
    )
    parser.add_argument(
        "--current-bench-dir",
        type=Path,
        required=True,
        help="Directory containing current bench_N{size}.json files",
    )
    parser.add_argument(
        "--profile-report-json",
        type=Path,
        required=True,
        help="JSON output from parse-samply-profile.py --json",
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[10000, 25000],
        help="Benchmark sizes to compare for recall regression",
    )
    parser.add_argument(
        "--baseline-materialization-pct",
        type=float,
        default=44.2,
        help="Baseline DFRR materialization percent",
    )
    parser.add_argument(
        "--baseline-dfrr-wall-ms",
        type=float,
        default=561.0,
        help="Baseline DFRR wall time in ms",
    )
    parser.add_argument(
        "--wall-reduction-threshold-pct",
        type=float,
        default=20.0,
        help="Required wall-time reduction percent",
    )
    parser.add_argument(
        "--materialization-reduction-threshold-pct",
        type=float,
        default=30.0,
        help="Required materialization reduction percent",
    )
    parser.add_argument(
        "--recall-tolerance-pp",
        type=float,
        default=0.5,
        help="Maximum allowed recall regression in percentage points",
    )
    parser.add_argument(
        "--determinism-pass",
        action="store_true",
        help="Set when deterministic ordering tests were re-run and passed",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    report = evaluate_gate(args)
    if args.json:
        payload = {
            "wall_reduction_pct": report.wall_reduction_pct,
            "materialization_reduction_pct": report.materialization_reduction_pct,
            "wall_pass": report.wall_pass,
            "materialization_pass": report.materialization_pass,
            "recall_pass": report.recall_pass,
            "all_pass": report.all_pass,
            "recall_checks": [
                {
                    "size": check.size,
                    "baseline_recall": check.baseline_recall,
                    "current_recall": check.current_recall,
                    "regression_pp": check.regression_pp,
                    "pass_threshold": check.pass_threshold,
                }
                for check in report.recall_checks
            ],
            "determinism_pass": bool(args.determinism_pass),
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print_report(args, report)

    return 0 if report.all_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
