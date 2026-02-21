#!/usr/bin/env python3
"""
bench-analyze-charts.py

Generates benchmark visualization charts from TSV files produced by bench-analyze-tables.py.

Usage:
    python3 scripts/bench-analyze-charts.py --input benchmarks/data/scaling/ --output benchmarks/data/scaling/charts/
"""

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LogNorm
import numpy as np


# Color scheme for algorithms
ALGO_COLORS = {
    "hnsw_kernel": "#2196F3",      # blue
    "dfrr_static": "#FF9800",      # orange
    "dfrr_query_aware": "#4CAF50"  # green
}

ALGO_LABELS = {
    "hnsw_kernel": "HNSW Kernel",
    "dfrr_static": "DFRR Static",
    "dfrr_query_aware": "DFRR Query-Aware"
}

# Algorithms that track expansion counts (exclude exact/vector_main which report 0)
EXPANSION_ALGOS = {"hnsw_kernel", "dfrr_static", "dfrr_query_aware"}

# K values for multi-K recall charts and their visual styles
K_VALUES = [1, 3, 5, 10]
K_STYLES = {
    1:  {'linestyle': '--',  'marker': 'v', 'markersize': 6},
    3:  {'linestyle': '-.',  'marker': 's', 'markersize': 6},
    5:  {'linestyle': ':',   'marker': 'D', 'markersize': 6},
    10: {'linestyle': '-',   'marker': 'o', 'markersize': 8},
}
K_COLORS = {
    1:  '#E91E63',  # pink-red (strictest)
    3:  '#FF9800',  # orange
    5:  '#2196F3',  # blue
    10: '#4CAF50',  # green (most lenient)
}


def read_tsv(filepath: Path) -> List[Dict[str, str]]:
    """Read TSV file and return list of row dictionaries."""
    if not filepath.exists():
        print(f"Warning: {filepath} not found, skipping", file=sys.stderr)
        return []

    rows = []
    with open(filepath, 'r') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            rows.append(row)

    return rows


def plot_recall_vs_n(data: List[Dict], output_dir: Path):
    """Chart 1: Recall@K vs Corpus Size."""
    if not data:
        print("Skipping recall_vs_N.png (no data)")
        return

    # Filter for s5_high_recall config and comparable algorithms only
    filtered = [row for row in data
                if row['config_name'] == 's5_high_recall'
                and row['algo'] in EXPANSION_ALGOS]
    if not filtered:
        print("Skipping recall_vs_N.png (no s5_high_recall config)")
        return

    # Group by algorithm
    by_algo = {}
    for row in filtered:
        algo = row['algo']
        if algo not in by_algo:
            by_algo[algo] = {'N': [], 'recall': []}
        by_algo[algo]['N'].append(int(row['N']))
        by_algo[algo]['recall'].append(float(row['mean_recall']))

    # Sort by N for proper line plotting
    for algo in by_algo:
        sorted_pairs = sorted(zip(by_algo[algo]['N'], by_algo[algo]['recall']))
        by_algo[algo]['N'] = [p[0] for p in sorted_pairs]
        by_algo[algo]['recall'] = [p[1] for p in sorted_pairs]

    plt.figure(figsize=(10, 6))
    for algo in sorted(by_algo.keys()):
        plt.plot(by_algo[algo]['N'], by_algo[algo]['recall'],
                marker='o', linewidth=2, markersize=8,
                color=ALGO_COLORS.get(algo, '#999999'),
                label=ALGO_LABELS.get(algo, algo))

    plt.xscale('log')
    plt.xlabel('Corpus Size (N)', fontsize=12)
    plt.ylabel('Recall@K', fontsize=12)
    plt.title('Recall@K vs Corpus Size (best config)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.05)
    plt.tight_layout()

    output_path = output_dir / 'recall_vs_N.png'
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Generated: {output_path}")


def plot_expansions_vs_n(data: List[Dict], output_dir: Path):
    """Chart 2: Distance Evaluations vs Corpus Size."""
    if not data:
        print("Skipping expansions_vs_N.png (no data)")
        return

    # Filter for s5_high_recall config and expansion-tracked algorithms only
    filtered = [row for row in data
                if row['config_name'] == 's5_high_recall'
                and row['algo'] in EXPANSION_ALGOS]
    if not filtered:
        print("Skipping expansions_vs_N.png (no s5_high_recall config)")
        return

    # Group by algorithm
    by_algo = {}
    for row in filtered:
        algo = row['algo']
        if algo not in by_algo:
            by_algo[algo] = {'N': [], 'expansions': []}
        by_algo[algo]['N'].append(int(row['N']))
        by_algo[algo]['expansions'].append(float(row['mean_expansions']))

    # Sort by N
    for algo in by_algo:
        sorted_pairs = sorted(zip(by_algo[algo]['N'], by_algo[algo]['expansions']))
        by_algo[algo]['N'] = [p[0] for p in sorted_pairs]
        by_algo[algo]['expansions'] = [p[1] for p in sorted_pairs]

    plt.figure(figsize=(10, 6))
    for algo in sorted(by_algo.keys()):
        plt.plot(by_algo[algo]['N'], by_algo[algo]['expansions'],
                marker='s', linewidth=2, markersize=8,
                color=ALGO_COLORS.get(algo, '#999999'),
                label=ALGO_LABELS.get(algo, algo))

    plt.xscale('log')
    plt.xlabel('Corpus Size (N)', fontsize=12)
    plt.ylabel('Mean Expansions per Query', fontsize=12)
    plt.title('Mean Expansions vs Corpus Size (best config)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_path = output_dir / 'expansions_vs_N.png'
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Generated: {output_path}")


def plot_pareto_frontier(data: List[Dict], output_dir: Path):
    """Chart 3: Pareto Frontier — Recall (X) vs Latency (Y).

    Classic ANN benchmark chart: each config is a point, the Pareto frontier
    connects non-dominated points where improving recall costs more latency.
    One subplot per corpus size N.
    """
    if not data:
        print("Skipping pareto_frontier.png (no data)")
        return

    # Filter to expansion-tracked algorithms only (exclude exact/vector_main)
    data = [row for row in data if row['algo'] in EXPANSION_ALGOS]

    # Latency column: prefer mean_ms, fall back to mean_expansions for older TSVs
    has_latency = 'mean_ms' in data[0] if data else False
    latency_col = 'mean_ms' if has_latency else 'mean_expansions'
    latency_label = 'Mean Latency (ms)' if has_latency else 'Mean Expansions'

    # Group by N
    n_values = sorted(set(int(row['N']) for row in data))
    if not n_values:
        print("Skipping pareto_frontier.png (no N values)")
        return

    # Determine grid layout
    n_panels = len(n_values)
    cols = min(n_panels, 3)
    rows = (n_panels + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows), squeeze=False)
    axes_flat = axes.flatten()

    for idx, n in enumerate(n_values):
        if idx >= len(axes_flat):
            break

        ax = axes_flat[idx]
        n_data = [row for row in data if int(row['N']) == n]

        # Group by algorithm
        by_algo: dict = {}
        for row in n_data:
            algo = row['algo']
            if algo not in by_algo:
                by_algo[algo] = {'recall': [], 'latency': []}
            by_algo[algo]['recall'].append(float(row['mean_recall']))
            by_algo[algo]['latency'].append(float(row[latency_col]))

        # Plot each algorithm — X=latency, Y=recall (up-and-left is better)
        for algo in sorted(by_algo.keys()):
            # Sort by latency for line plotting (left-to-right)
            sorted_pairs = sorted(
                zip(by_algo[algo]['latency'], by_algo[algo]['recall'])
            )
            latencies = [p[0] for p in sorted_pairs]
            recalls = [p[1] for p in sorted_pairs]

            color = ALGO_COLORS.get(algo, '#999999')
            label = ALGO_LABELS.get(algo, algo)

            ax.scatter(latencies, recalls, s=50, alpha=0.6, color=color,
                       edgecolors='white', linewidths=0.5, zorder=3)
            ax.plot(latencies, recalls, linewidth=2, color=color, label=label,
                    alpha=0.8, zorder=2)

        ax.set_xlabel(latency_label, fontsize=10)
        ax.set_ylabel('Mean Recall@10', fontsize=10)
        ax.set_title(f'N={n:,}', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0.6, 1.05)

    # Hide unused subplots
    for idx in range(n_panels, len(axes_flat)):
        axes_flat[idx].axis('off')

    # Shared legend from first subplot
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, fontsize=11,
              bbox_to_anchor=(0.5, 0.98))

    fig.suptitle('Pareto Frontier — Latency vs Recall', fontsize=14,
                 fontweight='bold', y=1.01)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    output_path = output_dir / 'pareto_frontier.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Generated: {output_path}")


def plot_cost_per_recall(data: List[Dict], output_dir: Path):
    """Chart 4: Cost per Recall Heatmap."""
    if not data:
        print("Skipping cost_per_recall.png (no data)")
        return

    algos = sorted(set(row['algo'] for row in data))
    n_values = sorted(set(int(row['N']) for row in data))
    recall_targets = sorted(set(float(row['target_recall']) for row in data))

    if not algos or not n_values or not recall_targets:
        print("Skipping cost_per_recall.png (insufficient data)")
        return

    # Create side-by-side heatmaps
    fig, axes = plt.subplots(1, len(algos), figsize=(6 * len(algos), 6))
    if len(algos) == 1:
        axes = [axes]

    for idx, algo in enumerate(algos):
        ax = axes[idx]
        algo_data = [row for row in data if row['algo'] == algo]

        # Build matrix: rows=N, cols=recall_targets
        matrix = np.full((len(n_values), len(recall_targets)), np.nan)

        for row in algo_data:
            n_idx = n_values.index(int(row['N']))
            recall_idx = recall_targets.index(float(row['target_recall']))
            exp = row['expansions_needed']
            if exp == 'unreachable':
                matrix[n_idx, recall_idx] = -1  # Special marker
            else:
                matrix[n_idx, recall_idx] = float(exp)

        # Mask for unreachable cells
        masked_matrix = np.ma.masked_where(matrix == -1, matrix)

        # Plot heatmap
        im = ax.imshow(masked_matrix, cmap='viridis', aspect='auto',
                      norm=LogNorm(vmin=max(1, np.nanmin(masked_matrix)),
                                  vmax=np.nanmax(masked_matrix)))

        # Annotate cells
        for i in range(len(n_values)):
            for j in range(len(recall_targets)):
                val = matrix[i, j]
                if val == -1:
                    text = 'N/A'
                    color = 'gray'
                elif not np.isnan(val):
                    text = f'{int(val)}'
                    color = 'white' if val > np.nanmedian(masked_matrix) else 'black'
                else:
                    continue
                ax.text(j, i, text, ha='center', va='center',
                       color=color, fontsize=9)

        # Labels
        ax.set_xticks(range(len(recall_targets)))
        ax.set_xticklabels([f'{r:.2f}' for r in recall_targets], fontsize=9)
        ax.set_yticks(range(len(n_values)))
        ax.set_yticklabels([f'{n:,}' for n in n_values], fontsize=9)
        ax.set_xlabel('Target Recall', fontsize=10)
        ax.set_ylabel('Corpus Size (N)', fontsize=10)
        ax.set_title(ALGO_LABELS.get(algo, algo), fontsize=11, fontweight='bold')

    # Shared colorbar
    fig.colorbar(im, ax=axes, orientation='horizontal',
                fraction=0.05, pad=0.1, label='Expansions Needed (log scale)')

    plt.tight_layout()

    output_path = output_dir / 'cost_per_recall.png'
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Generated: {output_path}")


def plot_p_hit_curves(data: List[Dict], output_dir: Path):
    """Chart 5: RAG Answer Quality (p_hit)."""
    if not data:
        print("Skipping p_hit_curves.png (no data)")
        return

    # Filter for s5_high_recall config and expansion-tracked algorithms only
    filtered = [row for row in data
                if row['config_name'] == 's5_high_recall'
                and row['algo'] in EXPANSION_ALGOS]
    if not filtered:
        print("Skipping p_hit_curves.png (no s5_high_recall config)")
        return

    # Group by algorithm
    by_algo = {}
    for row in filtered:
        algo = row['algo']
        if 'p_hit_10' not in row or not row['p_hit_10']:
            continue
        if algo not in by_algo:
            by_algo[algo] = {'N': [], 'p_hit': []}
        by_algo[algo]['N'].append(int(row['N']))
        by_algo[algo]['p_hit'].append(float(row['p_hit_10']))

    # Sort by N
    for algo in by_algo:
        sorted_pairs = sorted(zip(by_algo[algo]['N'], by_algo[algo]['p_hit']))
        by_algo[algo]['N'] = [p[0] for p in sorted_pairs]
        by_algo[algo]['p_hit'] = [p[1] for p in sorted_pairs]

    plt.figure(figsize=(10, 6))
    for algo in sorted(by_algo.keys()):
        plt.plot(by_algo[algo]['N'], by_algo[algo]['p_hit'],
                marker='D', linewidth=2, markersize=8,
                color=ALGO_COLORS.get(algo, '#999999'),
                label=ALGO_LABELS.get(algo, algo))

    plt.xscale('log')
    plt.xlabel('Corpus Size (N)', fontsize=12)
    plt.ylabel('p_hit(K=10)', fontsize=12)
    plt.title('p_hit(K=10) vs Corpus Size — RAG Answer Quality Proxy',
             fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.05)

    # Add annotation
    plt.text(0.02, 0.98,
            'p_hit(K) = probability that the true answer\nappears in the top-K retrieved chunks',
            transform=plt.gca().transAxes, fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.tight_layout()

    output_path = output_dir / 'p_hit_curves.png'
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Generated: {output_path}")


def plot_recall_at_k_vs_n(data: List[Dict], output_dir: Path):
    """Chart 6: Recall@K breakdown — one subplot per algorithm, lines for K=1,3,5,10."""
    if not data:
        print("Skipping recall_at_k_vs_N.png (no data)")
        return

    # Filter for s5_high_recall config and expansion-tracked algorithms only
    filtered = [row for row in data
                if row['config_name'] == 's5_high_recall'
                and row['algo'] in EXPANSION_ALGOS]
    if not filtered:
        print("Skipping recall_at_k_vs_N.png (no s5_high_recall config)")
        return

    # Check if multi-K columns exist (older TSVs may lack them)
    if 'mean_recall_at_1' not in filtered[0]:
        print("Skipping recall_at_k_vs_N.png (no multi-K recall columns in TSV)")
        return

    # Map K values to TSV column names
    k_column_map = {
        1: 'mean_recall_at_1',
        3: 'mean_recall_at_3',
        5: 'mean_recall_at_5',
        10: 'mean_recall',  # recall@10 is the primary mean_recall
    }

    algo_order = ["hnsw_kernel", "dfrr_static", "dfrr_query_aware"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)

    for ax_idx, algo in enumerate(algo_order):
        ax = axes[ax_idx]
        algo_data = [row for row in filtered if row['algo'] == algo]

        if not algo_data:
            ax.set_title(ALGO_LABELS.get(algo, algo), fontsize=12, fontweight='bold')
            ax.text(0.5, 0.5, 'No data', transform=ax.transAxes,
                    ha='center', va='center', fontsize=12, color='gray')
            continue

        for k in K_VALUES:
            col = k_column_map[k]
            if col not in algo_data[0] or not algo_data[0][col]:
                continue

            # Collect (N, recall) pairs
            points = []
            for row in algo_data:
                try:
                    points.append((int(row['N']), float(row[col])))
                except (ValueError, KeyError):
                    continue

            if not points:
                continue

            # Sort by N
            points.sort()
            ns = [p[0] for p in points]
            recalls = [p[1] for p in points]

            style = K_STYLES[k]
            ax.plot(ns, recalls,
                    linestyle=style['linestyle'],
                    marker=style['marker'],
                    markersize=style['markersize'],
                    linewidth=2,
                    color=K_COLORS[k],
                    label=f'K={k}')

        ax.set_xscale('log')
        ax.set_xlabel('Corpus Size (N)', fontsize=11)
        if ax_idx == 0:
            ax.set_ylabel('Recall@K', fontsize=11)
        ax.set_title(ALGO_LABELS.get(algo, algo), fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=9, loc='lower left')

    fig.suptitle('Recall@K vs Corpus Size — Coverage Breakdown by Algorithm',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    output_path = output_dir / 'recall_at_k_vs_N.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Generated: {output_path}")


def plot_time_to_first_query(data: List[Dict], output_dir: Path):
    """Chart 7: Time-to-First-Query Projection."""
    if not data:
        print("Skipping time_to_first_query.png (no data)")
        return

    # Separate measured vs projected (case-insensitive: Python writes 'False'/'True')
    measured = [row for row in data if row['projected'].lower() == 'false']
    projected = [row for row in data if row['projected'].lower() == 'true']

    if not measured:
        print("Skipping time_to_first_query.png (no measured data)")
        return

    # Extract power law parameters (should be same across rows)
    if measured and 'power_law_a' in measured[0] and measured[0]['power_law_a']:
        a = float(measured[0]['power_law_a'])
        b = float(measured[0]['power_law_b'])
    else:
        a, b = None, None

    # Only show measured data (drop projected extrapolations for clarity)
    measured_sorted = sorted(measured, key=lambda r: int(r['N']))

    measured_n = [int(r['N']) for r in measured_sorted]
    measured_t_s = [float(r['t_cold_ms']) / 1000.0 for r in measured_sorted]

    plt.figure(figsize=(10, 6))

    # Plot measured points
    plt.plot(measured_n, measured_t_s, 'o-', linewidth=2, markersize=10,
            color='#2196F3', label='Measured')

    # Plot power law fit line (extend slightly beyond measured range)
    if a is not None and b is not None:
        fit_max_n = max(measured_n) * 2  # extend fit a bit past last measured point
        n_range = np.logspace(np.log10(min(measured_n)), np.log10(fit_max_n), 200)
        fit_t_s = (a * np.power(n_range, b)) / 1000.0
        plt.plot(n_range, fit_t_s, ':', linewidth=1.5, color='#9C27B0',
                label=f'Power-law fit: T = {a:.2e} × N^{b:.3f}')

    # Axes: log-scaled X, linear Y in seconds anchored at origin
    y_max = max(measured_t_s) * 1.25 if measured_t_s else 1.0

    plt.xscale('log')
    plt.xlim(left=min(measured_n) * 0.8, right=max(measured_n) * 2.5)
    plt.ylim(bottom=0, top=y_max)
    plt.xlabel('Corpus Size (N)', fontsize=12)
    plt.ylabel('T_cold (seconds)', fontsize=12)
    plt.title('Time-to-First-Meaningful-Query (cold start)',
             fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3, which='major')
    plt.grid(True, alpha=0.15, which='minor', axis='x')
    plt.tight_layout()

    output_path = output_dir / 'time_to_first_query.png'
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Generated: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Generate benchmark visualization charts from TSV analysis files'
    )
    parser.add_argument('--input', type=Path, required=True,
                       help='Input directory containing TSV files')
    parser.add_argument('--output', type=Path, required=True,
                       help='Output directory for PNG charts')

    args = parser.parse_args()

    # Create output directory
    args.output.mkdir(parents=True, exist_ok=True)

    # Read TSV files
    analysis_data = read_tsv(args.input / 'analysis.tsv')
    pareto_data = read_tsv(args.input / 'pareto.tsv')
    cost_data = read_tsv(args.input / 'cost_per_recall.tsv')
    time_data = read_tsv(args.input / 'time_to_first_query.tsv')

    # Generate charts
    print("Generating charts...")

    plot_recall_vs_n(analysis_data, args.output)
    plot_expansions_vs_n(analysis_data, args.output)
    plot_pareto_frontier(pareto_data, args.output)
    plot_cost_per_recall(cost_data, args.output)
    plot_p_hit_curves(analysis_data, args.output)
    plot_recall_at_k_vs_n(analysis_data, args.output)
    plot_time_to_first_query(time_data, args.output)

    print(f"\nAll charts saved to: {args.output}")


if __name__ == '__main__':
    main()
