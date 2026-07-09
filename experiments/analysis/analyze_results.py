"""
Statistical Analysis Script for Experiment Results
====================================================
Reads all run results, computes per-tier statistics, and generates
the tables and figures for the manuscript.

Usage:
    python -m experiments.analysis.analyze_results
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


RESULTS_DIR = Path(__file__).parent.parent / "results"


def load_results() -> pd.DataFrame:
    """Load all experiment results into a DataFrame."""
    records = []
    for f in RESULTS_DIR.rglob("*.json"):
        if f.name == "analysis_summary.json":
            continue
        with open(f, encoding="utf-8") as fp:
            payload = json.load(fp)

        items = payload if isinstance(payload, list) else [payload]
        for data in items:
            if not isinstance(data, dict) or "task_id" not in data:
                continue
            data = dict(data)
            data["_file"] = f.name
            data["_path"] = str(f.relative_to(RESULTS_DIR))
            data.setdefault("token_count_total", data.get("total_tokens", 0))
            data.setdefault("time_seconds", data.get("elapsed_sec", 0))
            data.setdefault("logic_consistency_score", data.get("score", 0))
            records.append(data)

    if not records:
        raise FileNotFoundError(f"No results found in {RESULTS_DIR}")

    df = pd.DataFrame(records)
    return df


def compute_per_task_medians(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute median metrics per task per condition (across repetitions).
    This produces the paired observations for statistical testing.
    """
    metrics = [
        "token_count_total",
        "logic_consistency_score",
        "exact_match_score",
        "time_seconds",
        "api_cost_usd",
    ]

    agg = df.groupby(["task_id", "condition"])[metrics].median().reset_index()
    return agg


def run_wilcoxon_test(
    graph_values: np.ndarray,
    flat_values: np.ndarray,
    metric_name: str,
    alpha_adj: float = 0.01,
) -> dict:
    """
    Run paired Wilcoxon signed-rank test (non-parametric).

    Args:
        graph_values: Metric values for graph-constrained condition
        flat_values: Metric values for flat baseline condition
        metric_name: Name of the metric being tested
        alpha_adj: Bonferroni-adjusted significance level (0.05/5 = 0.01)

    Returns:
        Dict with test results including Cliff's delta effect size
    """
    # Wilcoxon signed-rank test
    differences = graph_values - flat_values
    non_zero_diffs = differences[differences != 0]

    if len(non_zero_diffs) < 5:
        return {
            "metric": metric_name,
            "test": "Wilcoxon signed-rank",
            "warning": f"Too few non-zero differences ({len(non_zero_diffs)})",
            "n_pairs": len(differences),
        }

    stat, p_value = stats.wilcoxon(non_zero_diffs, alternative="two-sided")

    # Cliff's delta (non-parametric effect size)
    cliffs_delta = _cliffs_delta(graph_values, flat_values)

    # Effect size interpretation
    if abs(cliffs_delta) < 0.147:
        effect_label = "negligible"
    elif abs(cliffs_delta) < 0.33:
        effect_label = "small"
    elif abs(cliffs_delta) < 0.474:
        effect_label = "medium"
    else:
        effect_label = "large"

    return {
        "metric": metric_name,
        "test": "Wilcoxon signed-rank",
        "statistic": float(stat),
        "p_value": float(p_value),
        "significant": p_value < alpha_adj,
        "alpha_adjusted": alpha_adj,
        "cliffs_delta": float(cliffs_delta),
        "effect_size": effect_label,
        "n_pairs": len(differences),
        "graph_median": float(np.median(graph_values)),
        "graph_iqr": [float(np.percentile(graph_values, 25)), float(np.percentile(graph_values, 75))],
        "flat_median": float(np.median(flat_values)),
        "flat_iqr": [float(np.percentile(flat_values, 25)), float(np.percentile(flat_values, 75))],
    }


def _cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """
    Compute Cliff's delta — non-parametric effect size.
    Ranges from -1 to +1.
    """
    n_x, n_y = len(x), len(y)
    more = sum(1 for xi in x for yi in y if xi > yi)
    less = sum(1 for xi in x for yi in y if xi < yi)
    return (more - less) / (n_x * n_y)


def analyze_by_tier(df: pd.DataFrame) -> dict:
    """
    Run statistical analysis separately for each tier.
    This is the core analysis reported in the paper.
    """
    # Map task_id prefix to tier
    tier_map = {}
    for _, row in df.iterrows():
        tid = row["task_id"]
        if tid.startswith("T"):
            tier_map[tid] = 1
        elif tid.startswith("A"):
            tier_map[tid] = 2
        elif tid.startswith("CC"):
            tier_map[tid] = 3

    df = df.copy()
    df["tier"] = df["task_id"].map(tier_map)

    results = {}
    for tier in [1, 2, 3]:
        tier_df = df[df["tier"] == tier]
        if tier_df.empty:
            continue

        # Get per-task medians
        medians = compute_per_task_medians(tier_df)
        graph_df = medians[medians["condition"] == "graph_constrained"].sort_values("task_id")
        flat_df = medians[medians["condition"] == "flat_baseline"].sort_values("task_id")

        # Ensure paired alignment
        common_tasks = set(graph_df["task_id"]) & set(flat_df["task_id"])
        graph_df = graph_df[graph_df["task_id"].isin(common_tasks)].sort_values("task_id")
        flat_df = flat_df[flat_df["task_id"].isin(common_tasks)].sort_values("task_id")

        tier_results = {
            "tier": tier,
            "n_tasks": len(common_tasks),
            "tests": {},
        }

        for metric in ["logic_consistency_score", "token_count_total", "time_seconds"]:
            if metric in graph_df.columns and metric in flat_df.columns:
                tier_results["tests"][metric] = run_wilcoxon_test(
                    graph_df[metric].values,
                    flat_df[metric].values,
                    metric,
                )

        results[f"tier_{tier}"] = tier_results

    return results


def generate_summary_table(results: dict) -> str:
    """Generate a markdown summary table for the paper."""
    rows = []
    for tier_key, tier_data in sorted(results.items()):
        tier = tier_data["tier"]
        n = tier_data["n_tasks"]
        for metric, test in tier_data.get("tests", {}).items():
            rows.append({
                "Tier": tier,
                "N": n,
                "Metric": metric,
                "Graph (Mdn)": test.get("graph_median", "—"),
                "Flat (Mdn)": test.get("flat_median", "—"),
                "Cliff's δ": test.get("cliffs_delta", "—"),
                "Effect": test.get("effect_size", "—"),
                "p": test.get("p_value", "—"),
                "Sig?": "✓" if test.get("significant") else "✗",
            })

    if not rows:
        return "No results to display."

    df = pd.DataFrame(rows)
    return df.to_markdown(index=False)


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 60)
    print("Analyzing Experiment Results")
    print("=" * 60)

    try:
        df = load_results()
    except FileNotFoundError as e:
        print(f"\n{e}")
        print("Run the experiment first: python -m experiments.harness.runner")
        return

    print(f"Loaded {len(df)} run results")

    # Overall analysis
    results = analyze_by_tier(df)

    # Print summary
    print("\n" + generate_summary_table(results))

    # Save full results
    output_path = RESULTS_DIR / "analysis_summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as fp:
        json.dump(results, fp, indent=2, default=str)
    print(f"\nFull results saved to {output_path}")


if __name__ == "__main__":
    main()
