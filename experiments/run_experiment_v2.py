"""
Full Experiment Runner: Multi-Agent Workflow (Path B-lite)
============================================================
Runs all 23 tasks x 2 conditions x 2 LLMs x 3 reps through the
2-agent LangGraph workflow (AI-STAT -> AI-SP).

Results are saved as JSON files in experiments/results/v2/
for later analysis with full_analysis.py.

Usage:
    python experiments/run_experiment_v2.py
"""

import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

sys.path.insert(0, ".")

from agents.tools.graph_mcp.memory_store import InMemoryGraphStore, InMemoryGraphTools
from agents.orchestrator.workflow_v2 import build_and_run_workflow


# =============================================================================
# Configuration
# =============================================================================

TASK_DIRS = [
    "experiments/tasks/standard",
    "experiments/tasks/adhoc",
    "experiments/tasks/dm_lineage",
    "experiments/tasks/amendment",
    "experiments/tasks/regression",
    "experiments/tasks/corner_cases",
]
PROVIDERS = ["deepseek", "glm"]
CONDITIONS = ["graph_constrained", "flat_baseline"]
N_REPS = 3
TEMPERATURE = 0.3
OUTPUT_DIR = Path("experiments/results/v2")

# Tier assignment for tasks missing tier in JSON
TIER_MAP = {
    "standard": 1,
    "adhoc": 2,
    "dm_lineage": 3,
    "amendment": 4,
    "regression": 5,
    "corner_cases": 3,
}


def load_all_tasks() -> list[dict]:
    """Load all 23 task definitions."""
    tasks = []
    for task_dir in TASK_DIRS:
        tier_name = Path(task_dir).name  # standard, adhoc, corner_cases
        default_tier = TIER_MAP.get(tier_name, 1)
        for f in sorted(Path(task_dir).glob("*.json")):
            with open(f, encoding="utf-8") as fh:
                task = json.load(fh)
            # Ensure tier is set
            if "tier" not in task:
                task["tier"] = default_tier
            tasks.append(task)
    return tasks


def run_single(
    task: dict,
    condition: str,
    provider: str,
    graph_tools: InMemoryGraphTools,
    rep: int,
) -> dict:
    """Run a single task/condition/provider/rep combination."""
    t0 = time.time()
    try:
        result = build_and_run_workflow(
            task_def=task,
            condition=condition,
            provider=provider,
            graph_tools=graph_tools,
            temperature=TEMPERATURE,
        )
        elapsed = time.time() - t0
        return {
            "task_id": task["task_id"],
            "task_name": task.get("name", ""),
            "tier": task.get("tier", 1),
            "is_adhoc": task.get("is_adhoc", False),
            "condition": condition,
            "provider": provider,
            "rep": rep,
            "stat_verdict": result.get("stat_verdict", ""),
            "stat_validation": result.get("stat_validation", ""),
            "generated_code": result.get("generated_code", ""),
            "total_tokens": result.get("total_tokens", 0),
            "messages_log": result.get("messages_log", []),
            "elapsed_sec": round(elapsed, 2),
            "status": "success",
            "error": None,
            "timestamp": datetime.now().isoformat(),
        }
    except Exception as e:
        elapsed = time.time() - t0
        return {
            "task_id": task["task_id"],
            "task_name": task.get("name", ""),
            "tier": task.get("tier", 1),
            "is_adhoc": task.get("is_adhoc", False),
            "condition": condition,
            "provider": provider,
            "rep": rep,
            "stat_verdict": "",
            "stat_validation": "",
            "generated_code": "",
            "total_tokens": 0,
            "messages_log": [],
            "elapsed_sec": round(elapsed, 2),
            "status": "error",
            "error": str(e),
            "timestamp": datetime.now().isoformat(),
        }


def main():
    print("=" * 70)
    print("  Multi-Agent Experiment Runner (Path B-lite)")
    print("  2-agent LangGraph workflow: AI-STAT -> AI-SP")
    print("=" * 70)

    # Load graph
    store = InMemoryGraphStore.from_cypher_seed("ontology/seed/pilot01_graph.cypher")
    graph_tools = InMemoryGraphTools(store)
    print(f"[OK] Graph loaded: {len(store.endpoints)} endpoints")

    # Load tasks
    tasks = load_all_tasks()
    print(f"[OK] Tasks loaded: {len(tasks)}")
    for tier in [1, 2, 3]:
        n = sum(1 for t in tasks if t.get("tier") == tier)
        print(f"     Tier {tier}: {n} tasks")

    # Calculate total runs
    total_runs = len(tasks) * len(CONDITIONS) * len(PROVIDERS) * N_REPS
    print(f"\n[INFO] Total runs: {total_runs}")
    print(f"[INFO] Providers: {PROVIDERS}")
    print(f"[INFO] Conditions: {CONDITIONS}")
    print(f"[INFO] Reps per cell: {N_REPS}")
    print(f"[INFO] Temperature: {TEMPERATURE}")
    print(f"[INFO] Output: {OUTPUT_DIR}")

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Run experiment
    all_results = []
    completed = 0
    errors = 0

    for provider in PROVIDERS:
        print(f"\n{'=' * 50}")
        print(f"  Provider: {provider}")
        print(f"{'=' * 50}")

        for condition in CONDITIONS:
            print(f"\n  Condition: {condition}")
            print(f"  {'-' * 40}")

            for task in tasks:
                for rep in range(1, N_REPS + 1):
                    completed += 1
                    label = f"[{completed}/{total_runs}] {task['task_id']} | {condition} | {provider} | rep {rep}"
                    print(f"  {label} ...", end=" ", flush=True)

                    result = run_single(task, condition, provider, graph_tools, rep)
                    all_results.append(result)

                    if result["status"] == "success":
                        tok = result["total_tokens"]
                        sec = result["elapsed_sec"]
                        vrd = result["stat_verdict"]
                        print(f"OK ({tok} tok, {sec:.1f}s, STAT={vrd})")
                    else:
                        errors += 1
                        print(f"ERR: {result['error'][:60]}")

                    # Save incremental results every 10 runs
                    if completed % 10 == 0:
                        _save_results(all_results, "incremental")

            # Save after each condition
            _save_results(all_results, f"{provider}_{condition}")

    # Final save
    _save_results(all_results, "final")

    # Summary
    print(f"\n{'=' * 70}")
    print(f"  EXPERIMENT COMPLETE")
    print(f"{'=' * 70}")
    print(f"  Total runs: {completed}")
    print(f"  Successes: {completed - errors}")
    print(f"  Errors: {errors}")
    total_tokens = sum(r["total_tokens"] for r in all_results)
    print(f"  Total tokens: {total_tokens:,}")
    print(f"  Results saved: {OUTPUT_DIR / 'results_final.json'}")


def _save_results(results: list[dict], tag: str):
    """Save results to JSON file."""
    outpath = OUTPUT_DIR / f"results_{tag}.json"
    with open(outpath, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)


if __name__ == "__main__":
    main()
