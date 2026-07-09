"""
v3 Experiment Runner — Strengthened Design
=============================================
Reuses graph-constrained results from v2 and re-runs only the
flat_baseline condition (now single-agent, no AI-STAT validation).

Usage:
    python experiments/run_experiment_v3.py
"""

import io
import json
import shutil
import sys
import time
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, ".")

from agents.orchestrator.workflow_v2 import build_and_run_workflow
from agents.tools.graph_mcp.memory_store import InMemoryGraphStore, InMemoryGraphTools

# ============================================================
# Configuration
# ============================================================

TASK_DIRS = [
    Path("experiments/tasks/standard"),
    Path("experiments/tasks/adhoc"),
    Path("experiments/tasks/dm_lineage"),
    Path("experiments/tasks/amendment"),
    Path("experiments/tasks/regression"),
    Path("experiments/tasks/corner_cases"),
]
V2_RESULTS = Path("experiments/results/v2/results_final.json")
V3_DIR = Path("experiments/results/v3")
GRAPH_FILE = Path("graphs/pilot01_graph.cypher")

PROVIDERS = ["deepseek", "glm"]
REPS = 3


def load_tasks() -> list[dict]:
    """Load all task definitions."""
    tasks = []
    tier_map = {"standard": 1, "adhoc": 2, "dm_lineage": 3, "amendment": 4, "regression": 5, "corner_cases": 3}
    for d in TASK_DIRS:
        if not d.exists():
            continue
        tier = tier_map.get(d.name, 1)
        for f in sorted(d.glob("*.json")):
            with open(f, encoding="utf-8") as fp:
                task = json.load(fp)
            task.setdefault("tier", tier)
            tasks.append(task)
    return tasks


def main():
    print("=" * 70)
    print("  v3 Experiment: Graph 2-Agent vs. Single-Agent Baseline")
    print("=" * 70)

    # Load graph (only needed if we were re-running graph condition, but keep for consistency)
    store = InMemoryGraphStore.from_cypher_seed("ontology/seed/pilot01_graph.cypher")
    graph_tools = InMemoryGraphTools(store)
    print(f"[OK] Graph loaded: {len(store.endpoints)} endpoints")

    # Load tasks
    tasks = load_tasks()
    print(f"[OK] Loaded {len(tasks)} tasks")

    # Load v2 results and extract graph-constrained runs
    with open(V2_RESULTS, encoding="utf-8") as f:
        v2_all = json.load(f)
    graph_runs = [r for r in v2_all if r.get("condition") == "graph_constrained"]
    print(f"[OK] Reusing {len(graph_runs)} graph-constrained results from v2")

    V3_DIR.mkdir(parents=True, exist_ok=True)

    # Compute flat runs needed
    flat_runs_total = len(tasks) * len(PROVIDERS) * REPS
    print(f"[OK] Need {flat_runs_total} new flat_baseline runs (single-agent)")

    all_results = list(graph_runs)  # Start with reused graph results
    completed = 0
    errors = 0

    for provider in PROVIDERS:
        for task in tasks:
            task_id = task["task_id"]
            for rep in range(1, REPS + 1):
                completed += 1
                label = f"[{completed}/{flat_runs_total}] {task_id} | flat_baseline | {provider} | rep {rep}"
                print(f"  {label} ...", end=" ", flush=True)

                t0 = time.time()
                try:
                    result = build_and_run_workflow(
                        task_def=task,
                        condition="flat_baseline",
                        provider=provider,
                        graph_tools=None,
                        temperature=0.3,
                    )
                    elapsed = time.time() - t0
                    tokens = result.get("total_tokens", 0)

                    run_record = {
                        "task_id": task_id,
                        "condition": "flat_baseline",
                        "provider": provider,
                        "rep": rep,
                        "status": "success",
                        "generated_code": result["generated_code"],
                        "stat_validation": result.get("stat_validation", ""),
                        "stat_verdict": result.get("stat_verdict", "N/A"),
                        "token_count_total": tokens,
                        "time_seconds": round(elapsed, 1),
                    }
                    all_results.append(run_record)

                    print(f"OK ({tokens} tok, {elapsed:.1f}s)")

                except Exception as e:
                    errors += 1
                    elapsed = time.time() - t0
                    print(f"ERR: {e}")
                    all_results.append({
                        "task_id": task_id,
                        "condition": "flat_baseline",
                        "provider": provider,
                        "rep": rep,
                        "status": "error",
                        "error": str(e),
                        "generated_code": "",
                        "time_seconds": round(elapsed, 1),
                    })

                # Incremental save every 10 runs
                if completed % 10 == 0:
                    inc_path = V3_DIR / "results_incremental.json"
                    with open(inc_path, "w", encoding="utf-8") as f:
                        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)

    # Final save
    final_path = V3_DIR / "results_final.json"
    with open(final_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n{'=' * 70}")
    print(f"  EXPERIMENT COMPLETE")
    print(f"{'=' * 70}")
    print(f"  Graph runs (reused from v2): {len(graph_runs)}")
    print(f"  Flat runs (new): {completed}")
    print(f"  Errors: {errors}")
    print(f"  Total results: {len(all_results)}")
    print(f"  Results saved: {final_path}")


if __name__ == "__main__":
    main()
