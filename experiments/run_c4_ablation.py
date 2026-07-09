"""Mechanism-ablation runner for the full LogicGraph-HL C4 system.

Runs each condition in :func:`ablation_matrix` (c4_full, c4_lite, and the
minus-one set) over a task subset with a real provider, and reports the
per-condition score plus the **ablation delta** (full minus each), which
answers the paper's core question: *which mechanism drives the gain?*

Scope note: this runner defaults to the lexically-scored governance tasks
(DM-lineage / amendment / regression), which score validly **without R**. The
executable standard/ad-hoc tasks require an R sandbox and are excluded here;
run them where Rscript is available.

Usage:
    py -3.12 experiments/run_c4_ablation.py --dry-run          # fake model, no paid calls
    py -3.12 experiments/run_c4_ablation.py --provider deepseek --reps 1
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev
from typing import TextIO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.tools.graph_mcp.versioned_store import VersionedLogicGraph
from experiments.harness.golden_trace import GoldenTraceStore
from experiments.harness.logicgraph_hl import (
    C4Config,
    TrialMemory,
    ablation_matrix,
    llm_model_fn,
    run_c4,
)

TASK_DIR = Path("experiments/tasks")
OUT_DIR = Path("experiments/results/c4_ablation")
SUBDIRS = ["standard", "adhoc", "dm_lineage", "amendment", "regression", "corner_cases"]
# structured-governance subset (deterministic GOVERNANCE_JSON scoring; valid without R)
DEFAULT_TASKS = ["H10", "H11", "H14", "H17", "H18", "H19", "H20"]


def load_task(task_id: str) -> dict:
    for subdir in SUBDIRS:
        d = TASK_DIR / subdir
        if not d.exists():
            continue
        for path in d.glob("*.json"):
            task = json.loads(path.read_text(encoding="utf-8"))
            if task.get("task_id") == task_id:
                return task
    raise FileNotFoundError(f"Task not found: {task_id}")


@dataclass
class AblationRecord:
    condition: str
    task_id: str
    family: str
    rep: int
    score: float
    passed: int
    total: int
    tokens: int
    repair_attempts: int
    stage_roles: list[str]
    memory_recalled: int


def fake_model(system: str, user: str) -> tuple[str, int]:
    """Offline model for --dry-run: emits a GOVERNANCE_JSON line so the structured
    path is exercised (values are placeholders; dry-run validates wiring, not scores)."""
    if system.startswith("You are AI-SP"):
        return ('Determination follows.\nGOVERNANCE_JSON: {"verdict": "WARNING", '
                '"severity": "high", "affected_nodes": ["HARD_DM_VAR_01"], '
                '"population": "ITT", "dataset": "ADSL", "issue": "undefined_variable", '
                '"blocked": true}', 40)
    return ("VERDICT: WARNING. lineage severity, downstream affected nodes.", 20)


def _write_artifact_line(sink: TextIO, cond: str, tid: str, family: str, rep: int, res) -> None:
    """Append one full-detail record (raw artifact + per-stage content) to the sidecar.

    Written and flushed immediately after each run so a crash mid-run still leaves
    every completed artifact on disk — diagnosable (e.g. GLM invalid-JSON rows) and
    usable for stage-attribution analysis.
    """
    sink.write(json.dumps({
        "condition": cond, "task_id": tid, "family": family, "rep": rep,
        "score": res.score, "passed": res.passed, "total": res.total,
        "tokens": res.tokens, "repair_attempts": res.repair_attempts,
        "checks": res.checks,
        "stages": [{"role": s.role, "tokens": s.tokens, "content": s.content}
                   for s in res.stages],
        "artifact": res.artifact,
    }, ensure_ascii=False) + "\n")
    sink.flush()


def run(provider: str, task_ids: list[str], reps: int, dry_run: bool,
        conditions: list[str], artifact_sink: TextIO | None = None) -> list[AblationRecord]:
    graph = VersionedLogicGraph.from_task_dir(TASK_DIR)
    golden = GoldenTraceStore(".")
    model_fn = fake_model if dry_run else llm_model_fn(provider)
    matrix = ablation_matrix()
    tasks = {tid: load_task(tid) for tid in task_ids}
    records: list[AblationRecord] = []
    total = len(conditions) * len(task_ids) * reps
    done = 0
    for cond in conditions:
        config: C4Config = matrix[cond]
        memory = TrialMemory.load(None)  # fresh per condition; accumulates across reps
        for tid in task_ids:
            task = tasks[tid]
            for rep in range(1, reps + 1):
                done += 1
                print(f"[{done}/{total}] {cond} | {tid} | rep {rep} ...", flush=True)
                res = run_c4(task, model_fn, config, graph=graph, golden_store=golden,
                             trial_memory=memory)
                records.append(AblationRecord(
                    condition=cond, task_id=tid, family=task.get("family", "?"), rep=rep,
                    score=res.score, passed=res.passed, total=res.total, tokens=res.tokens,
                    repair_attempts=res.repair_attempts, stage_roles=res.stage_roles,
                    memory_recalled=res.memory_recalled))
                if artifact_sink is not None:
                    _write_artifact_line(artifact_sink, cond, tid, task.get("family", "?"),
                                         rep, res)
                print(f"    score={res.score:.3f} tokens={res.tokens} "
                      f"repairs={res.repair_attempts} stages={'+'.join(res.stage_roles)}")
    return records


def _wilcoxon_p(diffs: list[float]) -> float | None:
    """Paired Wilcoxon signed-rank p (two-sided); falls back to a sign test."""
    nz = [d for d in diffs if abs(d) > 1e-9]
    if not nz:
        return None
    try:
        from scipy.stats import wilcoxon  # type: ignore
        return float(wilcoxon(nz).pvalue)
    except Exception:
        # exact two-sided sign test on the nonzero pairs
        from math import comb
        n = len(nz)
        k = sum(1 for d in nz if d > 0)
        k = min(k, n - k)
        tail = sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n)
        return float(min(1.0, 2 * tail))


def _task_means(records: list[AblationRecord]) -> dict[str, dict[str, float]]:
    """condition -> task -> mean score across reps."""
    agg: dict[str, dict[str, list[float]]] = {}
    for r in records:
        agg.setdefault(r.condition, {}).setdefault(r.task_id, []).append(r.score)
    return {c: {t: mean(v) for t, v in tasks.items()} for c, tasks in agg.items()}


def summarize(records: list[AblationRecord]) -> dict:
    by_cond: dict[str, list[AblationRecord]] = {}
    for r in records:
        by_cond.setdefault(r.condition, []).append(r)
    tmeans = _task_means(records)

    def sd(xs: list[float]) -> float:
        return round(pstdev(xs), 4) if len(xs) > 1 else 0.0

    rows = {}
    for c, rs in by_cond.items():
        per_task = list(tmeans[c].values())
        rows[c] = {
            "n_runs": len(rs),
            "n_tasks": len(per_task),
            "mean_score": round(mean(per_task), 4),   # mean of per-task means (balanced)
            "sd_across_tasks": sd(per_task),
            "mean_tokens": round(mean(x.tokens for x in rs), 1),
            "mean_repairs": round(mean(x.repair_attempts for x in rs), 2),
        }

    paired = {}
    full_t = tmeans.get("c4_full", {})
    for c in rows:
        if c == "c4_full" or not full_t:
            continue
        tasks = [t for t in full_t if t in tmeans[c]]
        diffs = [full_t[t] - tmeans[c][t] for t in tasks]  # full - condition
        paired[c] = {
            "mean_delta_full_minus_cond": round(mean(diffs), 4) if diffs else None,
            "n_full_better": sum(1 for d in diffs if d > 1e-9),
            "n_cond_better": sum(1 for d in diffs if d < -1e-9),
            "n_tie": sum(1 for d in diffs if abs(d) <= 1e-9),
            "wilcoxon_p": _wilcoxon_p(diffs),
        }
    return {"per_condition": rows, "paired_vs_full": paired}


def main() -> None:
    ap = argparse.ArgumentParser(description="LogicGraph-HL C4 mechanism-ablation runner.")
    ap.add_argument("--provider", default="deepseek", choices=["deepseek", "glm", "openrouter"])
    ap.add_argument("--tasks", nargs="*", default=DEFAULT_TASKS)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--conditions", nargs="*", default=list(ablation_matrix().keys()))
    ap.add_argument("--dry-run", action="store_true", help="offline fake model; no paid calls")
    ap.add_argument("--save-artifacts", action="store_true",
                    help="stream raw artifacts + per-stage content to a JSONL sidecar "
                         "(flushed per run, so a crash keeps completed rows diagnosable)")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = "dryrun" if args.dry_run else args.provider

    sink: TextIO | None = None
    artifacts_path: Path | None = None
    if args.save_artifacts:
        artifacts_path = args.out_dir / f"artifacts_{tag}_{stamp}.jsonl"
        sink = artifacts_path.open("w", encoding="utf-8")
    try:
        records = run(args.provider, args.tasks, args.reps, args.dry_run,
                      args.conditions, artifact_sink=sink)
    finally:
        if sink is not None:
            sink.close()
    summary = summarize(records)

    out = args.out_dir / f"c4_ablation_{tag}_{stamp}.json"
    out.write_text(json.dumps({
        "provider": args.provider, "dry_run": args.dry_run, "reps": args.reps,
        "tasks": args.tasks, "stamp": stamp, "summary": summary,
        "records": [asdict(r) for r in records],
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Ablation summary (mean of per-task means +/- sd across tasks) ===")
    paired = summary["paired_vs_full"]
    for c, row in sorted(summary["per_condition"].items(), key=lambda kv: -kv[1]["mean_score"]):
        p = paired.get(c, {})
        d = p.get("mean_delta_full_minus_cond")
        wp = p.get("wilcoxon_p")
        extra = ""
        if d is not None:
            extra = (f"  d_full={d:+.3f}  better/worse/tie={p['n_full_better']}/"
                     f"{p['n_cond_better']}/{p['n_tie']}  p={'%.3f' % wp if wp is not None else 'na'}")
        print(f"  {c:18s} score={row['mean_score']:.3f}+/-{row['sd_across_tasks']:.3f}  "
              f"tokens={row['mean_tokens']:.0f}  repairs={row['mean_repairs']:.2f}{extra}")
    print(f"\nSaved: {out}")
    if artifacts_path is not None:
        print(f"Artifacts: {artifacts_path}")


if __name__ == "__main__":
    main()
