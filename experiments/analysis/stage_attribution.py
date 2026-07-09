"""Stage-attribution analysis for the C4 mechanism-ablation (Step 3).

The powered ablation (`FINDINGS_ablation_02.md`) found that adding the AI-STAT/
AI-DM stages and the graph/impact context *lowers* governance-task accuracy vs the
direct single call (`c4_lite`) — most starkly on H19 (`c4_full` 0.20 vs
`c4_no_stat` 0.73). This module tests the proposed mechanism: **does the SP stage
over-write a correct direct answer when upstream STAT/DM context is present?**

It is a read-only analyzer over an artifacts sidecar produced by
``run_c4_ablation.py --save-artifacts`` (raw artifact + per-stage content per run).
No paid calls, no model. Usage::

    py -3.12 -m experiments.analysis.stage_attribution \\
        experiments/results/c4_ablation/artifacts_deepseek_<stamp>.jsonl \\
        --rich-conditions c4_full --direct-conditions c4_lite c4_no_stat \\
        --tasks H19 H11

For each task x rep it pairs a *rich-context* condition (STAT/DM/graph on) against a
*direct* condition and flags an **over-write**: the direct call scored higher than
the rich one. For each flagged pair it surfaces the rich run's AI-STAT and AI-DM
verdict text and both final parsed determinations, so the upstream signal that
misled SP is visible.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from experiments.harness.governance_eval import parse_governance_json


@dataclass(frozen=True)
class Run:
    condition: str
    task_id: str
    rep: int
    score: float
    stages: list[dict[str, Any]]
    artifact: str

    def stage_content(self, role: str) -> str:
        for s in self.stages:
            if s.get("role") == role:
                return str(s.get("content", ""))
        return ""

    @property
    def determination(self) -> dict[str, Any] | None:
        return parse_governance_json(self.artifact)


def load_runs(sidecar: Path) -> list[Run]:
    runs: list[Run] = []
    for line in sidecar.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        runs.append(Run(
            condition=str(r.get("condition", "")),
            task_id=str(r.get("task_id", "")),
            rep=int(r.get("rep", 0)),
            score=float(r.get("score", 0.0)),
            stages=list(r.get("stages", [])),
            artifact=str(r.get("artifact", "")),
        ))
    return runs


def _index(runs: list[Run]) -> dict[tuple[str, str, int], Run]:
    return {(r.condition, r.task_id, r.rep): r for r in runs}


@dataclass(frozen=True)
class OverwritePair:
    task_id: str
    rep: int
    rich_condition: str
    direct_condition: str
    rich_score: float
    direct_score: float

    @property
    def delta(self) -> float:
        """direct - rich; positive means context HURT (the over-write signal)."""
        return round(self.direct_score - self.rich_score, 4)


def find_overwrites(
    runs: list[Run],
    rich_conditions: list[str],
    direct_conditions: list[str],
    tasks: list[str] | None = None,
    min_delta: float = 1e-9,
) -> list[OverwritePair]:
    """Pairs where a direct condition out-scored a rich-context condition (context hurt)."""
    idx = _index(runs)
    task_set = set(tasks) if tasks else {r.task_id for r in runs}
    reps = sorted({r.rep for r in runs})
    pairs: list[OverwritePair] = []
    for tid in sorted(task_set):
        for rep in reps:
            for rc in rich_conditions:
                rich = idx.get((rc, tid, rep))
                if rich is None:
                    continue
                for dc in direct_conditions:
                    direct = idx.get((dc, tid, rep))
                    if direct is None:
                        continue
                    if direct.score - rich.score > min_delta:
                        pairs.append(OverwritePair(
                            task_id=tid, rep=rep, rich_condition=rc, direct_condition=dc,
                            rich_score=rich.score, direct_score=direct.score))
    return pairs


def _trunc(text: str, n: int = 600) -> str:
    text = (text or "").strip()
    return text if len(text) <= n else text[:n] + " …"


def render_report(
    runs: list[Run],
    rich_conditions: list[str],
    direct_conditions: list[str],
    tasks: list[str] | None,
) -> str:
    idx = _index(runs)
    pairs = find_overwrites(runs, rich_conditions, direct_conditions, tasks)
    lines: list[str] = ["# Stage-attribution: does upstream context over-write a correct direct answer?\n"]

    # per-condition x task score table (the headline directional picture)
    task_set = sorted(set(tasks) if tasks else {r.task_id for r in runs})
    conds = list(dict.fromkeys(rich_conditions + direct_conditions))
    lines.append("## Per-task mean score (across reps)\n")
    lines.append("| Task | " + " | ".join(conds) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(conds)) + "|")
    for tid in task_set:
        cells = []
        for c in conds:
            xs = [r.score for r in runs if r.condition == c and r.task_id == tid]
            cells.append(f"{mean(xs):.3f}" if xs else "—")
        lines.append(f"| {tid} | " + " | ".join(cells) + " |")
    lines.append("")

    if not pairs:
        lines.append("## No over-writes found\n")
        lines.append("No (rich, direct) pair had the direct call out-score the rich-context "
                     "call on the same task×rep. The 'context over-writes a correct answer' "
                     "mechanism is **not** observed in this sidecar.\n")
        return "\n".join(lines)

    mean_delta = mean(p.delta for p in pairs)
    lines.append(f"## Over-writes found: {len(pairs)} (mean context penalty {mean_delta:+.3f})\n")
    lines.append("Each row: a direct condition scored higher than a rich-context condition on "
                 "the same task×rep — i.e. adding STAT/DM/graph context lowered the score.\n")
    lines.append("| Task | rep | rich | direct | rich score | direct score | Δ(direct−rich) |")
    lines.append("|---|---:|---|---|---:|---:|---:|")
    for p in sorted(pairs, key=lambda x: -x.delta):
        lines.append(f"| {p.task_id} | {p.rep} | {p.rich_condition} | {p.direct_condition} | "
                     f"{p.rich_score:.3f} | {p.direct_score:.3f} | {p.delta:+.3f} |")
    lines.append("")

    # evidence: show the upstream verdicts + both determinations for the worst few
    lines.append("## Evidence (worst over-writes): what the upstream stages told SP\n")
    for p in sorted(pairs, key=lambda x: -x.delta)[:6]:
        rich = idx[(p.rich_condition, p.task_id, p.rep)]
        direct = idx[(p.direct_condition, p.task_id, p.rep)]
        lines.append(f"### {p.task_id} rep {p.rep} — {p.rich_condition} {p.rich_score:.3f} "
                     f"vs {p.direct_condition} {p.direct_score:.3f} (Δ {p.delta:+.3f})\n")
        stat = rich.stage_content("AI-STAT")
        dm = rich.stage_content("AI-DM")
        if stat:
            lines.append(f"**Rich AI-STAT verdict:**\n\n> {_trunc(stat)}\n")
        if dm:
            lines.append(f"**Rich AI-DM verdict:**\n\n> {_trunc(dm)}\n")
        lines.append(f"**Rich final determination:** `{json.dumps(rich.determination, ensure_ascii=False)}`\n")
        lines.append(f"**Direct final determination:** `{json.dumps(direct.determination, ensure_ascii=False)}`\n")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="C4 stage-attribution analyzer (read-only, no paid calls).")
    ap.add_argument("sidecar", type=Path, help="artifacts_*.jsonl from --save-artifacts")
    ap.add_argument("--rich-conditions", nargs="*", default=["c4_full"])
    ap.add_argument("--direct-conditions", nargs="*", default=["c4_lite", "c4_no_stat"])
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--out", type=Path, default=None, help="write the markdown report here")
    args = ap.parse_args()

    runs = load_runs(args.sidecar)
    report = render_report(runs, args.rich_conditions, args.direct_conditions, args.tasks)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
        print(f"Saved: {args.out}")
    else:
        print(report)


if __name__ == "__main__":
    main()
