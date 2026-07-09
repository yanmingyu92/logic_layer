"""Summarise a practical-50 C1-vs-C4-lite calibration result file (read-only).

Computes per-condition mean, paired C4-C1 delta, and per-family means across the 50
tasks. Used both interactively and by the GLM auto-finalize watcher. No model calls.

Usage: py -3.12 -m experiments.analysis.practical50_summary <result.json> [--label L]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def summarise(path: Path) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    recs = doc if isinstance(doc, list) else doc.get("records", doc.get("results", []))
    by_task = defaultdict(lambda: defaultdict(list))
    fam_of = {}
    for r in recs:
        by_task[r["task_id"]][r["condition"]].append(float(r.get("score", 0.0)))
        fam_of[r["task_id"]] = r.get("family") or r["task_id"][0]
    c1 = [mean(v["c1_static"]) for v in by_task.values() if "c1_static" in v]
    c4 = [mean(v["c4_lite"]) for v in by_task.values() if "c4_lite" in v]
    deltas = [mean(v["c4_lite"]) - mean(v["c1_static"]) for v in by_task.values()
              if "c4_lite" in v and "c1_static" in v]
    fam = defaultdict(lambda: defaultdict(list))
    for t, v in by_task.items():
        f = fam_of[t]
        if "c1_static" in v:
            fam[f]["c1"].append(mean(v["c1_static"]))
        if "c4_lite" in v:
            fam[f]["c4"].append(mean(v["c4_lite"]))
    return {
        "n_records": len(recs), "n_tasks": len(by_task),
        "c1_mean": round(mean(c1), 4) if c1 else None,
        "c4_mean": round(mean(c4), 4) if c4 else None,
        "paired_delta": round(mean(deltas), 4) if deltas else None,
        "wins": sum(1 for x in deltas if x > 1e-9),
        "ties": sum(1 for x in deltas if abs(x) <= 1e-9),
        "losses": sum(1 for x in deltas if x < -1e-9),
        "per_family": {f: {"c1": round(mean(v["c1"]), 4), "c4": round(mean(v["c4"]), 4)}
                       for f, v in sorted(fam.items())},
    }


def to_markdown(s: dict, label: str) -> str:
    lines = [f"## {label} — C1-static vs C4-lite ({s['n_tasks']} tasks, {s['n_records']} runs)\n",
             f"**C1-static {s['c1_mean']} vs C4-lite {s['c4_mean']}; paired Δ "
             f"{s['paired_delta']:+}; wins/ties/losses {s['wins']}/{s['ties']}/{s['losses']}.**\n",
             "| Family | C1 | C4-lite |", "|---|---:|---:|"]
    for f, v in s["per_family"].items():
        lines.append(f"| {f} | {v['c1']} | {v['c4']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("result", type=Path)
    ap.add_argument("--label", default="Practical-50")
    ap.add_argument("--append-to", type=Path, default=None)
    args = ap.parse_args()
    s = summarise(args.result)
    md = to_markdown(s, args.label)
    if args.append_to:
        with args.append_to.open("a", encoding="utf-8") as fh:
            fh.write("\n---\n\n" + md)
        print(f"Appended {args.label} summary to {args.append_to}")
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
