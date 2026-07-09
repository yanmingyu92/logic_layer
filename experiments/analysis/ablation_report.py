"""Combined mechanism-ablation report across runs, providers, and task families.

Pools one or more ``c4_ablation_*.json`` result files (governance and/or executable,
either provider) into the paper's ablation tables:

* per-condition mean (mean of per-task means, balanced) ± sd, tokens, repairs;
* paired-vs-full Wilcoxon over the shared task set (the minus-one ablation deltas);
* per-family breakdown;
* the efficiency frontier (score vs tokens).

Read-only, no model calls. Usage::

    py -3.12 -m experiments.analysis.ablation_report \\
        experiments/results/c4_ablation/c4_ablation_deepseek_*.json \\
        experiments/results/c4_ablation/exec/c4_ablation_deepseek_*.json \\
        --label "DeepSeek powered (governance+executable)" \\
        --out experiments/results/c4_ablation/ABLATION_POWERED.md
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from statistics import mean, pstdev

from experiments.run_c4_ablation import _wilcoxon_p

# canonical condition order (best-to-worst is data-dependent; this is just stable display)
COND_ORDER = ["c4_full", "c4_lite", "c4_no_stat", "c4_no_dm", "c4_no_graph",
              "c4_no_impact", "c4_no_memory", "c4_no_repair", "c4_no_validation"]


def load_records(paths: list[str]) -> list[dict]:
    """Pool records from every result file; tag each with its provider."""
    records: list[dict] = []
    for pattern in paths:
        for fp in sorted(glob.glob(pattern)):
            doc = json.loads(Path(fp).read_text(encoding="utf-8"))
            if doc.get("dry_run"):
                continue
            provider = doc.get("provider", "?")
            for r in doc.get("records", []):
                rec = dict(r)
                rec.setdefault("provider", provider)
                rec["_source"] = Path(fp).name
                records.append(rec)
    return records


def _task_means(records: list[dict]) -> dict[str, dict[str, float]]:
    agg: dict[str, dict[str, list[float]]] = {}
    for r in records:
        agg.setdefault(r["condition"], {}).setdefault(r["task_id"], []).append(r["score"])
    return {c: {t: mean(v) for t, v in tasks.items()} for c, tasks in agg.items()}


def _sd(xs: list[float]) -> float:
    return round(pstdev(xs), 4) if len(xs) > 1 else 0.0


def per_condition(records: list[dict]) -> dict:
    by_cond: dict[str, list[dict]] = {}
    for r in records:
        by_cond.setdefault(r["condition"], []).append(r)
    tmeans = _task_means(records)
    rows = {}
    for c, rs in by_cond.items():
        per_task = list(tmeans[c].values())
        rows[c] = {
            "n_runs": len(rs),
            "n_tasks": len(per_task),
            "mean_score": round(mean(per_task), 4),
            "sd_across_tasks": _sd(per_task),
            "mean_tokens": round(mean(x["tokens"] for x in rs), 1),
            "mean_repairs": round(mean(x.get("repair_attempts", 0) for x in rs), 2),
        }
    # paired vs full
    full_t = tmeans.get("c4_full", {})
    paired = {}
    for c in rows:
        if c == "c4_full" or not full_t:
            continue
        shared = [t for t in full_t if t in tmeans[c]]
        diffs = [full_t[t] - tmeans[c][t] for t in shared]
        paired[c] = {
            "delta_full_minus_cond": round(mean(diffs), 4) if diffs else None,
            "n_full_better": sum(1 for d in diffs if d > 1e-9),
            "n_cond_better": sum(1 for d in diffs if d < -1e-9),
            "n_tie": sum(1 for d in diffs if abs(d) <= 1e-9),
            "wilcoxon_p": _wilcoxon_p(diffs),
            "n_pairs": len(diffs),
        }
    return {"rows": rows, "paired": paired}


def per_family(records: list[dict]) -> dict[str, dict[str, float]]:
    """family -> condition -> mean of per-task means."""
    fam_recs: dict[str, list[dict]] = {}
    for r in records:
        fam_recs.setdefault(r.get("family", "?"), []).append(r)
    out: dict[str, dict[str, float]] = {}
    for fam, rs in fam_recs.items():
        tm = _task_means(rs)
        out[fam] = {c: round(mean(v.values()), 4) for c, v in tm.items() if v}
    return out


def _ordered(conds) -> list[str]:
    known = [c for c in COND_ORDER if c in conds]
    extra = sorted(c for c in conds if c not in COND_ORDER)
    return known + extra


def render(records: list[dict], label: str) -> str:
    if not records:
        return f"# Ablation report — {label}\n\nNo records found.\n"
    pc = per_condition(records)
    rows, paired = pc["rows"], pc["paired"]
    providers = sorted({r.get("provider", "?") for r in records})
    tasks = sorted({r["task_id"] for r in records})
    L = [f"# Powered mechanism-ablation — {label}\n",
         f"Providers: {', '.join(providers)} · tasks: {len(tasks)} "
         f"({', '.join(tasks)}) · pooled runs: {len(records)}\n",
         "Ranked by mean score (mean of per-task means; higher = better).\n",
         "| Condition | Mean ± sd | Δ(full−cond) | better/worse/tie | Wilcoxon p | n_pairs | tokens | repairs |",
         "|---|---:|---:|:--:|---:|---:|---:|---:|"]
    for c in sorted(rows, key=lambda k: -rows[k]["mean_score"]):
        row = rows[c]
        p = paired.get(c, {})
        d = p.get("delta_full_minus_cond")
        wp = p.get("wilcoxon_p")
        dstr = f"{d:+.3f}" if d is not None else "—"
        bwt = (f"{p['n_full_better']}/{p['n_cond_better']}/{p['n_tie']}"
               if p else "—")
        wps = ("%.3f" % wp) if wp is not None else ("—" if c == "c4_full" else "na")
        npairs = p.get("n_pairs", "—") if c != "c4_full" else "—"
        star = " **(full)**" if c == "c4_full" else ""
        L.append(f"| {c}{star} | {row['mean_score']:.3f} ± {row['sd_across_tasks']:.3f} | "
                 f"{dstr} | {bwt} | {wps} | {npairs} | {row['mean_tokens']:.0f} | "
                 f"{row['mean_repairs']:.2f} |")
    L.append("")
    # per-family
    fam = per_family(records)
    if len(fam) > 1:
        L.append("## Per-family mean score\n")
        conds = _ordered({c for f in fam.values() for c in f})
        L.append("| Family | " + " | ".join(conds) + " |")
        L.append("|---|" + "|".join(["---:"] * len(conds)) + "|")
        for f in sorted(fam):
            cells = [f"{fam[f].get(c):.3f}" if c in fam[f] else "—" for c in conds]
            L.append(f"| {f} | " + " | ".join(cells) + " |")
        L.append("")
    # efficiency frontier
    L.append("## Efficiency (score vs tokens)\n")
    L.append("| Condition | mean score | mean tokens | score per 1k tokens |")
    L.append("|---|---:|---:|---:|")
    for c in sorted(rows, key=lambda k: -rows[k]["mean_score"]):
        row = rows[c]
        eff = row["mean_score"] / (row["mean_tokens"] / 1000) if row["mean_tokens"] else 0.0
        L.append(f"| {c} | {row['mean_score']:.3f} | {row['mean_tokens']:.0f} | {eff:.3f} |")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description="Combined ablation report (read-only).")
    ap.add_argument("results", nargs="+", help="c4_ablation_*.json paths or globs")
    ap.add_argument("--label", default="combined")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    records = load_records(args.results)
    report = render(records, args.label)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
        print(f"Saved: {args.out}  ({len(records)} records)")
    else:
        try:  # Windows consoles default to cp1252 and choke on Δ/± etc.
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
        print(report)


if __name__ == "__main__":
    main()
