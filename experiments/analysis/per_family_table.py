"""Per-family descriptive effect table (R2 comment #8) from the confirmatory-50 run.

Reports, for each of the 5 pilot families (n=6 tasks each, pooled DeepSeek+GLM,
task-level means), the full stat set the reviewer requested: C1/C4 means, mean
paired diff with bootstrap 95% CI, median paired diff, win/tie/loss, Cliff's delta.
This uses the SAME pilot-family grouping as the registered family-stratified rows
in Table 6, so the two are consistent.

Run: python -m experiments.analysis.per_family_table
"""
from __future__ import annotations

import glob
import json
from collections import defaultdict

import numpy as np

PREFIX = {"T": "Standard", "A": "Ad-hoc", "D": "DM-lineage", "M": "Amendment", "R": "Regression"}
ORDER = ["Standard", "Ad-hoc", "DM-lineage", "Amendment", "Regression"]
BOOT_N = 10000
SEED = 20260709


def cliffs(x, y) -> float:
    gt = sum(1 for a in x for b in y if a > b)
    lt = sum(1 for a in x for b in y if a < b)
    return (gt - lt) / (len(x) * len(y))


def main() -> None:
    recs = []
    for prov in ("deepseek", "glm"):
        f = sorted(glob.glob(f"experiments/results/confirmatory50/formal_{prov}_practical50_reps2_*.json"))[-1]
        recs += json.load(open(f, encoding="utf-8"))
    by = defaultdict(lambda: defaultdict(list))
    for r in recs:
        by[r["task_id"]][r["condition"]].append(float(r.get("score", 0) or 0))
    rows = [(t, PREFIX[t[0]], np.mean(cd["c1_static"]), np.mean(cd["c4_lite"]))
            for t, cd in by.items() if t[0] in PREFIX and "c1_static" in cd and "c4_lite" in cd]
    rng = np.random.default_rng(SEED)
    print("family & C1 & C4 & meanD [95% CI] & medD & W/T/L & delta")
    for fam in ORDER:
        fr = [r for r in rows if r[1] == fam]
        c1 = [r[2] for r in fr]
        c4 = [r[3] for r in fr]
        d = np.array([b - a for a, b in zip(c1, c4)])
        w = int((d > 1e-9).sum())
        loss = int((d < -1e-9).sum())
        tie = len(d) - w - loss
        bs = [np.mean(rng.choice(d, len(d), replace=True)) for _ in range(BOOT_N)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"{fam} & {np.mean(c1):.3f} & {np.mean(c4):.3f} & "
              f"${np.mean(d):+.3f}$ [{lo:+.3f}, {hi:+.3f}] & ${np.median(d):+.3f}$ & "
              f"{w}/{tie}/{loss} & ${cliffs(c4, c1):+.2f}$")
    print(f"# total pilot-family tasks: {len(rows)}")


if __name__ == "__main__":
    main()
