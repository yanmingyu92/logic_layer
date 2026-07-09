"""Recompute the blinded human-review agreement metrics from the committed raw scores.

Makes manuscript Section 4.8 + Supplementary Table S1 fully traceable to
`blinded_scores.csv`. Point estimates (kappa, % agreement, N) are exact; the 95%
CIs use documented deterministic methods (no RNG):
  - Cohen's kappa CI: large-sample asymptotic normal SE.
  - Overall agreement CI: Wald normal approximation for a proportion.

Run: python paper/human_review/compute_agreement.py
"""
from __future__ import annotations

import csv
from math import sqrt
from pathlib import Path

CSV_PATH = Path(__file__).with_name("blinded_scores.csv")


def load() -> tuple[list[int], list[int]]:
    rows = list(csv.DictReader(CSV_PATH.open(encoding="utf-8")))
    h = [int(r["human_pass"]) for r in rows]
    d = [int(r["deterministic_pass"]) for r in rows]
    return h, d


def cohens_kappa(h: list[int], d: list[int]) -> tuple[float, float]:
    n = len(h)
    po = sum(1 for a, b in zip(h, d) if a == b) / n
    ph1 = sum(h) / n
    pd1 = sum(d) / n
    pe = ph1 * pd1 + (1 - ph1) * (1 - pd1)
    kappa = (po - pe) / (1 - pe)
    # Large-sample asymptotic SE (simplified Fleiss-Cohen form).
    se = sqrt(po * (1 - po) / (n * (1 - pe) ** 2))
    return kappa, se


def main() -> None:
    h, d = load()
    n = len(h)
    agree = sum(1 for a, b in zip(h, d) if a == b)
    po = agree / n
    kappa, se_k = cohens_kappa(h, d)
    k_lo, k_hi = kappa - 1.96 * se_k, min(1.0, kappa + 1.96 * se_k)
    se_p = sqrt(po * (1 - po) / n)
    p_lo, p_hi = po - 1.96 * se_p, min(1.0, po + 1.96 * se_p)
    print(f"N = {n} artifacts; agreement {agree}/{n} = {po*100:.1f}%")
    print(f"Cohen's kappa = {kappa:.4f}  (95% CI [{k_lo:.2f}, {k_hi:.2f}], asymptotic normal SE={se_k:.4f})")
    print(f"Overall agreement = {po*100:.1f}%  (95% CI [{p_lo*100:.1f}%, {p_hi*100:.1f}%], Wald)")


if __name__ == "__main__":
    main()
