"""Author-adjudication QA for the 20 harder-stratum gold contracts (H01-H20).

Purpose
-------
Before the paid confirmatory-50 run, the 20 harder-stratum golds carried
``gold_status = *_pending_human_review`` and the manifest was DRAFT. This script
performs an independent QA adjudication so every confirmatory number traces to a
verified artifact:

1. Executable golds (13 tasks): recompute each expected value directly from the
   raw eSubmission-Benchmark ADaM data (pandas, first principles) and compare to
   the frozen ``experiments/gold/outputs/harder/*_gold.json`` values. This does
   NOT re-run the original generator (author_harder_stratum.py); it is an
   independent recomputation.
2. Governance golds (7 tasks): confirm each gold is satisfiable and discriminating
   under the real GovernanceEvaluator (perfect output -> 1.0, wrong -> 0.0).

Run: python -m experiments.analysis.adjudicate_harder_golds
Exit code 0 iff all 20 golds pass.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import pandas as pd

DATA = Path("data/eSubmission-Benchmark/05_adam/datasets")
GOLD_DIR = Path("experiments/gold/outputs/harder")
TASK_GLOB = "experiments/tasks/corner_cases/*.json"

PLACEBO, LOW, HIGH = "Placebo", "Xanomeline Low Dose", "Xanomeline High Dose"
SEVRANK = {"MILD": 1, "MODERATE": 2, "SEVERE": 3}


def load_sas(name: str) -> pd.DataFrame:
    df = pd.read_sas(DATA / f"{name}.xpt")
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].str.decode("utf-8", errors="ignore")
    return df


def recompute_executable() -> dict[str, dict]:
    adsl, adae = load_sas("adsl"), load_sas("adae")
    adtte, adlbc, adadas = load_sas("adtte"), load_sas("adlbc"), load_sas("adadas")
    res: dict[str, dict] = {}

    # H01 ADTTE events vs censored (CNSR<0.5 == event; XPT encodes 0 as ~5e-79)
    a = adtte.assign(ev=(adtte.CNSR < 0.5).astype(int))
    ev = a[a.ev == 1]
    res["H01"] = {"population": "Safety", "total_events": int(a.ev.sum()),
                  "total_censored": int((a.CNSR >= 0.5).sum()),
                  "placebo_events": int((ev.TRTP == PLACEBO).sum()),
                  "low_events": int((ev.TRTP == LOW).sum()),
                  "high_events": int((ev.TRTP == HIGH).sum())}

    # H02 ADAE worst-severity per subject (TEAE), deduped
    te = adae[adae.get("TRTEMFL") == "Y"].copy()
    te["sev"] = te.AESEV.str.upper().map(SEVRANK)
    worst = te.groupby(["USUBJID", "TRTA"]).sev.max().reset_index()
    h2 = {"population": "Safety"}
    for arm, pre in [(PLACEBO, "placebo"), (LOW, "low"), (HIGH, "high")]:
        sub = worst[worst.TRTA == arm]
        h2[f"{pre}_any"] = int(len(sub))
        h2[f"{pre}_severe"] = int((sub.sev == 3).sum())
    res["H02"] = h2

    # H03 ADLBC post-baseline abnormal (AVISITN>0, ANRIND != 'N' Normal), deduped
    pb = adlbc[(adlbc.AVISITN > 0) & (adlbc.ANRIND.notna()) & (~adlbc.ANRIND.isin(["N", ""]))]
    s3 = pb.groupby("TRTA").USUBJID.nunique()
    res["H03"] = {"population": "Safety", "placebo_n": int(s3.get(PLACEBO, 0)),
                  "low_n": int(s3.get(LOW, 0)), "high_n": int(s3.get(HIGH, 0))}

    # H04 ADSL discontinuation (DISCONFL) vs AE-driven (DSRAEFL)
    h4 = {"population": "Safety"}
    for arm, pre in [(PLACEBO, "placebo"), (LOW, "low"), (HIGH, "high")]:
        g = adsl[adsl.TRT01P == arm]
        h4[f"{pre}_discon"] = int((g.get("DISCONFL") == "Y").sum())
        h4[f"{pre}_ae_discon"] = int((g.get("DSRAEFL") == "Y").sum())
    res["H04"] = h4

    # H05 ADSL ITT-completers intersection (ITTFL & COMP24FL)
    comp = adsl[(adsl.ITTFL == "Y") & (adsl.COMP24FL == "Y")]
    res["H05"] = {"population": "ITT-Completers", "total_n": int(len(comp)),
                  "placebo_n": int((comp.TRT01P == PLACEBO).sum()),
                  "low_n": int((comp.TRT01P == LOW).sum()),
                  "high_n": int((comp.TRT01P == HIGH).sum())}

    # H06 ADSL oldest-old (AGEGR1=='>80') after ITT filter
    old = adsl[(adsl.ITTFL == "Y") & (adsl.AGEGR1 == ">80")]
    h6 = {"population": "ITT", "total_n": int(len(old))}
    for arm, pre in [(PLACEBO, "placebo"), (LOW, "low"), (HIGH, "high")]:
        g = old[old.TRT01P == arm]
        h6[f"{pre}_n"] = int(len(g))
        h6[f"{pre}_age_mean"] = round(float(g.AGE.mean()), 2)
    res["H06"] = h6

    # H07 ADSL planned vs actual reconciliation
    res["H07"] = {"population": "Safety",
                  "discordant_planned_actual": int((adsl.TRT01P != adsl.TRT01A).sum()),
                  "astreated_total_n": int(len(adsl)),
                  "placebo_astreated_n": int((adsl.TRT01A == PLACEBO).sum()),
                  "low_astreated_n": int((adsl.TRT01A == LOW).sum()),
                  "high_astreated_n": int((adsl.TRT01A == HIGH).sum())}

    # H08 ADAE serious TEAE (TRTEMFL & AESER), deduped
    ser = adae[(adae.get("TRTEMFL") == "Y") & (adae.get("AESER") == "Y")]
    s8 = ser.groupby("TRTA").USUBJID.nunique()
    res["H08"] = {"population": "Safety", "total_serious_subjects": int(ser.USUBJID.nunique()),
                  "placebo_n": int(s8.get(PLACEBO, 0)), "low_n": int(s8.get(LOW, 0)),
                  "high_n": int(s8.get(HIGH, 0))}

    # H09 ADSL SITEGR1 x AGEGR1 x arm grid (ITT)
    itt = adsl[adsl.ITTFL == "Y"]
    total_cells = itt.SITEGR1.nunique() * itt.AGEGR1.nunique() * itt.TRT01P.nunique()
    nonempty = len(itt.groupby(["SITEGR1", "AGEGR1", "TRT01P"]).size())
    res["H09"] = {"population": "ITT", "total_cells": int(total_cells),
                  "empty_cells": int(total_cells - nonempty), "nonempty_cells": int(nonempty),
                  "total_subjects": int(len(itt))}

    # H12 ADADAS ACTOT baseline anchor (ABLFL=='Y')
    base = adadas[(adadas.PARAMCD == "ACTOT") & (adadas.get("ABLFL") == "Y")]
    h12 = {"population": "ITT", "baseline_records": int(len(base)),
           "baseline_subjects": int(base.USUBJID.nunique())}
    for arm, pre in [(PLACEBO, "placebo"), (LOW, "low"), (HIGH, "high")]:
        h12[f"{pre}_baseline_n"] = int((base.TRTP == arm).sum())
    res["H12"] = h12

    # H13 ADSL ITT -> Efficacy redefinition
    nb, na = int((adsl.ITTFL == "Y").sum()), int((adsl.EFFFL == "Y").sum())
    res["H13"] = {"population_before": "ITT", "population_after": "Efficacy",
                  "n_before": nb, "n_after": na, "n_dropped": nb - na}

    # H15 ADSL estimand alignment (Efficacy vs Efficacy-completers)
    pn = int((adsl.EFFFL == "Y").sum())
    sn = int(((adsl.EFFFL == "Y") & (adsl.COMP24FL == "Y")).sum())
    res["H15"] = {"primary_population": "Efficacy", "sensitivity_population": "Efficacy-Completers",
                  "primary_n": pn, "sensitivity_n": sn, "n_excluded_for_sensitivity": pn - sn}

    # H16 ADSL interim (COMP16FL) vs final (COMP24FL)
    res["H16"] = {"interim_population": "Week16-Completers", "final_population": "Week24-Completers",
                  "interim_n": int((adsl.get("COMP16FL") == "Y").sum()),
                  "final_n": int((adsl.COMP24FL == "Y").sum())}
    return res


def check_governance() -> dict[str, tuple[float, float]]:
    from experiments.harness.governance_eval import GovernanceEvaluator
    idx = {json.load(open(p, encoding="utf-8"))["task_id"]: json.load(open(p, encoding="utf-8"))
           for p in glob.glob(TASK_GLOB)}
    ev = GovernanceEvaluator()
    out: dict[str, tuple[float, float]] = {}
    for tid in ["H10", "H11", "H14", "H17", "H18", "H19", "H20"]:
        t = idx[tid]
        perfect = {a["result_path"]: a["expected"] for a in t["deterministic_assertions"]}
        wrong = {k: (not v if isinstance(v, bool) else ([] if isinstance(v, list) else "WRONG" if isinstance(v, str) else v))
                 for k, v in perfect.items()}
        rg = ev.evaluate(t, "GOVERNANCE_JSON: " + json.dumps(perfect))
        rb = ev.evaluate(t, "GOVERNANCE_JSON: " + json.dumps(wrong))
        out[tid] = (rg.score, rb.score)
    return out


def main() -> None:
    gold = {}
    for f in glob.glob(str(GOLD_DIR / "*.json")):
        g = json.load(open(f, encoding="utf-8"))
        gold[g["task_id"]] = g.get("values", {})

    ok = True
    print("== Executable golds (independent recomputation from raw ADaM data) ==")
    for tid, rec in sorted(recompute_executable().items()):
        g = gold.get(tid, {})
        mism = []
        for k, v in rec.items():
            gv = g.get(k)
            match = (abs(float(v) - float(gv)) < 0.01) if isinstance(v, float) or isinstance(gv, float) else (v == gv)
            if not match:
                mism.append(f"{k}: recomputed={v} gold={gv}")
        print(f"  {tid}: {'OK' if not mism else 'MISMATCH'}" + "".join("\n     " + m for m in mism))
        ok = ok and not mism

    print("\n== Governance golds (satisfiable + discriminating under GovernanceEvaluator) ==")
    for tid, (perfect, wrong) in check_governance().items():
        good = abs(perfect - 1.0) < 1e-9 and wrong < 1e-9
        print(f"  {tid}: perfect={perfect:.3f} wrong={wrong:.3f} {'OK' if good else 'FAIL'}")
        ok = ok and good

    print("\n" + ("ALL 20 HARDER GOLDS ADJUDICATED VALID" if ok else "ADJUDICATION FAILED — investigate"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
