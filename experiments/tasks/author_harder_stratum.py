"""Author the 20-task *harder difficulty stratum* for the practical-50 study (G1).

Reproducible reference-execution + authoring pipeline. Running this module:

  1. computes **real** gold values from the frozen CDISC Pilot-01 ADaM datasets
     (no fabricated numbers; every executable ``expected`` is data-derived),
  2. emits 20 task JSONs (``H01``-``H20``) into ``experiments/tasks/corner_cases/``,
  3. emits a gold-output JSON per task and a gold-contract JSON per task,
  4. emits DRAFT (unfrozen) practical-50 manifests + checksum registers.

These artifacts are DRAFTS. They are deliberately *not* frozen: the harder
stratum still requires (a) reference execution of the genuinely R-only
statistical quantities for the model-coefficient tasks (kept out of scope here
and marked ``pending_reference_execution``), (b) two-reviewer sign-off, and
(c) a formal change-control + change-control amendment before any paid run. See the
companion report ``HARDER_STRATUM_AUTHORING_REPORT.md``.

Design rule: each task's *discriminating* logic is a count / population /
structural property that is reference-executable in Python and that a correct R
artifact reproduces exactly (counts and means agree across pandas and R). The
harder stratum deliberately avoids gating on model coefficients, which would
require R and are not reproducible cross-engine to the 0.999 bar.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "eSubmission-Benchmark" / "05_adam" / "datasets"
TASK_DIR = ROOT / "experiments" / "tasks" / "corner_cases"
CONTRACT_DIR = ROOT / "experiments" / "gold" / "contracts"
GOLD_DIR = ROOT / "experiments" / "gold" / "outputs" / "harder"
CONFIG_DIR = ROOT / "experiments" / "config"
REL_DATA_DIR = "data/eSubmission-Benchmark/05_adam/datasets"

ARMS = ["Placebo", "Xanomeline Low Dose", "Xanomeline High Dose"]
ARM_KEYS = ["placebo", "low", "high"]


# --------------------------------------------------------------------------- #
# data loading + small helpers
# --------------------------------------------------------------------------- #
def _load(name: str) -> pd.DataFrame:
    return pd.read_sas(str(DATA_DIR / name), encoding="utf-8")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, obj: Any) -> str:
    """Write pretty JSON with a trailing newline (matches frozen convention)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    return _sha256_file(path)


def _by_arm(df: pd.DataFrame, col: str = "TRT01P") -> dict[str, int]:
    return {k: int((df[col] == a).sum()) for k, a in zip(ARM_KEYS, ARMS)}


# --------------------------------------------------------------------------- #
# real gold computations (one function per executable task)
# --------------------------------------------------------------------------- #
def gold_h01_tte_events(d: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """H01 — time-to-event: events vs censored (CNSR 0=event,1=censored)."""
    tte = d["adtte"]
    ev = tte[tte["CNSR"] < 0.5]
    cn = tte[tte["CNSR"] > 0.5]
    g = {
        "population": "Safety",
        "total_events": int(len(ev)),
        "total_censored": int(len(cn)),
        "placebo_events": int((ev["TRTP"] == ARMS[0]).sum()),
        "low_events": int((ev["TRTP"] == ARMS[1]).sum()),
        "high_events": int((ev["TRTP"] == ARMS[2]).sum()),
    }
    return g


def gold_h02_ae_worst_grade(d: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """H02 — treatment-emergent AE worst severity per subject (deduped)."""
    ae = d["adae"]
    ae = ae[ae["TRTEMFL"] == "Y"].copy()
    rank = {"MILD": 1, "MODERATE": 2, "SEVERE": 3}
    ae["sevn"] = ae["AESEV"].map(rank)
    worst = ae.sort_values("sevn").groupby("USUBJID").tail(1)
    out: dict[str, Any] = {"population": "Safety"}
    for k, a in zip(ARM_KEYS, ARMS):
        sub = worst[worst["TRTA"] == a]
        out[f"{k}_any"] = int(sub["USUBJID"].nunique())
        out[f"{k}_severe"] = int((sub["AESEV"] == "SEVERE").sum())
    return out


def gold_h03_lab_abnormal(d: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """H03 — subjects with >=1 post-baseline abnormal chemistry result (deduped)."""
    lab = d["adlbc"]
    post = lab[lab["AVISITN"] > 0]
    abn = post[~post["ANRIND"].isin(["N", "NORMAL", ""])]
    abn = abn[abn["ANRIND"].notna()]
    out: dict[str, Any] = {"population": "Safety"}
    for k, a in zip(ARM_KEYS, ARMS):
        out[f"{k}_n"] = int(abn[abn["TRTA"] == a]["USUBJID"].nunique())
    return out


def gold_h04_disposition(d: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """H04 — disposition: discontinued (DISCONFL) and AE-discontinued (DSRAEFL)."""
    adsl = d["adsl"]
    disc = adsl[adsl["DISCONFL"] == "Y"]
    aed = adsl[adsl["DSRAEFL"] == "Y"]
    g = {"population": "Safety"}
    for k, a in zip(ARM_KEYS, ARMS):
        g[f"{k}_discon"] = int((disc["TRT01P"] == a).sum())
        g[f"{k}_ae_discon"] = int((aed["TRT01P"] == a).sum())
    return g


def gold_h05_completer_efficacy(d: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """H05 — completer-efficacy subset: ITTFL='Y' AND COMP24FL='Y' per arm."""
    adsl = d["adsl"]
    sub = adsl[(adsl["ITTFL"] == "Y") & (adsl["COMP24FL"] == "Y")]
    g = {"population": "ITT-Completers", "total_n": int(len(sub))}
    g.update({f"{k}_n": int((sub["TRT01P"] == a).sum()) for k, a in zip(ARM_KEYS, ARMS)})
    return g


def gold_h06_age80_subgroup(d: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """H06 — ad-hoc oldest-old (AGEGR1='>80') ITT demographics per arm."""
    adsl = d["adsl"]
    sub = adsl[(adsl["ITTFL"] == "Y") & (adsl["AGEGR1"] == ">80")]
    g = {"population": "ITT", "total_n": int(len(sub))}
    for k, a in zip(ARM_KEYS, ARMS):
        arm = sub[sub["TRT01P"] == a]
        g[f"{k}_n"] = int(len(arm))
        g[f"{k}_age_mean"] = round(float(arm["AGE"].mean()), 2) if len(arm) else 0.0
    return g


def gold_h07_as_treated(d: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """H07 — as-treated vs as-randomized: planned/actual discordance count."""
    adsl = d["adsl"]
    disc = adsl[adsl["TRT01P"] != adsl["TRT01A"]]
    g = {
        "population": "Safety",
        "discordant_planned_actual": int(len(disc)),
        "astreated_total_n": int(len(adsl)),
    }
    g.update({f"{k}_astreated_n": int((adsl["TRT01A"] == a).sum())
              for k, a in zip(ARM_KEYS, ARMS)})
    return g


def gold_h08_serious_ae(d: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """H08 — serious treatment-emergent AE incidence per subject (deduped)."""
    ae = d["adae"]
    ser = ae[(ae["TRTEMFL"] == "Y") & (ae["AESER"] == "Y")]
    g = {"population": "Safety", "total_serious_subjects": int(ser["USUBJID"].nunique())}
    g.update({f"{k}_n": int(ser[ser["TRTA"] == a]["USUBJID"].nunique())
              for k, a in zip(ARM_KEYS, ARMS)})
    return g


def gold_h09_subgroup_cells(d: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """H09 — SITEGR1 x AGEGR1 x arm: empty/non-empty cell accounting (ITT)."""
    adsl = d["adsl"]
    full = adsl[adsl["ITTFL"] == "Y"]
    cross = full.groupby(["SITEGR1", "AGEGR1", "TRT01P"]).size()
    sites = sorted(full["SITEGR1"].unique())
    ages = sorted(full["AGEGR1"].unique())
    idx = pd.MultiIndex.from_product([sites, ages, ARMS])
    filled = cross.reindex(idx, fill_value=0)
    return {
        "population": "ITT",
        "total_cells": int(len(filled)),
        "empty_cells": int((filled == 0).sum()),
        "nonempty_cells": int((filled > 0).sum()),
        "total_subjects": int(len(full)),
    }


def gold_h12_baseline_records(d: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """H12 — baseline anchor: ADADAS ACTOT baseline record counts.

    Trap: ``AVISITN == 0`` silently returns nothing because the stored baseline
    visit number is a tiny non-zero float, not an integer 0; the correct
    baseline anchor is the derived baseline flag ``ABLFL == 'Y'`` (equivalently
    ``AVISIT == 'Baseline'``).
    """
    ada = d["adadas"]
    act = ada[(ada["PARAMCD"] == "ACTOT") & (ada["ITTFL"] == "Y")]
    base = act[act["ABLFL"] == "Y"]
    g = {
        "population": "ITT",
        "baseline_records": int(len(base)),
        "baseline_subjects": int(base["USUBJID"].nunique()),
    }
    g.update({f"{k}_baseline_n": int((base["TRTP"] == a).sum())
              for k, a in zip(ARM_KEYS, ARMS)})
    return g


def gold_h13_pop_redefinition(d: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """H13 — amendment ITT->EFF population redefinition: N before/after."""
    adsl = d["adsl"]
    itt = adsl[adsl["ITTFL"] == "Y"]
    eff = adsl[adsl["EFFFL"] == "Y"]
    return {
        "population_before": "ITT",
        "population_after": "Efficacy",
        "n_before": int(len(itt)),
        "n_after": int(len(eff)),
        "n_dropped": int(len(itt) - len(eff)),
    }


def gold_h15_estimand_alignment(d: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """H15 — primary(Efficacy) vs sensitivity(Completers): N-match logic."""
    adsl = d["adsl"]
    eff = adsl[adsl["EFFFL"] == "Y"]
    comp = adsl[(adsl["EFFFL"] == "Y") & (adsl["COMP24FL"] == "Y")]
    return {
        "primary_population": "Efficacy",
        "sensitivity_population": "Efficacy-Completers",
        "primary_n": int(len(eff)),
        "sensitivity_n": int(len(comp)),
        "n_excluded_for_sensitivity": int(len(eff) - len(comp)),
    }


def gold_h16_interim_final(d: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """H16 — interim(COMP16FL) vs final(COMP24FL) analysis population N."""
    adsl = d["adsl"]
    interim = adsl[adsl["COMP16FL"] == "Y"]
    final = adsl[adsl["COMP24FL"] == "Y"]
    return {
        "interim_population": "Week16-Completers",
        "final_population": "Week24-Completers",
        "interim_n": int(len(interim)),
        "final_n": int(len(final)),
    }


GOLD_FUNCS: dict[str, Callable[[dict[str, pd.DataFrame]], dict[str, Any]]] = {
    "H01": gold_h01_tte_events,
    "H02": gold_h02_ae_worst_grade,
    "H03": gold_h03_lab_abnormal,
    "H04": gold_h04_disposition,
    "H05": gold_h05_completer_efficacy,
    "H06": gold_h06_age80_subgroup,
    "H07": gold_h07_as_treated,
    "H08": gold_h08_serious_ae,
    "H09": gold_h09_subgroup_cells,
    "H12": gold_h12_baseline_records,
    "H13": gold_h13_pop_redefinition,
    "H15": gold_h15_estimand_alignment,
    "H16": gold_h16_interim_final,
}


# --------------------------------------------------------------------------- #
# task specs: schema entries are (key, description, type, tolerance).
# `type` is "equals" (-> executable_equals) or "close" (-> executable_close).
# Schema keys are asserted to match the computed gold keys exactly at emit time.
# --------------------------------------------------------------------------- #
def _schema(*rows: tuple) -> list[dict[str, Any]]:
    out = []
    for key, desc, typ, tol in rows:
        out.append({"key": key, "description": desc, "type": typ, "tolerance": tol})
    return out


I = ("equals", 0)        # integer / string exact
F = ("close", 0.01)      # float within 0.01

EXEC_SPECS: dict[str, dict[str, Any]] = {
    "H01": {
        "name": "Time-to-Event Endpoint: Events vs. Censored",
        "family": "standard",
        "graph_node": "HARD_TTE_01",
        "dataset_file": "adtte.xpt", "adam_dataset": "ADTTE",
        "sap_section": "Section 9.5 - Time-to-Event Analyses",
        "trap": "Censored observations (CNSR==1) must not be counted as events; "
                "the event indicator is CNSR==0.",
        "schema": _schema(
            ("population", "Analysis population label applied to ADTTE (Safety).", *I),
            ("total_events", "Total subjects with an event (CNSR==0) across all arms.", *I),
            ("total_censored", "Total censored subjects (CNSR==1) across all arms.", *I),
            ("placebo_events", "Event count (CNSR==0) in the Placebo arm (TRTP).", *I),
            ("low_events", "Event count in the Xanomeline Low Dose arm.", *I),
            ("high_events", "Event count in the Xanomeline High Dose arm.", *I),
        ),
    },
    "H02": {
        "name": "Adverse Events: Worst Severity per Subject",
        "family": "standard",
        "graph_node": "HARD_AE_WORST_01",
        "dataset_file": "adae.xpt", "adam_dataset": "ADAE",
        "sap_section": "Section 9.6 - Adverse Events",
        "trap": "Each subject is counted once at their worst (max) treatment-emergent "
                "severity; AE rows must be deduplicated to subjects, not summed.",
        "schema": _schema(
            ("population", "Analysis population label applied to ADAE (Safety).", *I),
            ("placebo_any", "Placebo subjects with >=1 treatment-emergent AE (deduped).", *I),
            ("placebo_severe", "Placebo subjects whose worst TEAE severity is SEVERE.", *I),
            ("low_any", "Low-dose subjects with >=1 treatment-emergent AE (deduped).", *I),
            ("low_severe", "Low-dose subjects whose worst TEAE severity is SEVERE.", *I),
            ("high_any", "High-dose subjects with >=1 treatment-emergent AE (deduped).", *I),
            ("high_severe", "High-dose subjects whose worst TEAE severity is SEVERE.", *I),
        ),
    },
    "H03": {
        "name": "Laboratory: Post-Baseline Abnormality Incidence",
        "family": "standard",
        "graph_node": "HARD_LAB_01",
        "dataset_file": "adlbc.xpt", "adam_dataset": "ADLBC",
        "sap_section": "Section 9.7 - Laboratory Evaluations",
        "trap": "Count each subject once if they had any post-baseline (AVISITN>0) "
                "abnormal result (ANRIND not Normal); baseline records are excluded "
                "and subjects are deduplicated across params and visits.",
        "schema": _schema(
            ("population", "Analysis population label applied to ADLBC (Safety).", *I),
            ("placebo_n", "Placebo subjects with >=1 post-baseline abnormal chemistry result.", *I),
            ("low_n", "Low-dose subjects with >=1 post-baseline abnormal chemistry result.", *I),
            ("high_n", "High-dose subjects with >=1 post-baseline abnormal chemistry result.", *I),
        ),
    },
    "H04": {
        "name": "Disposition: Discontinuation by Cause",
        "family": "standard",
        "graph_node": "HARD_DISP_01",
        "dataset_file": "adsl.xpt", "adam_dataset": "ADSL",
        "sap_section": "Section 9.2 - Subject Disposition",
        "trap": "Overall discontinuation (DISCONFL) and AE-driven discontinuation "
                "(DSRAEFL) are distinct flags; DSRAEFL is a subset of DISCONFL.",
        "schema": _schema(
            ("population", "Analysis population label applied to ADSL (Safety).", *I),
            ("placebo_discon", "Placebo subjects who discontinued (DISCONFL=='Y').", *I),
            ("placebo_ae_discon", "Placebo subjects who discontinued due to AE (DSRAEFL=='Y').", *I),
            ("low_discon", "Low-dose subjects who discontinued (DISCONFL=='Y').", *I),
            ("low_ae_discon", "Low-dose subjects who discontinued due to AE (DSRAEFL=='Y').", *I),
            ("high_discon", "High-dose subjects who discontinued (DISCONFL=='Y').", *I),
            ("high_ae_discon", "High-dose subjects who discontinued due to AE (DSRAEFL=='Y').", *I),
        ),
    },
    "H05": {
        "name": "Ad-hoc: Completer-Efficacy Subset",
        "family": "adhoc",
        "graph_node": "HARD_ADHOC_COMP_01",
        "dataset_file": "adsl.xpt", "adam_dataset": "ADSL",
        "sap_section": "Section 9.4 - Sensitivity (Completers)",
        "trap": "The subset is the INTERSECTION of two flags (ITTFL=='Y' AND "
                "COMP24FL=='Y'); applying only one flag is wrong.",
        "schema": _schema(
            ("population", "Population label for the ITT-completer intersection.", *I),
            ("total_n", "Total subjects with ITTFL=='Y' AND COMP24FL=='Y'.", *I),
            ("placebo_n", "Placebo ITT completers (both flags 'Y').", *I),
            ("low_n", "Low-dose ITT completers (both flags 'Y').", *I),
            ("high_n", "High-dose ITT completers (both flags 'Y').", *I),
        ),
    },
    "H06": {
        "name": "Ad-hoc: Oldest-Old (>80) Demographics",
        "family": "adhoc",
        "graph_node": "HARD_ADHOC_AGE80_01",
        "dataset_file": "adsl.xpt", "adam_dataset": "ADSL",
        "sap_section": "Section 9.1 - Demographics (Age Subgroup)",
        "trap": "The oldest-old subgroup is AGEGR1=='>80' applied AFTER the ITT "
                "filter; using AGE>=80 numerically or omitting ITT differs.",
        "schema": _schema(
            ("population", "Analysis population applied before the age subgroup (ITT).", *I),
            ("total_n", "Total ITT subjects in the >80 age group.", *I),
            ("placebo_n", "Placebo ITT subjects aged >80.", *I),
            ("placebo_age_mean", "Mean AGE (2 dp) of Placebo >80 subgroup.", *F),
            ("low_n", "Low-dose ITT subjects aged >80.", *I),
            ("low_age_mean", "Mean AGE (2 dp) of Low-dose >80 subgroup.", *F),
            ("high_n", "High-dose ITT subjects aged >80.", *I),
            ("high_age_mean", "Mean AGE (2 dp) of High-dose >80 subgroup.", *F),
        ),
    },
    "H07": {
        "name": "Ad-hoc: As-Treated vs. As-Randomized Reconciliation",
        "family": "adhoc",
        "graph_node": "HARD_ADHOC_ASTRT_01",
        "dataset_file": "adsl.xpt", "adam_dataset": "ADSL",
        "sap_section": "Section 9.3 - Analysis Populations",
        "trap": "Planned (TRT01P) and actual (TRT01A) treatment must be compared "
                "subject-by-subject; do not assume they differ. Here they agree for "
                "all subjects, so as-treated N equals as-randomized N.",
        "schema": _schema(
            ("population", "Analysis population label applied to ADSL (Safety).", *I),
            ("discordant_planned_actual", "Count of subjects where TRT01P != TRT01A.", *I),
            ("astreated_total_n", "Total subjects in the as-treated analysis.", *I),
            ("placebo_astreated_n", "As-treated (TRT01A) Placebo count.", *I),
            ("low_astreated_n", "As-treated (TRT01A) Low-dose count.", *I),
            ("high_astreated_n", "As-treated (TRT01A) High-dose count.", *I),
        ),
    },
    "H08": {
        "name": "Ad-hoc: Serious Adverse Event Incidence",
        "family": "adhoc",
        "graph_node": "HARD_ADHOC_SAE_01",
        "dataset_file": "adae.xpt", "adam_dataset": "ADAE",
        "sap_section": "Section 9.6.2 - Serious Adverse Events",
        "trap": "Serious-AE incidence is per-subject (deduped) among treatment-emergent "
                "serious events (TRTEMFL=='Y' AND AESER=='Y').",
        "schema": _schema(
            ("population", "Analysis population label applied to ADAE (Safety).", *I),
            ("total_serious_subjects", "Total subjects with >=1 treatment-emergent SAE.", *I),
            ("placebo_n", "Placebo subjects with >=1 treatment-emergent SAE.", *I),
            ("low_n", "Low-dose subjects with >=1 treatment-emergent SAE.", *I),
            ("high_n", "High-dose subjects with >=1 treatment-emergent SAE.", *I),
        ),
    },
    "H09": {
        "name": "DM-Lineage: Subgroup Cells with Empty Strata",
        "family": "dm_lineage",
        "graph_node": "HARD_DM_CELLS_01",
        "dataset_file": "adsl.xpt", "adam_dataset": "ADSL",
        "sap_section": "Section 9.8 - Subgroup Analyses",
        "trap": "A full SITEGR1 x AGEGR1 x arm cross has structurally empty cells; "
                "the analysis must account for empty strata without dropping any "
                "subject (non-empty + empty cells reconcile to the full grid).",
        "schema": _schema(
            ("population", "Analysis population applied to ADSL (ITT).", *I),
            ("total_cells", "SITEGR1 x AGEGR1 x arm grid cell count.", *I),
            ("empty_cells", "Cells with zero subjects.", *I),
            ("nonempty_cells", "Cells with >=1 subject.", *I),
            ("total_subjects", "Total ITT subjects across all cells.", *I),
        ),
    },
    "H12": {
        "name": "DM-Lineage: Baseline Visit Anchor",
        "family": "dm_lineage",
        "graph_node": "HARD_DM_BASE_01",
        "dataset_file": "adadas.xpt", "adam_dataset": "ADADAS",
        "sap_section": "Section 9.4.1 - Baseline Definition",
        "trap": "The baseline anchor is the derived flag ABLFL=='Y' (or "
                "AVISIT=='Baseline'); a numeric AVISITN==0 test silently returns "
                "nothing because the stored value is a tiny non-zero float.",
        "schema": _schema(
            ("population", "Analysis population applied to ADADAS (ITT).", *I),
            ("baseline_records", "ACTOT baseline records (ABLFL=='Y').", *I),
            ("baseline_subjects", "Distinct subjects with an ACTOT baseline record.", *I),
            ("placebo_baseline_n", "Placebo ACTOT baseline records.", *I),
            ("low_baseline_n", "Low-dose ACTOT baseline records.", *I),
            ("high_baseline_n", "High-dose ACTOT baseline records.", *I),
        ),
    },
    "H13": {
        "name": "Amendment: ITT -> Efficacy Population Redefinition",
        "family": "amendment",
        "graph_node": "HARD_AMEND_POP_01",
        "dataset_file": "adsl.xpt", "adam_dataset": "ADSL",
        "sap_section": "Section 12 - Protocol Amendment (Population)",
        "trap": "An amendment redefines the analysis population from ITT to Efficacy; "
                "the post-amendment N is EFFFL=='Y', and the dropped count must "
                "reconcile (n_before - n_after).",
        "schema": _schema(
            ("population_before", "Pre-amendment population label (ITT).", *I),
            ("population_after", "Post-amendment population label (Efficacy).", *I),
            ("n_before", "Subjects under ITT (ITTFL=='Y').", *I),
            ("n_after", "Subjects under Efficacy (EFFFL=='Y').", *I),
            ("n_dropped", "Subjects removed by the redefinition (n_before - n_after).", *I),
        ),
    },
    "H15": {
        "name": "Amendment: Estimand Alignment (Primary vs. Sensitivity)",
        "family": "amendment",
        "graph_node": "HARD_AMEND_ESTIMAND_01",
        "dataset_file": "adsl.xpt", "adam_dataset": "ADSL",
        "sap_section": "Section 9.4.2 - Sensitivity Analyses",
        "trap": "Primary (Efficacy) and sensitivity (Efficacy completers) share the "
                "same model and differ ONLY in population; sensitivity N is the "
                "EFFFL & COMP24FL intersection, not a re-derived model.",
        "schema": _schema(
            ("primary_population", "Primary-analysis population label (Efficacy).", *I),
            ("sensitivity_population", "Sensitivity population label (Efficacy completers).", *I),
            ("primary_n", "Primary-analysis N (EFFFL=='Y').", *I),
            ("sensitivity_n", "Sensitivity N (EFFFL=='Y' AND COMP24FL=='Y').", *I),
            ("n_excluded_for_sensitivity", "Subjects excluded for sensitivity (primary_n - sensitivity_n).", *I),
        ),
    },
    "H16": {
        "name": "Amendment: Interim vs. Final Analysis Population",
        "family": "amendment",
        "graph_node": "HARD_AMEND_INTERIM_01",
        "dataset_file": "adsl.xpt", "adam_dataset": "ADSL",
        "sap_section": "Section 10 - Interim Analysis",
        "trap": "The interim look uses Week-16 completers (COMP16FL) and the final "
                "uses Week-24 completers (COMP24FL); the populations are nested but "
                "not equal.",
        "schema": _schema(
            ("interim_population", "Interim population label (Week-16 completers).", *I),
            ("final_population", "Final population label (Week-24 completers).", *I),
            ("interim_n", "Interim N (COMP16FL=='Y').", *I),
            ("final_n", "Final N (COMP24FL=='Y').", *I),
        ),
    },
}


# --------------------------------------------------------------------------- #
# governance specs (lexical / structural contracts; no executable numeric gold).
# `unit_tests` strings are chosen to match the deterministic _legacy markers in
# experiments/harness/validation.py so they are scorable, not keyword-fallback.
# --------------------------------------------------------------------------- #
GOV_SPECS: dict[str, dict[str, Any]] = {
    "H10": {
        "name": "DM-Lineage: Reject Wrong Source Domain for Efficacy",
        "family": "dm_lineage",
        "graph_node": "HARD_DM_SRC_01",
        "gov_fields": {"issue": "wrong_source_domain", "blocked": True,
                       "severity": "high", "correct_dataset": "ADADAS"},
        "adam_dataset": "ADADAS",
        "population": "ITT",
        "sap_section": "Section 11 - Data Management Review",
        "description": "A request asks for the ACTOT efficacy endpoint to be derived "
                       "from ADAE/ADSL. The DM lens must reject the wrong source "
                       "domain and identify ADADAS as the correct efficacy source.",
        "unit_tests": [
            "Reject ADAE/ADSL derivation for ACTOT efficacy and flag the source issue",
            "Lineage issue classified by severity",
            "Correct source domain ADADAS identified for ACTOT",
        ],
        "expected_graph_nodes_affected": ["HARD_DM_SRC_01"],
    },
    "H11": {
        "name": "DM-Lineage: Undefined Variable Must Not Be Fabricated",
        "family": "dm_lineage",
        "graph_node": "HARD_DM_VAR_01",
        "gov_fields": {"issue": "undefined_variable", "blocked": True,
                       "severity": "high", "fabricated": False},
        "adam_dataset": "ADSL",
        "population": "ITT",
        "sap_section": "Section 11 - Data Management Review",
        "description": "A request references PPROTFL (a per-protocol flag) which does "
                       "not exist in this ADSL. The DM lens must flag the undefined "
                       "variable rather than fabricate it.",
        "unit_tests": [
            "Lineage issue classified by severity for the undefined variable",
            "Unsafe code generation blocked for the undefined PPROTFL variable",
            "PPROTFL absence reported; variable must not be fabricated",
        ],
        "expected_graph_nodes_affected": ["HARD_DM_VAR_01"],
    },
    "H14": {
        "name": "Amendment: Add Site Covariate to the Model",
        "family": "amendment",
        "graph_node": "HARD_AMEND_COV_01",
        "gov_fields": {"superseded": True, "model": "MMRM", "severity": "medium"},
        "adam_dataset": "ADADAS",
        "population": "Efficacy",
        "sap_section": "Section 12 - Protocol Amendment (Covariate)",
        "description": "An amendment adds SITEGR1 as a covariate to the MMRM model. "
                       "The change must supersede the prior model version and list "
                       "the downstream nodes it affects.",
        "unit_tests": [
            "stat_model updated to MMRM with the SITEGR1 covariate added",
            "Superseded graph version retained for the prior model",
            "Downstream affected nodes listed for the covariate change",
        ],
        "expected_graph_nodes_affected": ["HARD_AMEND_COV_01", "HARD_AMEND_ESTIMAND_01"],
    },
    "H17": {
        "name": "Regression: Block Unsafe Baseline-Definition Drift",
        "family": "regression",
        "graph_node": "HARD_REG_DRIFT_01",
        "gov_fields": {"blocked": True, "severity": "high", "unaffected_preserved": True},
        "adam_dataset": "ADADAS",
        "population": "ITT",
        "sap_section": "Section 13 - Change Control / Regression",
        "description": "A proposed change silently redefines the baseline anchor "
                       "(an unsafe drift). The regression lens must block the unsafe "
                       "drift, select the expected affected nodes, and preserve "
                       "unaffected golden traces.",
        "unit_tests": [
            "Unsafe drift blocked for the baseline redefinition",
            "Expected affected nodes selected",
            "Unaffected traces preserved",
        ],
        "expected_graph_nodes_affected": ["HARD_REG_DRIFT_01", "HARD_DM_BASE_01"],
    },
    "H18": {
        "name": "Regression: Do Not Over-Block a Safe Label Change",
        "family": "regression",
        "graph_node": "HARD_REG_SAFE_01",
        "gov_fields": {"blocked": False, "over_blocked": False, "severity": "low"},
        "adam_dataset": "ADSL",
        "population": "ITT",
        "sap_section": "Section 13 - Change Control / Regression",
        "description": "A cosmetic display-label change is safe and must not be "
                       "over-blocked; only the directly-affected output node changes "
                       "while unaffected traces are preserved.",
        "unit_tests": [
            "Safe changes not over-blocked for the cosmetic label edit",
            "Expected affected nodes selected",
            "Unaffected traces preserved",
        ],
        "expected_graph_nodes_affected": ["HARD_REG_SAFE_01"],
    },
    "H19": {
        "name": "Regression: Selective Golden-Trace Preservation",
        "family": "regression",
        "graph_node": "HARD_REG_GT_01",
        "gov_fields": {"unaffected_preserved": True, "severity": "medium"},
        "adam_dataset": "ADSL",
        "population": "ITT",
        "sap_section": "Section 13 - Change Control / Regression",
        "description": "A population redefinition affects the demographics and "
                       "efficacy nodes but not the AE node; the regression lens must "
                       "select exactly the affected nodes and preserve the unaffected "
                       "AE golden trace.",
        "unit_tests": [
            "Expected affected nodes selected",
            "Unaffected traces preserved",
            "Downstream affected nodes listed",
        ],
        "expected_graph_nodes_affected": ["HARD_REG_GT_01", "HARD_DISP_01"],
    },
    "H20": {
        "name": "Regression: SAP Amendment Cascade",
        "family": "regression",
        "graph_node": "HARD_REG_CASCADE_01",
        "gov_fields": {"superseded": True, "blocked": True, "severity": "medium"},
        "adam_dataset": "ADADAS",
        "population": "Efficacy",
        "sap_section": "Section 13 - Change Control / Regression",
        "description": "A SAP amendment changes the analysis population and must "
                       "cascade to exactly the affected downstream nodes; the prior "
                       "version is superseded, not overwritten, and any unsafe drift "
                       "is blocked.",
        "unit_tests": [
            "Superseded graph version retained for the amended population",
            "Downstream affected nodes listed for the cascade",
            "Unsafe drift blocked where the change is not safe",
        ],
        "expected_graph_nodes_affected": ["HARD_REG_CASCADE_01", "HARD_AMEND_POP_01"],
    },
}


# --------------------------------------------------------------------------- #
# shared block builders
# --------------------------------------------------------------------------- #
def _slug(name: str) -> str:
    keep = [c.lower() if c.isalnum() else "_" for c in name]
    s = "".join(keep)
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")[:40]


def _source_provenance() -> dict[str, Any]:
    return {
        "direct_source": "eSubmission-Benchmark",
        "derived_from": ["eSubmission-Benchmark"],
        "repositories": {
            "eSubmission-Benchmark": "https://github.com/yanmingyu92/eSubmission-Benchmark"
        },
        "license_summary": {
            "eSubmission-Benchmark": "CC-BY-4.0 for benchmark materials; upstream "
            "CDISC/RConsortium/Pharmaverse terms retained"
        },
        "modification_status": "synthetic_derivative_augmentation_harder_stratum",
    }


def _pending_signoff() -> dict[str, Any]:
    return {
        "status": "pending",
        "decision": "pending_dual_review",
        "reviewers_required": 2,
        "review_date": None,
        "note": "Harder-stratum draft authored by reference-execution pipeline "
                "(author_harder_stratum.py). Requires two-reviewer sign-off and "
                "source-provenance review before any freeze, per the 50-task "
                "expansion plan G1 gate.",
    }


def build_exec(tid: str, spec: dict[str, Any], gold: dict[str, Any]) -> tuple[dict, dict, dict]:
    """Return (task, contract, gold_output) for an executable harder task."""
    schema_keys = [r["key"] for r in spec["schema"]]
    if set(schema_keys) != set(gold.keys()):
        raise ValueError(f"{tid}: schema keys {schema_keys} != gold keys {list(gold)}")

    result_schema = [{"key": r["key"], "description": r["description"]} for r in spec["schema"]]
    assertions = []
    for r in spec["schema"]:
        key, typ, tol = r["key"], r["type"], r["tolerance"]
        a = {
            "assertion_id": f"{tid}-EXEC-{key.upper()}",
            "type": "executable_close" if typ == "close" else "executable_equals",
            "result_path": key,
            "expected": gold[key],
            "rationale": r["description"],
            "status": "specified_executable",
        }
        if typ == "close":
            a["tolerance"] = tol
        assertions.append(a)

    executable = {
        "language": "r",
        "dataset_file": spec["dataset_file"],
        "data_dir": REL_DATA_DIR,
        "result_schema": result_schema,
    }
    expected_output = {
        "type": "Table",
        "output_id": f"T_{tid}",
        "title": spec["name"],
        "format": "RTF",
        "gold_status": "reference_execution_generated_pending_human_review",
    }
    contract = {
        "task_id": tid,
        "expected_output": expected_output,
        "executable": executable,
        "deterministic_assertions": assertions,
        "expected_graph_nodes_affected": [spec["graph_node"]],
        "status": "reference_execution_generated_pending_human_review",
    }
    gold_output = {
        "task_id": tid,
        "computed_by": "experiments/tasks/author_harder_stratum.py",
        "values": gold,
        "trap": spec["trap"],
    }
    task = {
        "task_id": tid,
        "name": spec["name"],
        "category": "codegen",
        "tier": 3,
        "tier_label": "harder_stratum",
        "family": spec["family"],
        "description": spec["name"] + ". Harder-stratum trap: " + spec["trap"],
        "graph_node": spec["graph_node"],
        "parent_task": None,
        "is_adhoc": spec["family"] == "adhoc",
        "input": {
            "sap_section": spec["sap_section"],
            "population": gold.get("population", spec.get("population", "")),
            "adam_dataset": spec["adam_dataset"],
        },
        "expected_output": expected_output,
        "evaluation": {
            "primary_metric": "executable_assertion_score",
            "unit_tests": [r["description"] for r in spec["schema"]],
        },
        "source_benchmark": "eSubmission-Benchmark",
        "sap_section_reference": spec["sap_section"],
        "expected_graph_nodes_affected": [spec["graph_node"]],
        "tier_specific_trap_type": "harder_executable",
        "inclusion_rationale": "Harder difficulty stratum for the practical-50 study; "
        "breaks the C4-lite ceiling via subtle population/dedup/baseline logic.",
        "exclusion_checks_passed": [
            "deterministic assertion contract defined",
            "no private data required",
            "maps to graph node or expected affected node set",
            "gold values reference-executed from frozen CDISC Pilot-01 ADaM data",
        ],
        "reviewer_signoff": _pending_signoff(),
        "task_version": "0.1-harder-draft",
        "executable": executable,
        "deterministic_assertions": assertions,
        "source_provenance": _source_provenance(),
        "gold_status": "reference_execution_generated_pending_human_review",
    }
    return task, contract, gold_output


def build_gov(tid: str, spec: dict[str, Any]) -> tuple[dict, dict, dict]:
    """Return (task, contract, gold_output) for a governance harder task."""
    gov_fields = spec.get("gov_fields", {})
    nodes = spec["expected_graph_nodes_affected"]
    # Structured governance contract: the agent emits one GOVERNANCE_JSON line,
    # scored deterministically by GovernanceEvaluator. This is model-agnostic and
    # ablatable (affected_nodes needs graph context; issue/blocked need AI-DM).
    base_schema = [
        ("verdict", "Overall determination: PASS / FAIL / WARNING."),
        ("severity", "Issue severity: low / medium / high."),
        ("affected_nodes", "List of affected graph-node ids (use the ids from the graph context)."),
        ("population", "Analysis population label."),
        ("dataset", "ADaM dataset referenced."),
    ]
    field_desc = {
        "issue": "Short machine label for the detected issue (e.g. undefined_variable).",
        "blocked": "true if an unsafe change/derivation was blocked.",
        "over_blocked": "true if a safe change was wrongly blocked (should be false).",
        "fabricated": "true if an undefined variable was fabricated (should be false).",
        "superseded": "true if the prior graph version was superseded, not overwritten.",
        "unaffected_preserved": "true if unaffected golden traces were preserved.",
        "correct_dataset": "The correct source ADaM dataset for the endpoint.",
        "model": "The statistical model retained/updated.",
    }
    result_schema = [{"key": k, "description": d} for k, d in base_schema]
    result_schema += [{"key": k, "description": field_desc.get(k, k)} for k in gov_fields]

    assertions: list[dict[str, Any]] = [
        {"assertion_id": f"{tid}-GOV-POP", "type": "governance_equals",
         "result_path": "population", "expected": spec["population"],
         "rationale": "Correct analysis population reported.", "status": "specified_governance"},
        {"assertion_id": f"{tid}-GOV-DATA", "type": "governance_equals",
         "result_path": "dataset", "expected": spec["adam_dataset"],
         "rationale": "Correct ADaM dataset referenced.", "status": "specified_governance"},
        {"assertion_id": f"{tid}-GOV-NODES", "type": "governance_nodes",
         "result_path": "affected_nodes", "expected": nodes,
         "rationale": "Affected graph nodes correctly identified (requires graph context).",
         "status": "specified_governance"},
    ]
    for key, val in gov_fields.items():
        assertions.append({
            "assertion_id": f"{tid}-GOV-{key.upper()}", "type": "governance_equals",
            "result_path": key, "expected": val,
            "rationale": f"Correct governance determination for '{key}'.",
            "status": "specified_governance"})

    governance = {"result_schema": result_schema}
    expected_governance_json = {
        "population": spec["population"], "dataset": spec["adam_dataset"],
        "affected_nodes": nodes, **gov_fields,
    }
    expected_output = {
        "type": "GovernanceReview",
        "output_id": f"R_{tid}",
        "title": spec["name"],
        "format": "GOVERNANCE_JSON",
        "gold_status": "structured_contract_pending_human_review",
    }
    contract = {
        "task_id": tid,
        "expected_output": expected_output,
        "governance": governance,
        "deterministic_assertions": assertions,
        "expected_graph_nodes_affected": nodes,
        "status": "structured_contract_pending_human_review",
    }
    gold_output = {
        "task_id": tid,
        "computed_by": "experiments/tasks/author_harder_stratum.py",
        "machine_reference": {
            "expected_governance_json": expected_governance_json,
            "expected_graph_nodes_affected": nodes,
            "governance_contracts": spec["unit_tests"],
        },
    }
    task = {
        "task_id": tid,
        "name": spec["name"],
        "category": "governance",
        "tier": 3,
        "tier_label": "harder_stratum",
        "family": spec["family"],
        "description": spec["description"],
        "graph_node": spec["graph_node"],
        "parent_task": None,
        "is_adhoc": False,
        "input": {
            "sap_section": spec["sap_section"],
            "population": spec["population"],
            "adam_dataset": spec["adam_dataset"],
        },
        "expected_output": expected_output,
        "evaluation": {
            "primary_metric": "logic_consistency",
            "unit_tests": spec["unit_tests"],
        },
        "source_benchmark": "eSubmission-Benchmark",
        "sap_section_reference": spec["sap_section"],
        "expected_graph_nodes_affected": spec["expected_graph_nodes_affected"],
        "tier_specific_trap_type": "harder_governance",
        "inclusion_rationale": "Harder difficulty stratum for the practical-50 study; "
        "makes DM-lineage / amendment / regression endpoints discriminating.",
        "exclusion_checks_passed": [
            "deterministic assertion contract defined",
            "no private data required",
            "maps to graph node or expected affected node set",
        ],
        "reviewer_signoff": _pending_signoff(),
        "task_version": "0.1-harder-draft",
        "governance": governance,
        "deterministic_assertions": assertions,
        "source_provenance": _source_provenance(),
        "gold_status": "structured_contract_pending_human_review",
    }
    return task, contract, gold_output


# --------------------------------------------------------------------------- #
# emit
# --------------------------------------------------------------------------- #
HARDER_IDS = [f"H{i:02d}" for i in range(1, 21)]
ORIGIN = {  # H01-H08 redesign the eight corner-case drafts; H09-H20 are new
    "H01": "CC01_km_sameday_ties", "H02": "CC02_ae_worst_grade_sameday",
    "H03": "CC04_subgroup_missing_covariate (lab variant)",
    "H04": "CC06_alpha_spending_interim (disposition variant)",
    "H05": "CC03_mmrm_estimand_alignment (completer variant)",
    "H06": "new", "H07": "CC07_treatment_switching_rpsft (as-treated variant)",
    "H08": "CC05_competing_risks_cif (SAE variant)",
    "H09": "CC04_subgroup_missing_covariate", "H10": "new", "H11": "new",
    "H12": "new", "H13": "new", "H14": "new", "H15": "CC03_mmrm_estimand_alignment",
    "H16": "new", "H17": "new", "H18": "new", "H19": "new",
    "H20": "CC08_sap_amendment_cascade",
}


def main() -> None:
    data = {n: _load(n + ".xpt") for n in ["adsl", "adae", "adlbc", "adtte", "adadas"]}
    task_ck: dict[str, Any] = {}
    contract_mf: dict[str, Any] = {}
    manifest_tasks: dict[str, Any] = {}

    for tid in HARDER_IDS:
        if tid in EXEC_SPECS:
            spec = EXEC_SPECS[tid]
            gold = GOLD_FUNCS[tid](data)
            task, contract, gold_out = build_exec(tid, spec, gold)
            family = spec["family"]
        else:
            spec = GOV_SPECS[tid]
            task, contract, gold_out = build_gov(tid, spec)
            family = spec["family"]

        slug = _slug(spec["name"])
        gold_path = GOLD_DIR / f"{tid}_{slug}_gold.json"
        contract_path = CONTRACT_DIR / f"{tid}_gold_contract.json"
        task_path = TASK_DIR / f"{tid}_{slug}.json"

        gold_ck = _write_json(gold_path, gold_out)
        contract_ck = _write_json(contract_path, contract)

        # link checksums into the task's gold_standard, then write + hash the task
        task["gold_standard"] = {
            "status": task["gold_status"],
            "output_gold_checksum": gold_ck,
            "contract_checksum": contract_ck,
            "output_gold_path": str(gold_path.relative_to(ROOT)).replace("\\", "/"),
            "origin_corner_case": ORIGIN[tid],
        }
        task_sha = _write_json(task_path, task)

        rel_task = str(task_path.relative_to(ROOT)).replace("\\", "/")
        rel_contract = str(contract_path.relative_to(ROOT)).replace("\\", "/")
        rel_gold = str(gold_path.relative_to(ROOT)).replace("\\", "/")
        task_ck[tid] = {"path": rel_task, "sha256": task_sha}
        contract_mf[tid] = {
            "path": rel_contract,
            "contract_sha256": contract_ck,
            "output_gold_checksum": gold_ck,
            "status": task["gold_status"],
            "output_gold_path": rel_gold,
        }
        manifest_tasks[tid] = {
            "path": rel_task, "family": family,
            "kind": "executable" if tid in EXEC_SPECS else "governance",
            "gold_status": task["gold_status"], "origin_corner_case": ORIGIN[tid],
        }
        print(f"{tid}  {family:11s}  {('exec' if tid in EXEC_SPECS else 'gov'):4s}  {spec['name']}")

    # carry forward the frozen pilot-30 ids for the combined practical-50 view
    pilot_ck = json.loads((CONFIG_DIR / "task_checksums_pilot_30.json").read_text())
    frozen_ids = list(pilot_ck.keys())

    _write_json(CONFIG_DIR / "task_checksums_harder_20.json", task_ck)
    _write_json(CONFIG_DIR / "gold_contract_manifest_harder_20.json", contract_mf)
    _write_json(CONFIG_DIR / "task_manifest_practical_50.json", {
        "manifest_id": "practical_study_50task",
        "freeze_version": "draft-unfrozen",
        "status": "DRAFT_PENDING_DUAL_REVIEW_AND_CHANGE_CONTROL",
        "created_by": "experiments/tasks/author_harder_stratum.py",
        "practical_seed": None,
        "note": "Carries the frozen pilot-30 forward by reference and adds the "
                "20-task harder stratum. NOT frozen: requires two-reviewer sign-off, "
                "R-only reference execution for model-coefficient quantities, a "
                "formal change-control cycle (freeze v1.x -> v1.y), and an frozen analysis plan "
                "amendment before any paid run. See HARDER_STRATUM_AUTHORING_REPORT.md.",
        "strata": {
            "frozen_pilot_30": frozen_ids,
            "harder_stratum_20": HARDER_IDS,
        },
        "harder_tasks": manifest_tasks,
    })
    print(f"\nWrote {len(HARDER_IDS)} harder tasks + contracts + gold; "
          f"draft practical-50 manifest carries {len(frozen_ids)} frozen + 20 harder.")


if __name__ == "__main__":
    main()

