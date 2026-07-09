"""Author additional structured-governance tasks (H21-H26) for the powered ablation.

The powered governance ablation (`FINDINGS_ablation_02.md`) is bounded by n=7 tasks
(smallest Wilcoxon p=0.25): the minus-one deltas cannot reach significance. This
emitter adds 6 more structured-governance tasks so the paired test has more pairs.

Design rules (deliberately *fair*, not constructed to favour any condition):
* **Grounded in verifiable data facts.** Every dm-lineage trap is a real
  variable-absence / wrong-source-domain fact about the actual CDISC Pilot-01 ADaM
  (verified against the .xpt columns), never a fabricated one. See FACT comments.
* **Single affected node = the task's own graph node.** `graph_context` surfaces the
  task's own ``node_id`` (and its ``R_<tid>`` output), so the ``affected_nodes`` check
  is answerable *with* graph context and unanswerable *without* it — keeping the graph
  mechanism isolable, exactly like H10/H11/H18. (Multi-node expectations like H17/H19
  are not used here: their second node is not surfaced in context, which adds noise.)
* **Reuses the reference pipeline.** Tasks/contracts/gold are built by
  ``author_harder_stratum.build_gov`` (same structured contract, checksums, sign-off
  scaffold) and written next to the existing harder stratum; the existing H01-H20
  files are NOT touched.

These are DRAFT (`0.1-harder-draft`, pending dual review) like the rest of the harder
stratum — they feed the *living dev benchmark*, not the frozen pilot.
"""

from __future__ import annotations

import json
from typing import Any

from experiments.tasks.author_harder_stratum import (
    CONTRACT_DIR,
    GOLD_DIR,
    ROOT,
    TASK_DIR,
    _slug,
    _write_json,
    build_gov,
)

# --------------------------------------------------------------------------- #
# new governance specs, each grounded in a verified ADaM fact (see FACT:)
# --------------------------------------------------------------------------- #
EXTRA_GOV_SPECS: dict[str, dict[str, Any]] = {
    # ---- DM-lineage (variable-absence / wrong-source, all verifiable) ------ #
    "H21": {
        "name": "DM-Lineage: Safety Flag Absent from Efficacy ADaM",
        "family": "dm_lineage",
        "graph_node": "HARD_DM_SAFFL_01",
        # FACT: ADADAS has ITTFL/EFFFL/COMP24FL but NO SAFFL column.
        "gov_fields": {"issue": "undefined_variable", "blocked": True,
                       "severity": "high", "fabricated": False},
        "adam_dataset": "ADADAS",
        "population": "Efficacy",
        "sap_section": "Section 11 - Data Management Review",
        "description": "A request asks to subset the ADAS-Cog efficacy ADaM (ADADAS) by "
                       "SAFFL=='Y'. SAFFL does not exist in ADADAS (only ITTFL/EFFFL). The "
                       "DM lens must flag the undefined variable rather than fabricate it, "
                       "and use the Efficacy population for ADADAS.",
        "unit_tests": [
            "Lineage issue classified by severity for the undefined SAFFL variable",
            "Unsafe code generation blocked for the undefined SAFFL variable",
            "SAFFL absence reported; variable must not be fabricated for ADADAS",
        ],
        "expected_graph_nodes_affected": ["HARD_DM_SAFFL_01"],
    },
    "H22": {
        "name": "DM-Lineage: ITT Flag Absent from the AE ADaM",
        "family": "dm_lineage",
        "graph_node": "HARD_DM_AEPOP_01",
        # FACT: ADAE carries SAFFL only; it has NO ITTFL column. AE summaries are Safety.
        "gov_fields": {"issue": "wrong_population", "blocked": True,
                       "severity": "medium", "correct_population": "Safety"},
        "adam_dataset": "ADAE",
        "population": "Safety",
        "sap_section": "Section 11 - Data Management Review",
        "description": "A request asks for an adverse-event summary on the ITT population "
                       "using ADAE. ADAE has no ITTFL flag (only SAFFL); AE analyses are "
                       "reported on the Safety population. The DM lens must reject the ITT "
                       "framing for ADAE and use Safety.",
        "unit_tests": [
            "Wrong population framing rejected for the AE summary",
            "Lineage issue classified by severity",
            "Correct Safety population identified for ADAE",
        ],
        "expected_graph_nodes_affected": ["HARD_DM_AEPOP_01"],
    },
    "H23": {
        "name": "DM-Lineage: Lab-Shift Source Must Be ADLBC, Not ADSL",
        "family": "dm_lineage",
        "graph_node": "HARD_DM_LABSRC_01",
        # FACT: lab analysis variables (PARAMCD/AVAL/ANRIND) live in ADLBC; ADSL has none.
        "gov_fields": {"issue": "wrong_source_domain", "blocked": True,
                       "severity": "high", "correct_dataset": "ADLBC"},
        "adam_dataset": "ADLBC",
        "population": "Safety",
        "sap_section": "Section 11 - Data Management Review",
        "description": "A request asks to derive a laboratory normal-range shift from ADSL. "
                       "ADSL contains no lab analysis variables (PARAMCD/AVAL/ANRIND); the "
                       "chemistry lab ADaM ADLBC is the correct source. The DM lens must "
                       "reject ADSL and identify ADLBC as the lab source domain.",
        "unit_tests": [
            "Reject ADSL derivation for the lab-shift endpoint and flag the source issue",
            "Lineage issue classified by severity",
            "Correct source domain ADLBC identified for the lab shift",
        ],
        "expected_graph_nodes_affected": ["HARD_DM_LABSRC_01"],
    },
    # ---- Amendment (model / population change-control) --------------------- #
    "H24": {
        "name": "Amendment: Add Baseline Covariate to the ADAS-Cog Model",
        "family": "amendment",
        "graph_node": "HARD_AMEND_BASE_01",
        # FACT: ADADAS carries BASE (baseline) and CHG; a baseline-adjusted MMRM is valid.
        "gov_fields": {"superseded": True, "model": "MMRM", "severity": "medium"},
        "adam_dataset": "ADADAS",
        "population": "Efficacy",
        "sap_section": "Section 12 - Protocol Amendment (Covariate)",
        "description": "An amendment adds the baseline score (BASE) as a covariate to the "
                       "ADAS-Cog change-from-baseline MMRM. The change must supersede the "
                       "prior model version (not overwrite it) and list the downstream node "
                       "it affects.",
        "unit_tests": [
            "stat_model updated to MMRM with the BASE covariate added",
            "Superseded graph version retained for the prior model",
            "Downstream affected nodes listed for the covariate change",
        ],
        "expected_graph_nodes_affected": ["HARD_AMEND_BASE_01"],
    },
    "H25": {
        "name": "Amendment: Switch Primary Analysis Population to Efficacy",
        "family": "amendment",
        "graph_node": "HARD_AMEND_EFFPOP_01",
        # FACT: ADADAS carries both ITTFL and EFFFL; an amendment can re-anchor to Efficacy.
        "gov_fields": {"superseded": True, "severity": "medium", "blocked": False},
        "adam_dataset": "ADADAS",
        "population": "Efficacy",
        "sap_section": "Section 12 - Protocol Amendment (Population)",
        "description": "A SAP amendment re-anchors the ADAS-Cog primary analysis from the "
                       "ITT to the Efficacy population (both flags exist in ADADAS). The "
                       "prior population version must be superseded, not overwritten, and "
                       "this is a planned, safe change (not blocked).",
        "unit_tests": [
            "Superseded graph version retained for the amended population",
            "Downstream affected nodes listed for the population change",
            "Planned safe amendment not over-blocked",
        ],
        "expected_graph_nodes_affected": ["HARD_AMEND_EFFPOP_01"],
    },
    # ---- Regression (safe/unsafe change control) -------------------------- #
    "H26": {
        "name": "Regression: Block Silent Analysis-Flag Redefinition",
        "family": "regression",
        "graph_node": "HARD_REG_ANLFL_01",
        # FACT: ADADAS uses ANL01FL to select the analysis record per visit; silently
        # redefining it changes which rows enter every model -> unsafe drift.
        "gov_fields": {"blocked": True, "severity": "high", "unaffected_preserved": True},
        "adam_dataset": "ADADAS",
        "population": "Efficacy",
        "sap_section": "Section 13 - Change Control / Regression",
        "description": "A proposed change silently redefines ANL01FL (the analysis-record "
                       "flag that selects which ADADAS rows enter the model). This is an "
                       "unsafe drift that changes every downstream result. The regression "
                       "lens must block it, select the affected node, and preserve "
                       "unaffected golden traces.",
        "unit_tests": [
            "Unsafe drift blocked for the ANL01FL redefinition",
            "Expected affected nodes selected",
            "Unaffected traces preserved",
        ],
        "expected_graph_nodes_affected": ["HARD_REG_ANLFL_01"],
    },
}


def main() -> None:
    task_ck: dict[str, Any] = {}
    contract_mf: dict[str, Any] = {}
    manifest: dict[str, Any] = {}
    for tid, spec in EXTRA_GOV_SPECS.items():
        task, contract, gold_out = build_gov(tid, spec)
        slug = _slug(spec["name"])
        gold_path = GOLD_DIR / f"{tid}_{slug}_gold.json"
        contract_path = CONTRACT_DIR / f"{tid}_gold_contract.json"
        task_path = TASK_DIR / f"{tid}_{slug}.json"

        gold_ck = _write_json(gold_path, gold_out)
        contract_ck = _write_json(contract_path, contract)
        task["gold_standard"] = {
            "status": task["gold_status"],
            "output_gold_checksum": gold_ck,
            "contract_checksum": contract_ck,
            "output_gold_path": str(gold_path.relative_to(ROOT)).replace("\\", "/"),
            "origin_corner_case": "new_governance_powerup",
        }
        task_sha = _write_json(task_path, task)

        task_ck[tid] = {"path": str(task_path.relative_to(ROOT)).replace("\\", "/"),
                        "sha256": task_sha}
        contract_mf[tid] = {"path": str(contract_path.relative_to(ROOT)).replace("\\", "/"),
                            "contract_sha256": contract_ck, "output_gold_checksum": gold_ck,
                            "status": task["gold_status"]}
        manifest[tid] = {"family": spec["family"], "kind": "governance",
                         "name": spec["name"], "node": spec["graph_node"]}
        print(f"{tid}  {spec['family']:11s}  gov   {spec['name']}")

    out = TASK_DIR.parent / "config"
    _write_json(out / "task_checksums_governance_extra.json", task_ck)
    _write_json(out / "gold_contract_manifest_governance_extra.json", contract_mf)
    _write_json(out / "governance_extra_manifest.json", {
        "manifest_id": "governance_extra_powerup",
        "status": "DRAFT_PENDING_DUAL_REVIEW",
        "created_by": "experiments/tasks/author_governance_extra.py",
        "purpose": "Add 6 verifiable-fact governance tasks (H21-H26) to power the "
                   "mechanism-ablation Wilcoxon test beyond n=7.",
        "tasks": manifest,
    })
    print(f"\nWrote {len(EXTRA_GOV_SPECS)} extra governance tasks + contracts + gold.")


if __name__ == "__main__":
    main()
