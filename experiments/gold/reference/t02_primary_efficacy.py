"""
T02: Primary Efficacy Analysis (ADAS-Cog) - Reference Execution

True MMRM (REML, unstructured within-subject covariance) of ADAS-Cog(11) change
from baseline at Week 24 for the ITT population, delegated to the canonical R
reference ``efficacy_mmrm.R``. R is the ground truth because the scored artifacts
are R code; this entry point reproduces the committed gold (population,
analysis-set N, Week-24 LS-means, and treatment differences vs placebo) exactly.
"""
from __future__ import annotations
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

TASK_ID = "T02"
GOLD_FILE = "T02_primary_efficacy_gold.json"
REF = Path(__file__).resolve().parent / "efficacy_mmrm.R"


def _rscript() -> str:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from experiments.harness.validation import find_rscript
    exe = find_rscript()
    if not exe:
        raise RuntimeError("Rscript not available; see reproducibility/.../r_environment_manifest.json")
    return exe


def execute(data_dir: Path, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run([_rscript(), str(REF), str(data_dir), str(output_dir), TASK_ID], check=True)
    output_path = output_dir / GOLD_FILE
    checksum = hashlib.sha256(output_path.read_bytes()).hexdigest()
    return {"task_id": TASK_ID, "output_path": str(output_path), "sha256": checksum}


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[3]
    result = execute(ROOT / "data" / "eSubmission-Benchmark" / "05_adam" / "datasets",
                     ROOT / "experiments" / "gold" / "outputs")
    print(json.dumps(result, indent=2))
