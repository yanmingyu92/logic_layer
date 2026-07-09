"""
T06: Laboratory Shift Table - Reference Execution

Model-independent count aggregates over a proper per-subject baseline-to-worst-
post-baseline shift on the Safety population (replacing the prior logic that
double-counted a subject across multiple cells), delegated to the canonical R
reference ``t06_lab_shift.R`` so the committed gold is reproduced exactly. R is
the ground truth because the scored artifacts are R code. Reads ``adlbc.xpt``
from the ADaM datasets directory.
"""
from __future__ import annotations
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

TASK_ID = "T06"
GOLD_FILE = "T06_lab_shift_gold.json"
REF = Path(__file__).resolve().parent / "t06_lab_shift.R"


def _rscript() -> str:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from experiments.harness.validation import find_rscript
    exe = find_rscript()
    if not exe:
        raise RuntimeError("Rscript not available; see reproducibility/.../r_environment_manifest.json")
    return exe


def execute(data_dir: Path, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run([_rscript(), str(REF), str(data_dir), str(output_dir)], check=True)
    output_path = output_dir / GOLD_FILE
    checksum = hashlib.sha256(output_path.read_bytes()).hexdigest()
    return {"task_id": TASK_ID, "output_path": str(output_path), "sha256": checksum}


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[3]
    result = execute(ROOT / "data" / "eSubmission-Benchmark" / "05_adam" / "datasets",
                     ROOT / "experiments" / "gold" / "outputs")
    print(json.dumps(result, indent=2))
