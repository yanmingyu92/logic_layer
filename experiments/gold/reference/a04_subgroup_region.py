"""
A04: Subgroup Analysis (primary efficacy by geographic grouping) - Reference Execution

Model-based subgroup MMRM (parent T02 model plus a TRTP*SITEGR1 interaction),
delegated to the canonical R reference ``a04_subgroup_region.R`` so the committed
gold is reproduced exactly. R is the ground truth because the scored artifacts are
R code. The region subgroup is operationalised as SITEGR1 (pooled investigative
sites) because ADADAS carries no REGION1/REGION/COUNTRY variable. Reads
``adadas.xpt`` from the ADaM datasets directory.
"""
from __future__ import annotations
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

TASK_ID = "A04"
GOLD_FILE = "A04_subgroup_region_gold.json"
REF = Path(__file__).resolve().parent / "a04_subgroup_region.R"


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
