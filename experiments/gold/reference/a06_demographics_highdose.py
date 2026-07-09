"""
A06: Demographics for High-Dose Patients - Reference Execution
Inherits T01 logic with TRT01P = 'Xanomeline High Dose' filter.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import pandas as pd


def execute(data_dir: Path, output_dir: Path) -> dict:
    df = pd.read_sas(str(data_dir / "adsl.xpt"), encoding="utf-8")
    df = df[(df["ITTFL"] == "Y") & (df["TRT01P"] == "Xanomeline High Dose")]
    
    results = {
        "n": len(df),
        "age_mean": round(df["AGE"].mean(), 2),
        "age_sd": round(df["AGE"].std(), 2),
        "age_median": round(df["AGE"].median(), 2),
        "sex_f": int(df["SEX"].value_counts().get("F", 0)),
        "sex_m": int(df["SEX"].value_counts().get("M", 0)),
    }
    
    output_path = output_dir / "A06_demographics_highdose_gold.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n")
    checksum = hashlib.sha256(output_path.read_bytes()).hexdigest()
    return {"task_id": "A06", "output_path": str(output_path), "sha256": checksum}

if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[3]
    result = execute(ROOT / "data" / "eSubmission-Benchmark" / "05_adam" / "datasets",
                     ROOT / "experiments" / "gold" / "outputs")
    print(json.dumps(result, indent=2))
