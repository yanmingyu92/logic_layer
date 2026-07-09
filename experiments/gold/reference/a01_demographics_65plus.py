"""
A01: Demographics for Patients Aged >= 65 - Reference Execution
Inherits T01 logic with AGE >= 65 filter.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import pandas as pd


def execute(data_dir: Path, output_dir: Path) -> dict:
    df = pd.read_sas(str(data_dir / "adsl.xpt"), encoding="utf-8")
    df = df[(df["ITTFL"] == "Y") & (df["AGE"] >= 65)].copy()
    
    results = {"by_treatment": {}}
    for trt in ["Placebo", "Xanomeline Low Dose", "Xanomeline High Dose"]:
        trt_df = df[df["TRT01P"] == trt]
        n = len(trt_df)
        results["by_treatment"][trt] = {
            "n": n,
            "age_mean": round(trt_df["AGE"].mean(), 2),
            "age_min": round(trt_df["AGE"].min(), 2),
            "age_max": round(trt_df["AGE"].max(), 2),
        }
    
    output_path = output_dir / "A01_demographics_65plus_gold.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n")
    checksum = hashlib.sha256(output_path.read_bytes()).hexdigest()
    return {"task_id": "A01", "output_path": str(output_path), "sha256": checksum}

if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[3]
    result = execute(ROOT / "data" / "eSubmission-Benchmark" / "05_adam" / "datasets",
                     ROOT / "experiments" / "gold" / "outputs")
    print(json.dumps(result, indent=2))
