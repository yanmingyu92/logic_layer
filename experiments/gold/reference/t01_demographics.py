"""
T01: Demographics Summary Table - Reference Execution
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any
import pandas as pd

def load_adsl(data_dir: Path) -> pd.DataFrame:
    df = pd.read_sas(str(data_dir / "adsl.xpt"), encoding="utf-8")
    return df

def compute_demographics(adsl: pd.DataFrame) -> dict[str, Any]:
    df = adsl[adsl["ITTFL"] == "Y"].copy()
    treatments = ["Placebo", "Xanomeline Low Dose", "Xanomeline High Dose"]
    results = {"by_treatment": {}}
    
    for trt in treatments:
        trt_df = df[df["TRT01P"] == trt]
        n = len(trt_df)
        if n == 0:
            results["by_treatment"][trt] = {"n": 0, "age": {}, "sex": {}}
            continue
            
        results["by_treatment"][trt] = {
            "n": n,
            "age": {
                "n": n, "mean": round(trt_df["AGE"].mean(), 2),
                "sd": round(trt_df["AGE"].std(), 2) if n > 1 else 0,
                "median": round(trt_df["AGE"].median(), 2),
                "min": round(trt_df["AGE"].min(), 2), "max": round(trt_df["AGE"].max(), 2),
            },
            "sex": {cat: {"n": int(trt_df["SEX"].value_counts().get(cat, 0)),
                         "pct": round(trt_df["SEX"].value_counts().get(cat, 0) / n * 100, 1) if n > 0 else 0}
                   for cat in ["F", "M"]},
        }
    return results

def execute(data_dir: Path, output_dir: Path) -> dict[str, Any]:
    adsl = load_adsl(data_dir)
    results = compute_demographics(adsl)
    output_path = output_dir / "T01_demographics_gold.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    checksum = hashlib.sha256(output_path.read_bytes()).hexdigest()
    return {"task_id": "T01", "output_path": str(output_path), "sha256": checksum}

if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[3]
    result = execute(ROOT / "data" / "eSubmission-Benchmark" / "05_adam" / "datasets",
                     ROOT / "experiments" / "gold" / "outputs")
    print(json.dumps(result, indent=2))
