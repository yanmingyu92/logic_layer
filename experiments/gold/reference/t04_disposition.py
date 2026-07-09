"""
T04: Subject Disposition Table - Reference Execution
Uses DCDECOD for discontinuation reason.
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

def compute_disposition(adsl: pd.DataFrame) -> dict[str, Any]:
    df = adsl.copy()
    treatments = ["Placebo", "Xanomeline Low Dose", "Xanomeline High Dose"]
    
    results = {"by_treatment": {}}
    
    for trt in treatments:
        trt_df = df[df["TRT01P"] == trt]
        total = len(trt_df)
        
        completed = len(trt_df[trt_df["EOSSTT"] == "COMPLETED"])
        discontinued = len(trt_df[trt_df["DISCONFL"] == "Y"])
        
        # Discontinuation reasons - use DCDECOD
        discon_df = trt_df[trt_df["DISCONFL"] == "Y"]
        dcdecod_counts = discon_df["DCDECOD"].value_counts()
        
        reasons = {}
        for reason, count in dcdecod_counts.items():
            r = str(reason) if pd.notna(reason) else "NOT SPECIFIED"
            reasons[r] = {
                "n": int(count),
                "pct": round(count / total * 100, 1) if total > 0 else 0,
            }
        
        results["by_treatment"][trt] = {
            "total": total,
            "completed": {"n": completed, "pct": round(completed / total * 100, 1) if total > 0 else 0},
            "discontinued": {"n": discontinued, "pct": round(discontinued / total * 100, 1) if total > 0 else 0},
            "reasons": reasons,
        }
    
    return results

def execute(data_dir: Path, output_dir: Path) -> dict[str, Any]:
    adsl = load_adsl(data_dir)
    results = compute_disposition(adsl)
    output_path = output_dir / "T04_disposition_gold.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    checksum = hashlib.sha256(output_path.read_bytes()).hexdigest()
    return {"task_id": "T04", "output_path": str(output_path), "sha256": checksum}

if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[3]
    result = execute(ROOT / "data" / "eSubmission-Benchmark" / "05_adam" / "datasets",
                     ROOT / "experiments" / "gold" / "outputs")
    print(json.dumps(result, indent=2))
