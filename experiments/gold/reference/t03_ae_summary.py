"""
T03: Adverse Events Summary Table - Reference Execution
TEAEs by SOC and PT, by treatment group for Safety population.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any
import pandas as pd


def load_adae(data_dir: Path) -> pd.DataFrame:
    df = pd.read_sas(str(data_dir / "adae.xpt"), encoding="utf-8")
    return df

def compute_ae_summary(adae: pd.DataFrame) -> dict[str, Any]:
    df = adae[(adae["SAFFL"] == "Y") & (adae["TRTEMFL"] == "Y")].copy()
    
    treatments = ["Placebo", "Xanomeline Low Dose", "Xanomeline High Dose"]
    
    # Get safety N per treatment
    safety_n = df.groupby("TRTA")["USUBJID"].nunique().to_dict()
    
    # Count unique subjects per SOC/PT
    soc_pt_counts = df.groupby(["TRTA", "AEBODSYS", "AEDECOD"])["USUBJID"].nunique().reset_index()
    soc_pt_counts = soc_pt_counts.sort_values(["TRTA", "USUBJID"], ascending=[True, False])
    
    results = {"by_treatment": {}, "safety_n": safety_n}
    
    for trt in treatments:
        trt_data = soc_pt_counts[soc_pt_counts["TRTA"] == trt]
        n = safety_n.get(trt, 0)
        
        events = []
        for _, row in trt_data.iterrows():
            events.append({
                "soc": row["AEBODSYS"],
                "pt": row["AEDECOD"],
                "n": int(row["USUBJID"]),
                "pct": round(row["USUBJID"] / n * 100, 1) if n > 0 else 0,
            })
        
        results["by_treatment"][trt] = {"n": n, "events": events[:20]}  # Top 20
    
    return results

def execute(data_dir: Path, output_dir: Path) -> dict[str, Any]:
    adae = load_adae(data_dir)
    results = compute_ae_summary(adae)
    output_path = output_dir / "T03_ae_summary_gold.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    checksum = hashlib.sha256(output_path.read_bytes()).hexdigest()
    return {"task_id": "T03", "output_path": str(output_path), "sha256": checksum}

if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[3]
    result = execute(ROOT / "data" / "eSubmission-Benchmark" / "05_adam" / "datasets",
                     ROOT / "experiments" / "gold" / "outputs")
    print(json.dumps(result, indent=2))
