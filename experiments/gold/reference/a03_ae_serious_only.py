"""
A03: AE Table for Serious AEs Only - Reference Execution
Inherits T03 logic with AESER = 'Y' filter.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import pandas as pd


def execute(data_dir: Path, output_dir: Path) -> dict:
    df = pd.read_sas(str(data_dir / "adae.xpt"), encoding="utf-8")
    df = df[(df["SAFFL"] == "Y") & (df["TRTEMFL"] == "Y") & (df["AESER"] == "Y")]
    
    results = {"by_treatment": {}}
    for trt in ["Placebo", "Xanomeline Low Dose", "Xanomeline High Dose"]:
        trt_df = df[df["TRTA"] == trt]
        n_subjects = trt_df["USUBJID"].nunique()
        
        events = []
        for (soc, pt), group in trt_df.groupby(["AEBODSYS", "AEDECOD"]):
            events.append({
                "soc": soc,
                "pt": pt,
                "n": group["USUBJID"].nunique(),
            })
        
        results["by_treatment"][trt] = {"n_sae_subjects": n_subjects, "events": events}
    
    output_path = output_dir / "A03_ae_serious_only_gold.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n")
    checksum = hashlib.sha256(output_path.read_bytes()).hexdigest()
    return {"task_id": "A03", "output_path": str(output_path), "sha256": checksum}

if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[3]
    result = execute(ROOT / "data" / "eSubmission-Benchmark" / "05_adam" / "datasets",
                     ROOT / "experiments" / "gold" / "outputs")
    print(json.dumps(result, indent=2))
