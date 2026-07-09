"""
Main harness to run all reference executions for T01-T06, A01-A06.
Generates gold outputs with SHA-256 checksums.
"""
from __future__ import annotations
import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "eSubmission-Benchmark" / "05_adam" / "datasets"
OUTPUT_DIR = ROOT / "experiments" / "gold" / "outputs"
REFERENCE_DIR = ROOT / "experiments" / "gold" / "reference"

# Tasks to execute
TASKS = [
    ("t01_demographics", "T01"),
    ("t02_primary_efficacy", "T02"),
    ("t03_ae_summary", "T03"),
    ("t04_disposition", "T04"),
    ("t05_conmeds", "T05"),
    ("t06_lab_shift", "T06"),
    ("a01_demographics_65plus", "A01"),
    ("a02_primary_female", "A02"),
    ("a03_ae_serious_only", "A03"),
    ("a04_subgroup_region", "A04"),
    ("a05_efficacy_completers", "A05"),
    ("a06_demographics_highdose", "A06"),
]


def load_and_execute(module_name: str, task_id: str) -> dict[str, Any]:
    """Dynamically load and execute a reference script."""
    module_path = REFERENCE_DIR / f"{module_name}.py"
    
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        return {"task_id": task_id, "error": f"Could not load module {module_name}"}
    
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    
    try:
        spec.loader.exec_module(module)
        result = module.execute(DATA_DIR, OUTPUT_DIR)
        return result
    except Exception as e:
        return {"task_id": task_id, "error": str(e)}


def main() -> None:
    """Run all reference executions."""
    print("=" * 60)
    print("LogicGraph-HL Reference Execution Harness")
    print("=" * 60)
    print(f"Data directory: {DATA_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print()
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    results = []
    checksums = {}
    
    for module_name, task_id in TASKS:
        print(f"Executing {task_id} ({module_name})...")
        result = load_and_execute(module_name, task_id)
        
        if "error" in result:
            print(f"  ERROR: {result['error']}")
        else:
            print(f"  Output: {result.get('output_path', 'N/A')}")
            print(f"  SHA-256: {result.get('sha256', 'N/A')}")
            checksums[task_id] = result.get('sha256', '')
        
        results.append(result)
        print()
    
    # Write manifest
    manifest = {
        "execution_timestamp": datetime.now(timezone.utc).isoformat(),
        "data_source": "eSubmission-Benchmark CDISC Pilot01-derived regulatory-submission benchmark package",
        "reference_scripts": str(REFERENCE_DIR.relative_to(ROOT)).replace("\\", "/"),
        "outputs": checksums,
        "summary": {
            "total_tasks": len(TASKS),
            "successful": sum(1 for r in results if "error" not in r),
            "failed": sum(1 for r in results if "error" in r),
        },
    }
    
    manifest_path = OUTPUT_DIR / "gold_output_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    
    print("=" * 60)
    print(f"Manifest written to: {manifest_path}")
    print(f"Successful: {manifest['summary']['successful']}/{manifest['summary']['total_tasks']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
