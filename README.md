# Logic Layer: Graph-Constrained, Verifier-Guided Clinical Statistical Programming

Reproducibility materials for the study:

> **Graph-Constrained, Verifier-Guided Multi-Agent Workflows Reduce Logic
> Hallucination in LLM-Generated Clinical Statistical Code: A Controlled
> Experiment with Executable Validation.**

This repository contains the synthetic task/gold contracts, the deterministic
scoring harness, the mechanism-ablation rig, the analysis code, the executed
experiment results, and the blinded human-review artifacts needed to reproduce
the results reported in the manuscript. Evaluation is **judge-free**: executable
tasks are scored by running generated R against reference gold, and governance
tasks by a deterministic structured evaluator.

## Repository layout

```
agents/                      Two-condition workflow implementation
  orchestrator/              LangGraph orchestration (C1 static; C4-lite verifier-guided)
  personas/                  Role definitions (statistician / DM / programmer)
  tools/graph_mcp/           Logic-graph store and versioned overlay
experiments/
  harness/                   Deterministic evaluator, repair loop, golden traces
    validation.py            Deterministic assertion evaluator (executable + governance)
    logicgraph_hl.py         Nine-configuration mechanism-ablation rig
  analysis/                  Statistics and table/figure generation
    ablation_report.py       Powered minus-one ablation report
  tasks/                     Frozen task contracts (30 pilot + 20 harder-stratum)
  gold/                      Reference gold executions
  results/                   Executed generations and per-run scores
  analysis_output/           Computed statistics backing the reported numbers
data/
  synthetic_corner_cases/    Study-specific synthetic augmentations
human_review/                Blinded expert re-scoring (kappa agreement)
  blinded_scores.csv         Per-artifact blinded scores (labels withheld)
  compute_agreement.py       Reproduces Cohen's kappa and overall agreement
reproducibility/
  artifact_manifest.json     SHA-256 checksums of the frozen contracts
```

## Reproducing the key results

Requirements: Python 3.11+ and R 4.6.0 (for executable scoring). Install the
Python dependencies from `pyproject.toml`.

```bash
# Blinded human-agreement (Cohen's kappa, overall agreement)
python human_review/compute_agreement.py

# Powered mechanism ablation report (DeepSeek)
python experiments/analysis/ablation_report.py
```

Scoring is a pure function of each artifact and its frozen contract, so results
are deterministic and independent of any judge model.

## Data provenance and license

The task suite is derived from the publicly available CDISC Pilot 01
(Alzheimer's disease) resources and the derived eSubmission-Benchmark and
ClinProg-Bench materials, used under their original open license terms. Only
**synthetic** data are included; no real patient data are present. Benchmark-derived
materials retain their upstream attribution; study-specific augmentations are
identified as derivative synthetic tasks. The full third-party benchmark is not
re-hosted here — see the eSubmission-Benchmark and ClinProg-Bench projects.

The code in this repository is released under the MIT License (see `LICENSE`).

## Citation

If you use these materials, please cite the manuscript (DIGITAL HEALTH,
manuscript DHJ-26-1673).
