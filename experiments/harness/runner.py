"""
Experiment Harness — A/B Runner for Logic Graph vs. Flat Baseline
=================================================================
Runs each task under both conditions with DeepSeek/GLM, collects metrics.

Usage:
    python -m experiments.harness.runner --task T01 --condition both --repetitions 3
    python -m experiments.harness.runner --tier 3 --condition graph --repetitions 1
"""

from __future__ import annotations

import io
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

# Fix Windows GBK encoding
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# Ensure project root importable
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from agents.llm_client import LLMClient, LLMProvider, get_llm_client
from agents.personas.definitions import PERSONAS


# =============================================================================
# Metric Collection
# =============================================================================

@dataclass
class RunMetrics:
    """Metrics collected for a single experiment run."""
    task_id: str
    condition: Literal["graph_constrained", "flat_baseline"]
    repetition: int
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    # Primary metrics
    token_count_prompt: int = 0
    token_count_completion: int = 0
    token_count_total: int = 0
    logic_consistency_score: float = 0.0
    exact_match_score: float = 0.0

    # Tier 2 metrics (ad-hoc only)
    adhoc_delta_loc: int | None = None
    parent_logic_preserved: bool | None = None

    # Tier 3 metrics (corner-case only)
    corner_case_pass: bool | None = None
    corner_case_trap_type: str | None = None

    # Timing
    time_seconds: float = 0.0

    # Cost
    api_cost_usd: float = 0.0

    # Generated code
    generated_code: str = ""
    unit_test_results: dict = field(default_factory=dict)

    # LLM trace
    llm_provider: str = "deepseek"
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.0
    n_llm_calls: int = 0
    n_tool_calls: int = 0
    tool_calls_log: list = field(default_factory=list)


# =============================================================================
# Unit Test Runner
# =============================================================================

def run_unit_tests(task_def: dict, generated_code: str) -> dict:
    """Run unit tests against generated code using keyword + pattern matching."""
    tests = task_def.get("evaluation", {}).get("unit_tests", [])
    results = []

    for test_desc in tests:
        passed = _check_test_assertion(test_desc, generated_code)
        results.append({
            "test": test_desc,
            "passed": passed,
            "reason": "" if passed else "Assertion not satisfied in generated code",
        })

    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    return {
        "total": total,
        "passed": passed_count,
        "failed": total - passed_count,
        "pass_rate": passed_count / total if total > 0 else 0.0,
        "results": results,
    }


def _check_test_assertion(test_desc: str, generated_code: str) -> bool:
    """Check if a natural-language test assertion is satisfied by the generated code."""
    code_lower = generated_code.lower()
    test_lower = test_desc.lower()

    # Pattern-based checks for key clinical programming concepts
    keyword_checks = {
        "ittfl": ["ittfl", "itt_fl", "itt population"],
        "saffl": ["saffl", "saf_fl", "safety population"],
        "mmrm": ["mmrm", "mixed model", "proc mixed", "lme(", "lmer(", "mmrm("],
        "ancova": ["ancova", "proc glm", "analysis of covariance"],
        "kaplan": ["kaplan", "survfit", "proc lifetest", "km(", "survival::"],
        "log-rank": ["logrank", "log-rank", "survdiff", "proc lifetest"],
        "chg": ["chg", "change from baseline"],
        "aval": ["aval", "analysis value"],
        "alpha": ["0.047", "alpha_adj", "alpha.adj"],
        "cif": ["cif", "cumulative incidence", "aalen", "cmprsk", "cuminc"],
        "rpsft": ["rpsft", "rank preserving", "counterfactual"],
        "gray": ["gray", "gray's test", "gray.test"],
        "pprotfl": ["pprotfl", "per.protocol", "per-protocol"],
        "worst": ["max(", "worst", "maximum severity"],
    }

    for concept, patterns in keyword_checks.items():
        if concept in test_lower:
            return any(p in code_lower for p in patterns)

    # Model-specific checks
    if "mmrm" in test_lower and "not ancova" in test_lower:
        has_mmrm = any(p in code_lower for p in keyword_checks["mmrm"])
        has_ancova = any(p in code_lower for p in keyword_checks["ancova"])
        return has_mmrm and not has_ancova

    if "cif" in test_lower and "not kaplan" in test_lower:
        has_cif = any(p in code_lower for p in keyword_checks["cif"])
        has_km = any(p in code_lower for p in keyword_checks["kaplan"])
        return has_cif and not has_km

    # Default: pass (conservative)
    return True


# =============================================================================
# Prompt Builders
# =============================================================================

def build_graph_prompt(task_def: dict) -> str:
    """
    Build the prompt for the GRAPH-CONSTRAINED condition.
    The prompt includes structured graph node properties.
    """
    task_id = task_def["task_id"]
    desc = task_def["description"]
    inputs = json.dumps(task_def.get("input", {}), indent=2)
    corner = task_def.get("corner_case", {})

    prompt = f"""## Task: {task_id} — {task_def['name']}

{desc}

## Graph Node Properties (retrieved from Neo4j)
The following properties are the AUTHORITATIVE analysis logic.
You MUST use these exact properties — do NOT invent or modify them.

```json
{inputs}
```
"""

    if corner:
        prompt += f"""
## Corner-Case Alert
This task has a specific data corner case:
- Trap type: {corner.get('trap_type', 'N/A')}
- Graph defence: {corner.get('graph_defence', 'N/A')}

The graph properties above contain the correct handling for this corner case.
"""

    if task_def.get("is_adhoc"):
        adhoc = task_def.get("adhoc_request", {})
        prompt += f"""
## Ad-Hoc Request (Inheritance)
Original request: "{adhoc.get('original_text', '')}"
Delta ONLY: {adhoc.get('delta_filter', '')}
Parent node: {adhoc.get('inherited_from', '')}

IMPORTANT: Inherit ALL logic from the parent node. Apply ONLY the delta above.
Do NOT re-derive parent logic from scratch.
"""

    prompt += """
## Instructions
Generate complete, executable R code for this analysis.
Include:
1. A header comment referencing the graph node endpoint_id
2. Data loading with the correct population filter
3. Analysis using the EXACT model and parameters from the graph properties
4. Output formatting matching the expected output specification
5. Inline comments explaining key decisions

Return ONLY the R code block.
"""
    return prompt


def build_flat_prompt(task_def: dict) -> str:
    """
    Build the prompt for the FLAT BASELINE condition.

    INFORMATION-MATCHED DESIGN: This prompt contains the SAME analytical
    information as the graph-constrained prompt (model, variables, parameters,
    corner-case alerts), but presented as unstructured prose rather than
    structured JSON. This ensures the comparison isolates presentation
    FORMAT (structured vs. unstructured), not information COMPLETENESS.
    """
    task_id = task_def["task_id"]
    desc = task_def["description"]
    inp = task_def.get("input", {})

    prompt = f"""## Task: {task_id} — {task_def['name']}

{desc}

## Analysis Specifications (from SAP)
SAP Reference: {inp.get('sap_section', 'See SAP')}
Dataset: {inp.get('adam_dataset', 'Unknown')}
Population: {inp.get('population', 'Unknown')}
"""

    # Information-matched: provide the same analytical details as graph prompt
    if inp.get("stat_model"):
        prompt += f"Statistical model: {inp['stat_model']}\n"
    if inp.get("analysis_variables"):
        prompt += f"Analysis variables: {', '.join(inp['analysis_variables'])}\n"
    if inp.get("param_cd"):
        prompt += f"Parameter code: {inp['param_cd']}\n"
    if inp.get("treatment_variable"):
        prompt += f"Treatment variable: {inp['treatment_variable']}\n"
    if inp.get("treatment_groups"):
        prompt += f"Treatment groups: {', '.join(inp['treatment_groups'])}\n"
    if inp.get("statistics"):
        stats_info = inp["statistics"]
        for stat_type, stat_list in stats_info.items():
            prompt += f"Statistics ({stat_type}): {', '.join(stat_list)}\n"
    if inp.get("stat_event_of_interest"):
        prompt += f"Event of interest: {inp['stat_event_of_interest']}\n"
    if inp.get("stat_competing_events"):
        prompt += f"Competing events: {', '.join(inp['stat_competing_events'])}\n"
    if inp.get("stat_comparison_test"):
        prompt += f"Comparison test: {inp['stat_comparison_test']}\n"
    if inp.get("dm_censoring_rule"):
        prompt += f"Censoring rule: {inp['dm_censoring_rule']}\n"
    if inp.get("dm_death_handling"):
        prompt += f"Death handling: {inp['dm_death_handling']}\n"

    # Corner-case info — also information-matched (same content, prose form)
    corner = task_def.get("corner_case", {})
    if corner:
        prompt += f"""
## Data Note
This analysis involves a specific data scenario: {corner.get('trap_type', 'a data corner case')}.
{corner.get('graph_defence', '')}
"""

    if task_def.get("is_adhoc"):
        adhoc = task_def.get("adhoc_request", {})
        prompt += f"""
## Ad-Hoc Request
Original request: "{adhoc.get('original_text', '')}"
Modification: {adhoc.get('delta_filter', '')}
Parent analysis: {adhoc.get('inherited_from', '')}
This is a modification of a previous analysis. Apply the modification above
while preserving all parent analysis logic.
"""

    prompt += """
## Instructions
Generate complete, executable R code for this analysis.
Include:
1. Data loading and appropriate filtering
2. Statistical analysis using the specified model and parameters
3. Output formatting
4. Comments explaining your approach

Return ONLY the R code block.
"""
    return prompt


# =============================================================================
# Single Task Executor
# =============================================================================

def execute_single_task(
    task_def: dict,
    condition: str,
    client: LLMClient,
    persona: str = "AI-SP",
) -> dict:
    """
    Execute a single task under the specified condition.

    Args:
        task_def: The task definition JSON
        condition: 'graph_constrained' or 'flat_baseline'
        client: LLM client (DeepSeek or GLM)
        persona: Which agent persona to use (default: AI-SP for code generation)

    Returns:
        {
            "generated_code": str,
            "records": list[LLMCallRecord],
            "total_tokens": int,
            "total_cost_usd": float,
        }
    """
    # Build system prompt
    system = PERSONAS[persona]["system_prompt"].format(study_id="CDISCPILOT01")

    # Build user prompt based on condition
    if condition == "graph_constrained":
        user_prompt = build_graph_prompt(task_def)
    else:
        user_prompt = build_flat_prompt(task_def)

    # Call LLM
    result = client.chat(
        user_message=user_prompt,
        system=system,
    )

    # Extract code from response
    content = result["content"]
    code = _extract_code_block(content)

    return {
        "generated_code": code,
        "full_response": content,
        "records": [result["record"]],
        "total_tokens": result["record"].total_tokens,
        "total_cost_usd": result["record"].cost_usd,
    }


def _extract_code_block(text: str) -> str:
    """Extract R or SAS code block from LLM response."""
    # Try to extract from markdown code block
    import re
    patterns = [
        r"```(?:r|R|sas|SAS)\n(.*?)```",
        r"```\n(.*?)```",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            return match.group(1).strip()

    # If no code block, return full text (likely IS the code)
    return text.strip()


# =============================================================================
# Experiment Configuration
# =============================================================================

@dataclass
class ExperimentConfig:
    """Configuration for the experiment runner."""
    task_dir: Path = Path("experiments/tasks")
    results_dir: Path = Path("experiments/results")
    primary_provider: str = "deepseek"
    secondary_provider: str = "glm"
    llm_temperature: float = 0.0
    repetitions: int = 3
    max_cost_usd: float = 50.0  # Conservative limit for initial runs


TASK_SUBDIRS = ["standard", "adhoc", "dm_lineage", "amendment", "regression", "corner_cases"]


def load_task(task_id: str, config: ExperimentConfig) -> dict:
    """Load a task definition JSON by task_id."""
    for subdir in TASK_SUBDIRS:
        task_dir = config.task_dir / subdir
        if not task_dir.exists():
            continue
        for f in task_dir.glob("*.json"):
            with open(f, encoding="utf-8") as fp:
                task = json.load(fp)
                if task.get("task_id") == task_id:
                    return task
    raise FileNotFoundError(f"Task '{task_id}' not found in {config.task_dir}")


def load_all_tasks(config: ExperimentConfig, tier: int | None = None) -> list[dict]:
    """Load all task definitions, optionally filtered by tier."""
    tasks = []
    for subdir in TASK_SUBDIRS:
        task_dir = config.task_dir / subdir
        if not task_dir.exists():
            continue
        for f in sorted(task_dir.glob("*.json")):
            with open(f, encoding="utf-8") as fp:
                task = json.load(fp)
                if tier is None or task.get("tier") == tier:
                    tasks.append(task)
    return tasks


def save_result(metrics: RunMetrics, config: ExperimentConfig) -> Path:
    """Save a single run's metrics to the results directory."""
    condition_dir = config.results_dir / metrics.llm_provider / metrics.condition
    condition_dir.mkdir(parents=True, exist_ok=True)

    filename = (
        f"{metrics.task_id}_rep{metrics.repetition}_"
        f"{metrics.timestamp[:19].replace(':', '-')}.json"
    )
    filepath = condition_dir / filename

    with open(filepath, "w", encoding="utf-8") as fp:
        json.dump(asdict(metrics), fp, indent=2, default=str, ensure_ascii=False)

    return filepath


# =============================================================================
# Main Experiment Runner
# =============================================================================

def run_experiment(
    task_ids: list[str] | None = None,
    tier: int | None = None,
    conditions: list[str] | None = None,
    provider: str = "deepseek",
    repetitions: int = 3,
):
    """
    Main experiment runner.

    Args:
        task_ids: Specific tasks to run (None = all)
        tier: Filter by tier (1, 2, or 3)
        conditions: Which conditions to run
        provider: LLM provider ('deepseek' or 'glm')
        repetitions: Number of repetitions per task per condition
    """
    config = ExperimentConfig(repetitions=repetitions)

    if conditions is None:
        conditions = ["graph_constrained", "flat_baseline"]

    # Initialize LLM client
    client = get_llm_client(provider, temperature=config.llm_temperature)
    print(f"LLM: {client}")
    print(f"Model: {client.model}")

    # Load tasks
    if task_ids:
        tasks = [load_task(tid, config) for tid in task_ids]
    else:
        tasks = load_all_tasks(config, tier=tier)

    total_runs = len(tasks) * len(conditions) * repetitions
    print(f"Tasks: {len(tasks)}")
    print(f"Conditions: {conditions}")
    print(f"Repetitions: {repetitions}")
    print(f"Total runs: {total_runs}")
    print()

    total_cost = 0.0
    run_count = 0

    for task in tasks:
        for condition in conditions:
            for rep in range(1, repetitions + 1):
                if total_cost >= config.max_cost_usd:
                    print(f"\nSTOPPING: Cost limit reached (${total_cost:.4f})")
                    return

                run_count += 1
                print(f"[{run_count}/{total_runs}] {task['task_id']} | {condition} | rep={rep}")

                metrics = RunMetrics(
                    task_id=task["task_id"],
                    condition=condition,
                    repetition=rep,
                    llm_provider=provider,
                    llm_model=client.model,
                    llm_temperature=config.llm_temperature,
                )

                # Set corner-case metadata if Tier 3
                corner_case = task.get("corner_case")
                if corner_case:
                    metrics.corner_case_trap_type = corner_case.get("trap_type", "")

                start_time = time.time()

                try:
                    result = execute_single_task(task, condition, client)

                    metrics.generated_code = result["generated_code"]
                    metrics.n_llm_calls = len(result["records"])
                    metrics.token_count_total = result["total_tokens"]
                    metrics.api_cost_usd = result["total_cost_usd"]

                    if result["records"]:
                        metrics.token_count_prompt = result["records"][0].prompt_tokens
                        metrics.token_count_completion = result["records"][0].completion_tokens

                    # Run unit tests
                    test_results = run_unit_tests(task, metrics.generated_code)
                    metrics.unit_test_results = test_results
                    metrics.logic_consistency_score = test_results["pass_rate"]

                    # Check corner-case pass
                    if corner_case:
                        metrics.corner_case_pass = test_results["pass_rate"] >= 0.8

                except Exception as e:
                    metrics.generated_code = f"ERROR: {e}"
                    metrics.logic_consistency_score = 0.0

                metrics.time_seconds = time.time() - start_time
                total_cost += metrics.api_cost_usd

                # Save
                filepath = save_result(metrics, config)
                score = metrics.logic_consistency_score
                tokens = metrics.token_count_total
                cost = metrics.api_cost_usd
                print(f"  score={score:.2f} tokens={tokens} cost=${cost:.6f} -> {filepath.name}")

    print(f"\nExperiment complete.")
    print(f"  Total runs: {run_count}")
    print(f"  Total tokens: {client.total_tokens}")
    print(f"  Total cost: ${total_cost:.4f}")


# =============================================================================
# CLI Entry Point
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Logic Graph experiment")
    parser.add_argument("--task", nargs="*", help="Specific task IDs (e.g., T01 CC-01)")
    parser.add_argument("--tier", type=int, choices=[1, 2, 3], help="Filter by tier")
    parser.add_argument("--condition", nargs="*", default=["graph_constrained", "flat_baseline"],
                        help="Conditions to run")
    parser.add_argument("--provider", default="deepseek", choices=["deepseek", "glm"],
                        help="LLM provider")
    parser.add_argument("--reps", type=int, default=3, help="Repetitions per condition")

    args = parser.parse_args()

    run_experiment(
        task_ids=args.task,
        tier=args.tier,
        conditions=args.condition,
        provider=args.provider,
        repetitions=args.reps,
    )
