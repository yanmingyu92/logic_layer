"""LogicGraph-HL: the full multi-agent C4 system + ablation harness.

This is the *real* C4 the thesis claims, as opposed to the consolidated single
call ``run_c4_lite`` in ``local_c4_calibration.py``. It runs three role agents as
separate stages that pass verdicts forward:

    AI-STAT  ->  AI-DM  ->  AI-SP  ->  (executable validation -> repair)

and persists a per-node **trial memory** that later runs recall.

Every mechanism is an independent on/off flag on :class:`C4Config`, so this one
module is simultaneously (a) the production system and (b) the mechanism-ablation
rig for the paper: a "minus-one" ablation is just ``C4Config.full().ablate(x=False)``.

The model is injected as a ``ModelFn`` (``(system, user) -> (content, tokens)``),
so the whole pipeline is unit-testable with a fake model and makes **no paid LLM
calls** in tests. The real adapter is :func:`llm_model_fn`.

Design notes
------------
* No frozen task/gold artifact is read for its rubric: the prompt content goes
  through :func:`build_task_summary`, which already strips assertions / gold.
* Scoring reuses the frozen :class:`DeterministicAssertionEvaluator` unchanged.
* The repair loop retains the best-scoring non-empty attempt (mirrors the
  documented ``experiments/harness/repair.py`` best-attempt semantics).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from agents.personas.definitions import PERSONAS
from agents.tools.graph_mcp.versioned_store import VersionedLogicGraph
from experiments.harness.golden_trace import GoldenTraceStore, summarize_regression
from experiments.harness.governance_eval import (
    GovernanceEvaluator,
    build_governance_contract,
)
from experiments.harness.validation import (
    DeterministicAssertionEvaluator,
    ValidationResult,
    build_result_contract,
)

# (system_prompt, user_message) -> (content, total_tokens)
ModelFn = Callable[[str, str], "tuple[str, int]"]

DEFAULT_STUDY_ID = "CDISCPILOT01"
PERFECT_SCORE = 0.999


# --------------------------------------------------------------------------- #
# configuration: one flag per mechanism (this is the ablation surface)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class C4Config:
    """Toggle each LogicGraph-HL mechanism independently.

    ``full()`` is the complete system; ``lite()`` reproduces the consolidated
    single-call shape; ``ablate(**kw)`` returns a copy with mechanisms removed.
    """

    name: str = "c4_full"
    # role decomposition
    stat: bool = True
    dm: bool = True
    # context mechanisms
    graph_context: bool = True
    impact_selection: bool = True
    trial_memory: bool = True
    # verification mechanisms
    executable_validation: bool = True
    repair_loop: bool = True
    max_repair_attempts: int = 3

    @classmethod
    def full(cls) -> "C4Config":
        return cls(name="c4_full")

    @classmethod
    def lite(cls) -> "C4Config":
        """Single consolidated SP-style call: no separate STAT/DM stages, no memory."""
        return cls(name="c4_lite", stat=False, dm=False, trial_memory=False)

    def ablate(self, *, name: str | None = None, **kw: Any) -> "C4Config":
        derived = replace(self, **kw)
        auto = name or ("c4_minus_" + "_".join(k for k, v in kw.items() if v is False))
        return replace(derived, name=auto)


def ablation_matrix() -> dict[str, C4Config]:
    """The minus-one ablation set plus the two anchors (full, lite)."""
    full = C4Config.full()
    grid = {
        "c4_full": full,
        "c4_lite": C4Config.lite(),
        "c4_no_stat": full.ablate(name="c4_no_stat", stat=False),
        "c4_no_dm": full.ablate(name="c4_no_dm", dm=False),
        "c4_no_graph": full.ablate(name="c4_no_graph", graph_context=False),
        "c4_no_impact": full.ablate(name="c4_no_impact", impact_selection=False),
        "c4_no_memory": full.ablate(name="c4_no_memory", trial_memory=False),
        "c4_no_repair": full.ablate(name="c4_no_repair", repair_loop=False),
        "c4_no_validation": full.ablate(
            name="c4_no_validation", executable_validation=False, repair_loop=False),
    }
    return grid


# --------------------------------------------------------------------------- #
# persistent trial memory (keyed by versioned-graph logical node id)
# --------------------------------------------------------------------------- #
@dataclass
class TrialMemory:
    """Per-node memory of prior attempts; injected into later runs and persisted.

    Storage is a flat JSON file ``{node_id: [entry, ...]}``. ``recall`` returns the
    most recent entries for a node so the agents can avoid repeating past failures.
    """

    path: Path | None = None
    recall_k: int = 3
    store: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path | None, recall_k: int = 3) -> "TrialMemory":
        mem = cls(path=Path(path) if path else None, recall_k=recall_k)
        if mem.path and mem.path.exists():
            mem.store = json.loads(mem.path.read_text(encoding="utf-8"))
        return mem

    def recall(self, node_id: str) -> list[dict[str, Any]]:
        return self.store.get(node_id, [])[-self.recall_k:]

    def record(self, node_id: str, task_id: str, score: float, passed: int,
               total: int, artifact: str, stamp: str | None = None) -> None:
        entry = {
            "task_id": task_id,
            "score": round(float(score), 4),
            "passed": passed,
            "total": total,
            "artifact_sha256": hashlib.sha256(artifact.encode("utf-8")).hexdigest()[:16],
            "lesson": _lesson(score, passed, total),
            "stamp": stamp,
        }
        self.store.setdefault(node_id, []).append(entry)

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.store, indent=2, ensure_ascii=False) + "\n",
                                 encoding="utf-8")


def _lesson(score: float, passed: int, total: int) -> str:
    if score >= PERFECT_SCORE:
        return "prior attempt fully satisfied the contract; reuse its approach"
    if total and passed:
        return f"prior attempt satisfied {passed}/{total} checks; tighten the failing logic"
    return "prior attempt failed the contract; re-derive from the data, do not guess"


# --------------------------------------------------------------------------- #
# result container
# --------------------------------------------------------------------------- #
@dataclass
class StageOutput:
    role: str
    content: str
    tokens: int


@dataclass
class C4Result:
    task_id: str
    condition: str
    artifact: str
    score: float
    passed: int
    total: int
    tokens: int
    elapsed_sec: float
    stages: list[StageOutput]
    repair_attempts: int
    impacted_nodes: list[str]
    memory_recalled: int
    checks: list[dict[str, Any]]

    @property
    def stage_roles(self) -> list[str]:
        return [s.role for s in self.stages]


# --------------------------------------------------------------------------- #
# context builders (graph / impact / memory)
# --------------------------------------------------------------------------- #
def build_task_summary(task: dict[str, Any]) -> dict[str, Any]:
    """Analytical inputs shared with every agent; never the rubric or gold."""
    return {
        "task_id": task.get("task_id"),
        "name": task.get("name"),
        "category": task.get("category"),
        "tier_label": task.get("tier_label"),
        "family": task.get("family"),
        "description": task.get("description"),
        # NOTE: graph_node is intentionally NOT shared here. It is injected only via
        # graph_context() so the graph mechanism is isolable in ablations (otherwise
        # the affected_nodes check leaks through the task summary into every condition).
        "parent_task": task.get("parent_task"),
        "is_adhoc": task.get("is_adhoc"),
        "input": task.get("input", {}),
    }


def graph_context(task: dict[str, Any], graph: VersionedLogicGraph | None,
                  enabled: bool) -> dict[str, Any]:
    if not enabled or graph is None:
        return {}
    node = graph.get_latest(graph.resolve_id(task["task_id"]))
    if node is None:
        return {}
    return {
        "node_id": node.logical_id,
        "version": node.version,
        "status": node.status,
        "risk_level": node.risk_level,
        "approval_state": node.approval_state,
        "superseded_by": node.superseded_by,
        "downstream_impact": graph.downstream_impact(task["task_id"]),
    }


def impact_context(task: dict[str, Any], graph: VersionedLogicGraph | None,
                   golden_store: GoldenTraceStore | None, enabled: bool) -> tuple[dict, list[str]]:
    if not enabled or graph is None or golden_store is None:
        return {}, []
    regression = golden_store.selective_regression(graph, task["task_id"])
    summary = summarize_regression(regression)
    return summary, list(regression.impacted_nodes)


def _block(label: str, payload: Any) -> str:
    if not payload:
        return ""
    return f"\n{label}:\n{json.dumps(payload, indent=2, ensure_ascii=False)}\n"


def _memory_block(memory: list[dict[str, Any]]) -> str:
    if not memory:
        return ""
    return _block("Trial memory for this graph node (most recent attempts)", memory)


# --------------------------------------------------------------------------- #
# stage prompt builders
# --------------------------------------------------------------------------- #
def _system(role: str, study_id: str) -> str:
    return PERSONAS[role]["system_prompt"].format(study_id=study_id)


def stat_user(summary: dict, gctx: dict, ictx: dict, memory: list[dict]) -> str:
    return (
        "Validate the statistical and population logic for this analysis request. "
        "Return VERDICT / EVIDENCE / RECOMMENDATION as specified.\n"
        + _block("Task", summary)
        + _block("Versioned graph node (STAT lens context)", gctx)
        + _block("Selective regression / impact", ictx)
        + _memory_block(memory)
    )


def dm_user(summary: dict, gctx: dict, stat_verdict: str, memory: list[dict]) -> str:
    return (
        "Validate the data lineage, variable existence, source domains, visits, and "
        "population flags for this request. Flag any missing/undefined variable or "
        "wrong source domain. Return DATA STATUS / LINEAGE / FLAGS.\n"
        + _block("Task", summary)
        + _block("Versioned graph node (DM lens context)", gctx)
        + _block("AI-STAT recommendation", stat_verdict or "(STAT stage disabled)")
        + _memory_block(memory)
    )


def sp_user(task: dict, summary: dict, stat_verdict: str, dm_verdict: str,
            gctx: dict, ictx: dict, memory: list[dict]) -> str:
    contract = build_result_contract(task)
    if contract:
        deliverable = contract
    elif task.get("governance"):
        deliverable = build_governance_contract(task)
    else:
        deliverable = (
            "Deliverable: produce the final governance determination as text. "
            "Incorporate the AI-STAT verdict and AI-DM flags, name the affected/"
            "downstream graph nodes, preserve superseded versions and unaffected "
            "golden traces, and block any unsafe drift."
        )
    return (
        "Implement exactly what AI-STAT validated and AI-DM confirmed. Do not invent "
        "logic or change the model/population/variable.\n"
        + _block("Task", summary)
        + _block("AI-STAT recommendation", stat_verdict or "(STAT stage disabled)")
        + _block("AI-DM data findings", dm_verdict or "(DM stage disabled)")
        + _block("Versioned graph node", gctx)
        + _block("Selective regression / impact", ictx)
        + _memory_block(memory)
        + "\n" + deliverable + "\n"
    )


# --------------------------------------------------------------------------- #
# repair (best-attempt-retaining; mirrors experiments/harness/repair.py)
# --------------------------------------------------------------------------- #
def _repair_user(task: dict, artifact: str, validation: ValidationResult) -> str:
    failed = [f"- {c.assertion_id}: "
              f"{c.reason if c.reason.lower().startswith(('execution', 'no ', 'missing')) else 'contract not satisfied'}"
              for c in validation.checks if not c.passed]
    contract = build_result_contract(task) or "Return the corrected governance determination."
    return (
        "Your previous output did not satisfy the contract. Fix it. Compute every "
        "required quantity from the data; do not hard-code results.\n\n"
        "Failed checks (identifiers + runtime diagnostics only):\n"
        + "\n".join(failed)
        + "\n\nTask:\n" + json.dumps(build_task_summary(task), ensure_ascii=False)[:3000]
        + "\n\n" + contract
        + "\n\nPrevious output:\n" + artifact[:4000]
        + "\n\nReturn the complete corrected output only."
    )


# --------------------------------------------------------------------------- #
# the system
# --------------------------------------------------------------------------- #
def run_c4(
    task: dict[str, Any],
    model_fn: ModelFn,
    config: C4Config = None,  # type: ignore[assignment]
    *,
    graph: VersionedLogicGraph | None = None,
    golden_store: GoldenTraceStore | None = None,
    evaluator: DeterministicAssertionEvaluator | None = None,
    trial_memory: TrialMemory | None = None,
    stamp: str | None = None,
) -> C4Result:
    """Run the full (or ablated) LogicGraph-HL C4 system on one task."""
    config = config or C4Config.full()
    if evaluator is None:
        evaluator = GovernanceEvaluator() if task.get("governance") else DeterministicAssertionEvaluator()
    study_id = str(task.get("input", {}).get("study_id") or DEFAULT_STUDY_ID)
    summary = build_task_summary(task)
    start = time.time()

    gctx = graph_context(task, graph, config.graph_context)
    ictx, impacted = impact_context(task, graph, golden_store, config.impact_selection)
    node_id = gctx.get("node_id") or (graph.resolve_id(task["task_id"]) if graph else task["task_id"])
    memory = trial_memory.recall(node_id) if (config.trial_memory and trial_memory) else []

    stages: list[StageOutput] = []
    tokens = 0

    stat_verdict = ""
    if config.stat:
        content, tk = model_fn(_system("AI-STAT", study_id), stat_user(summary, gctx, ictx, memory))
        stat_verdict, tokens = content, tokens + tk
        stages.append(StageOutput("AI-STAT", content, tk))

    dm_verdict = ""
    if config.dm:
        content, tk = model_fn(_system("AI-DM", study_id), dm_user(summary, gctx, stat_verdict, memory))
        dm_verdict, tokens = content, tokens + tk
        stages.append(StageOutput("AI-DM", content, tk))

    # AI-SP always runs: it produces the scored artifact.
    sp_sys = _system("AI-SP", study_id)
    content, tk = model_fn(sp_sys, sp_user(task, summary, stat_verdict, dm_verdict, gctx, ictx, memory))
    artifact, tokens = content, tokens + tk
    stages.append(StageOutput("AI-SP", content, tk))

    # executable validation (+ optional repair)
    repair_attempts = 0
    if config.executable_validation:
        validation = evaluator.evaluate(task, artifact)
        best = (validation.score, artifact, validation)
        if config.repair_loop:
            while best[0] < PERFECT_SCORE and repair_attempts < config.max_repair_attempts:
                repair_attempts += 1
                fixed, tk = model_fn(sp_sys, _repair_user(task, best[1], best[2]))
                tokens += tk
                v = evaluator.evaluate(task, fixed)
                stages.append(StageOutput(f"AI-SP-repair-{repair_attempts}", fixed, tk))
                if fixed.strip() and v.score > best[0]:
                    best = (v.score, fixed, v)
                if v.score >= PERFECT_SCORE:
                    break
        score, artifact, validation = best
    else:
        # mechanism ablated: report the contract score but never act on it
        validation = evaluator.evaluate(task, artifact)
        score = validation.score

    if config.trial_memory and trial_memory is not None:
        trial_memory.record(node_id, task["task_id"], score, validation.passed,
                            validation.total, artifact, stamp=stamp)

    return C4Result(
        task_id=task["task_id"],
        condition=config.name,
        artifact=artifact,
        score=score,
        passed=validation.passed,
        total=validation.total,
        tokens=tokens,
        elapsed_sec=round(time.time() - start, 3),
        stages=stages,
        repair_attempts=repair_attempts,
        impacted_nodes=impacted,
        memory_recalled=len(memory),
        checks=[{"assertion_id": c.assertion_id, "passed": c.passed, "reason": c.reason}
                for c in validation.checks],
    )


# --------------------------------------------------------------------------- #
# real-model adapter (kept out of the testable core)
# --------------------------------------------------------------------------- #
def llm_model_fn(provider: str, temperature: float = 0.0) -> ModelFn:
    """Adapt the project LLM client to a ModelFn. Routes through the resilient client."""
    from agents.llm_client import get_llm_client

    def _call(system: str, user: str) -> tuple[str, int]:
        client = get_llm_client(provider, temperature=temperature, max_tokens=None)
        result = client.chat(system=system, user_message=user)
        return result["content"], int(result["record"].total_tokens or 0)

    return _call
