"""
LangGraph Orchestrator for Unified Analysis Logic Graph
=========================================================
Implements a state-machine-based multi-agent workflow.

Two workflow variants share the same structure but differ in tools:
1. Graph-constrained: Agents use graph_mcp tools (Neo4j queries)
2. Flat baseline: Agents use flat_mcp tools (document reading)

The workflow follows a deterministic sequence:
  START → AI-STAT (validate logic) → AI-DM (validate data) → AI-SP (generate code) → END

For ad-hoc tasks, an additional inheritance step is inserted:
  START → INHERIT → AI-STAT → AI-DM → AI-SP → END
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


# =============================================================================
# State Schema
# =============================================================================

class WorkflowPhase(str, Enum):
    """Phases of the multi-agent workflow."""
    INIT = "init"
    INHERIT = "inherit"       # Ad-hoc only: resolve parent logic
    STAT_REVIEW = "stat_review"
    DM_REVIEW = "dm_review"
    SP_CODEGEN = "sp_codegen"
    UNIT_TEST = "unit_test"
    COMPLETE = "complete"
    ERROR = "error"


class AgentState(BaseModel):
    """
    Shared state that flows through the LangGraph workflow.
    Each agent reads and writes to this state.
    """
    # Task definition
    task_id: str
    task_def: dict = Field(default_factory=dict)
    endpoint_id: str = ""
    tier: int = 1
    is_adhoc: bool = False

    # Current phase
    phase: WorkflowPhase = WorkflowPhase.INIT
    condition: Literal["graph_constrained", "flat_baseline"] = "graph_constrained"

    # Inherited logic (populated by INHERIT phase for ad-hoc tasks)
    parent_logic: dict | None = None
    adhoc_delta: dict | None = None

    # AI-STAT output
    stat_validation: dict | None = None
    stat_verdict: str = ""  # PASS / FAIL / WARNING
    stat_recommendations: list[str] = Field(default_factory=list)

    # AI-DM output
    dm_validation: dict | None = None
    dm_data_status: str = ""  # CLEAN / ISSUES_FOUND
    dm_flags: list[dict] = Field(default_factory=list)

    # AI-SP output
    generated_code: str = ""
    code_language: str = "R"

    # Unit test results
    unit_test_results: dict = Field(default_factory=dict)

    # Telemetry
    llm_messages: list[dict] = Field(default_factory=list)
    tool_calls: list[dict] = Field(default_factory=list)
    token_count: int = 0
    error: str | None = None


# =============================================================================
# Node Functions (LangGraph nodes)
# =============================================================================

def init_node(state: AgentState) -> dict:
    """
    Initialize the workflow state from the task definition.
    Determines whether to route through INHERIT (ad-hoc) or directly to STAT.
    """
    task = state.task_def
    return {
        "endpoint_id": task.get("graph_node", ""),
        "tier": task.get("tier", 1),
        "is_adhoc": task.get("is_adhoc", False),
        "phase": WorkflowPhase.INHERIT if task.get("is_adhoc") else WorkflowPhase.STAT_REVIEW,
    }


def inherit_node(state: AgentState) -> dict:
    """
    Ad-hoc inheritance resolution.
    For GRAPH condition: query parent node via get_parent_logic tool.
    For FLAT condition: read parent task's SAP section and re-derive.
    """
    if state.condition == "graph_constrained":
        # Graph tool: get_parent_logic returns structured inheritance
        # This will be called via LLM tool-use in the actual implementation
        return {
            "parent_logic": {"source": "graph", "note": "Inherited via INHERITS_FROM edge"},
            "phase": WorkflowPhase.STAT_REVIEW,
        }
    else:
        # Flat baseline: must re-read SAP and re-derive parent logic
        return {
            "parent_logic": {"source": "sap_text", "note": "Re-derived from raw SAP document"},
            "phase": WorkflowPhase.STAT_REVIEW,
        }


def stat_review_node(state: AgentState) -> dict:
    """
    AI-STAT validates the analysis logic.
    For GRAPH: queries get_stat_lens → structured properties → deterministic validation.
    For FLAT: reads SAP text → must parse and interpret → prone to hallucination.
    """
    # In the actual implementation, this invokes the LLM with AI-STAT persona
    # The key difference is the TOOLS available:
    # - Graph: get_lens(endpoint_id, "stat") → structured data
    # - Flat: read_sap_section(section_ref) → raw text
    return {
        "stat_verdict": "PASS",
        "stat_validation": {"reviewed_by": "AI-STAT"},
        "phase": WorkflowPhase.DM_REVIEW,
    }


def dm_review_node(state: AgentState) -> dict:
    """
    AI-DM validates data availability and quality.
    For GRAPH: queries get_dm_lens → knows exact variables needed.
    For FLAT: reads data spec → must determine which variables are relevant.
    """
    return {
        "dm_data_status": "CLEAN",
        "dm_validation": {"reviewed_by": "AI-DM"},
        "phase": WorkflowPhase.SP_CODEGEN,
    }


def sp_codegen_node(state: AgentState) -> dict:
    """
    AI-SP generates executable code.
    For GRAPH: queries get_sp_lens → exact model, variables, output format.
    For FLAT: infers from SAP text and mock shell → may hallucinate parameters.
    """
    return {
        "generated_code": "# Placeholder — LLM generates code here",
        "phase": WorkflowPhase.UNIT_TEST,
    }


def unit_test_node(state: AgentState) -> dict:
    """
    Run unit tests against generated code.
    Same for both conditions — tests are the objective ground truth.
    """
    from experiments.harness.runner import run_unit_tests

    results = run_unit_tests(state.task_def, state.generated_code)
    return {
        "unit_test_results": results,
        "phase": WorkflowPhase.COMPLETE,
    }


# =============================================================================
# Routing Logic
# =============================================================================

def route_after_init(state: AgentState) -> str:
    """Route to INHERIT for ad-hoc tasks, else directly to STAT_REVIEW."""
    if state.is_adhoc:
        return "inherit"
    return "stat_review"


# =============================================================================
# Workflow Builder
# =============================================================================

def build_workflow(condition: Literal["graph_constrained", "flat_baseline"]):
    """
    Build the LangGraph workflow for the specified condition.

    The workflow structure is identical for both conditions:
        INIT → [INHERIT] → STAT_REVIEW → DM_REVIEW → SP_CODEGEN → UNIT_TEST → END

    The ONLY difference is the tools bound to each agent node:
    - graph_constrained: graph_mcp tools (Neo4j queries)
    - flat_baseline: flat_mcp tools (document reading)

    This ensures the comparison isolates the SINGLE independent variable:
    how agents access analysis logic.
    """
    # NOTE: Full LangGraph integration requires:
    #   from langgraph.graph import StateGraph
    #   graph = StateGraph(AgentState)
    #   graph.add_node("init", init_node)
    #   graph.add_node("inherit", inherit_node)
    #   graph.add_node("stat_review", stat_review_node)
    #   graph.add_node("dm_review", dm_review_node)
    #   graph.add_node("sp_codegen", sp_codegen_node)
    #   graph.add_node("unit_test", unit_test_node)
    #   graph.add_conditional_edges("init", route_after_init)
    #   graph.add_edge("inherit", "stat_review")
    #   graph.add_edge("stat_review", "dm_review")
    #   graph.add_edge("dm_review", "sp_codegen")
    #   graph.add_edge("sp_codegen", "unit_test")
    #   graph.set_entry_point("init")
    #   graph.set_finish_point("unit_test")
    #   return graph.compile()

    return {
        "condition": condition,
        "nodes": ["init", "inherit", "stat_review", "dm_review", "sp_codegen", "unit_test"],
        "edges": {
            "init": {"adhoc": "inherit", "standard": "stat_review"},
            "inherit": "stat_review",
            "stat_review": "dm_review",
            "dm_review": "sp_codegen",
            "sp_codegen": "unit_test",
            "unit_test": "END",
        },
        "status": "SCAFFOLD — LangGraph compile() requires runtime dependencies",
    }
