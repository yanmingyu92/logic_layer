"""
LangGraph 2-Agent Workflow for Clinical Code Generation
=========================================================
Implements a real multi-agent workflow using LangGraph StateGraph.

Two-agent pipeline:
  INIT → AI-STAT (validate statistical method) → AI-SP (generate code) → END

For the graph-constrained condition, AI-STAT queries the in-memory graph
to validate the statistical method before AI-SP generates code.
For the flat baseline condition, AI-STAT receives the same info as prose.

This workflow is invoked by runner.py for each task execution.
"""

from __future__ import annotations

import json
import os
from typing import Annotated, Any, Literal, TypedDict

from dotenv import load_dotenv
from openai import OpenAI

from agents.llm_client import create_with_retries, deepseek_chat_request_overrides
from agents.tools.graph_mcp.memory_store import InMemoryGraphStore, InMemoryGraphTools

load_dotenv()


# =============================================================================
# State Schema
# =============================================================================

class AgentState(TypedDict, total=False):
    """Shared state flowing through the LangGraph workflow."""
    # Task definition
    task_id: str
    task_def: dict
    endpoint_id: str
    tier: int
    is_adhoc: bool
    condition: str  # "graph_constrained" or "flat_baseline"

    # Graph tools (only for graph condition)
    graph_tools: Any  # InMemoryGraphTools | None

    # AI-STAT output
    stat_validation: str
    stat_verdict: str  # "PASS" / "WARN" / "FAIL"

    # AI-SP output
    generated_code: str

    # Telemetry
    messages_log: list[dict]
    total_tokens: int


# =============================================================================
# LLM Client
# =============================================================================

def _get_llm_client(provider: str) -> tuple[OpenAI, str]:
    """Get LLM client for the specified provider."""
    if provider == "deepseek":
        return OpenAI(
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            max_retries=4,
            timeout=1500.0,
        ), os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")
    elif provider == "glm":
        return OpenAI(
            api_key=os.getenv("GLM_API_KEY"),
            base_url=os.getenv("GLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
            max_retries=4,
            timeout=1500.0,
        ), os.getenv("GLM_MODEL", "glm-5.1")
    elif provider == "openrouter":
        return OpenAI(
            api_key=os.getenv("openrouter") or os.getenv("OPENROUTER_API_KEY"),
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            max_retries=4,
            timeout=1500.0,
        ), os.getenv("OPENROUTER_MODEL", "openai/gpt-4.1")
    else:
        raise ValueError(f"Unknown provider: {provider}")


def _call_llm(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.3,
) -> tuple[str, int]:
    """Make a single LLM call. Returns (response_text, total_tokens)."""
    options = deepseek_chat_request_overrides(model, temperature) if model.startswith("deepseek-") else {"temperature": temperature}
    response = create_with_retries(client, {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        **options,
    })
    text = response.choices[0].message.content or ""
    tokens = response.usage.total_tokens if response.usage else 0
    return text, tokens


# =============================================================================
# Agent Personas
# =============================================================================

AI_STAT_SYSTEM = """You are AI-STAT, a senior biostatistician reviewing an analysis specification for a clinical trial.

Your role is to VALIDATE the statistical methodology before code generation begins.
Review the analysis specification and check:
1. Is the statistical model appropriate for the endpoint type?
2. Are the covariates correctly specified?
3. Is the population filter correct?
4. Are there any potential statistical issues (multiplicity, missing data, etc.)?

Output a structured validation report with:
- verdict: PASS, WARN, or FAIL
- model_confirmed: the confirmed statistical model
- covariates_confirmed: the confirmed covariates list
- population_confirmed: the confirmed population filter
- warnings: list of any statistical concerns
- recommendations: specific recommendations for the programmer

Be concise but thorough. Your validation will be passed to AI-SP for code generation."""

AI_SP_SYSTEM = """You are AI-SP, a senior clinical statistical programmer.
You generate executable R code for clinical trial analyses.

You receive:
1. The task request (what analysis to produce)
2. A statistical validation report from AI-STAT (confirming the methodology)
3. The analysis specification (from the graph or SAP)

Generate complete, executable R code that:
- Uses the confirmed statistical model and covariates from AI-STAT's validation
- Applies the correct population filter
- Handles edge cases appropriately
- Includes clear comments
- Follows CDISC ADaM conventions

Return ONLY the R code block."""


# =============================================================================
# Node Functions
# =============================================================================

def init_node(state: AgentState) -> dict:
    """Initialize workflow state from task definition.
    
    For ad-hoc tasks, the graph_node may not exist in the graph
    (e.g., ADHOC_DEMO_01_AGE65). In that case, we resolve to the
    parent node from adhoc_request.inherited_from.
    """
    task = state["task_def"]
    endpoint_id = task.get("graph_node", "")
    
    # For ad-hoc tasks, resolve to parent if the adhoc node isn't in graph
    if task.get("is_adhoc"):
        graph_tools = state.get("graph_tools")
        if graph_tools:
            # Check if this node exists in the graph
            result = graph_tools.query_endpoint_node(endpoint_id)
            if "error" in result:
                # Fall back to the parent node
                parent_id = task.get("adhoc_request", {}).get("inherited_from", "")
                if parent_id:
                    endpoint_id = parent_id
    
    return {
        "endpoint_id": endpoint_id,
        "tier": task.get("tier", 1),
        "is_adhoc": task.get("is_adhoc", False),
    }


def stat_review_node(
    state: AgentState,
    client: OpenAI,
    model: str,
    temperature: float = 0.3,
) -> dict:
    """
    AI-STAT validates the statistical methodology.

    For GRAPH condition: queries the graph for the stat lens → structured validation.
    For FLAT condition: receives the same info as prose → must parse and validate.
    """
    task_def = state["task_def"]
    condition = state["condition"]
    endpoint_id = state.get("endpoint_id", "")

    if condition == "graph_constrained" and state.get("graph_tools"):
        # ====== GRAPH CONDITION ======
        # AI-STAT queries the graph for the statistical lens
        tools: InMemoryGraphTools = state["graph_tools"]
        stat_lens = tools.get_lens(endpoint_id, "stat")

        # For ad-hoc tasks, also get parent logic
        parent_info = ""
        if task_def.get("is_adhoc"):
            parent = tools.get_parent_logic(endpoint_id)
            if "error" not in parent:
                parent_info = f"\n\nParent Logic (inherited):\n{json.dumps(parent, indent=2, default=str)}"

        # Corner-case metadata
        corner = task_def.get("corner_case", {})
        corner_info = ""
        if corner:
            corner_info = f"\n\nCorner-case alert:\n- Trap type: {corner.get('trap_type', 'unknown')}\n- Required handling: {corner.get('graph_defence', '')}"

        user_prompt = f"""Validate the following analysis specification from the Logic Graph.

Task: {task_def.get('description', '')}

Statistical Lens (from graph query):
{json.dumps(stat_lens, indent=2, default=str)}{parent_info}{corner_info}

Provide your validation verdict (PASS/WARN/FAIL) and confirmed parameters."""

    else:
        # ====== FLAT CONDITION ======
        # AI-STAT receives same info as unstructured prose
        inp = task_def.get("input", {})
        user_prompt = f"""Validate the following analysis specification from the SAP.

Task: {task_def.get('description', '')}

Analysis details:
- Statistical model: {inp.get('stat_model', 'Not specified')}
- Analysis variable: {inp.get('analysis_variable', 'Not specified')}
- Covariates: {', '.join(inp.get('covariates', [])) if inp.get('covariates') else 'Not specified'}
- Population: {inp.get('population', 'Not specified')}
- Dataset: {inp.get('adam_dataset', 'Not specified')}
- Alpha level: {inp.get('alpha', 'Not specified')}"""

        corner = task_def.get("corner_case", {})
        if corner:
            user_prompt += f"\n- Data note: {corner.get('trap_type', '')}"

        if task_def.get("is_adhoc"):
            adhoc = task_def.get("adhoc_request", {})
            user_prompt += f"""

Ad-hoc modification:
- Original request: {adhoc.get('original_text', '')}
- Modification: {adhoc.get('delta_filter', '')}
- Parent analysis: {adhoc.get('inherited_from', '')}"""

        user_prompt += "\n\nProvide your validation verdict (PASS/WARN/FAIL) and confirmed parameters."

    # Make the LLM call
    response_text, tokens = _call_llm(client, model, AI_STAT_SYSTEM, user_prompt, temperature=temperature)

    # Parse verdict (simple heuristic)
    verdict = "PASS"
    response_upper = response_text.upper()
    if "FAIL" in response_upper[:200]:
        verdict = "FAIL"
    elif "WARN" in response_upper[:200]:
        verdict = "WARN"

    return {
        "stat_validation": response_text,
        "stat_verdict": verdict,
        "messages_log": state.get("messages_log", []) + [
            {"agent": "AI-STAT", "role": "user", "content": user_prompt[:500]},
            {"agent": "AI-STAT", "role": "assistant", "content": response_text[:500]},
        ],
        "total_tokens": state.get("total_tokens", 0) + tokens,
    }


def sp_codegen_node(
    state: AgentState,
    client: OpenAI,
    model: str,
    temperature: float = 0.3,
) -> dict:
    """
    AI-SP generates executable code, informed by AI-STAT's validation.

    For GRAPH condition: receives structured graph node as context.
    For FLAT condition: receives info-matched prose as context.
    """
    task_def = state["task_def"]
    condition = state["condition"]
    endpoint_id = state.get("endpoint_id", "")

    # Build the context based on condition
    if condition == "graph_constrained" and state.get("graph_tools"):
        tools: InMemoryGraphTools = state["graph_tools"]
        # Query full node for code generation context
        node = tools.query_endpoint_node(endpoint_id)
        sp_lens = tools.get_lens(endpoint_id, "sp")

        context = f"""Graph Node Properties:
{json.dumps(node, indent=2, default=str)}

SP Lens (code generation parameters):
{json.dumps(sp_lens, indent=2, default=str)}"""

        # Ad-hoc inheritance
        if task_def.get("is_adhoc"):
            parent = tools.get_parent_logic(endpoint_id)
            if "error" not in parent:
                context += f"\n\nInheritance:\n{json.dumps(parent, indent=2, default=str)}"

    else:
        # Flat condition: info-matched prose (same content, different format)
        inp = task_def.get("input", {})
        context = f"""Analysis Details:
The analysis uses {inp.get('stat_model', 'the specified model')} on the {inp.get('adam_dataset', 'ADaM')} dataset.
The analysis variable is {inp.get('analysis_variable', 'the specified variable')}.
Covariates include: {', '.join(inp.get('covariates', ['not specified']))}.
The population filter is: {inp.get('population', 'as specified')}.
The output type is {inp.get('output_type', 'Table')}."""

        if task_def.get("is_adhoc"):
            adhoc = task_def.get("adhoc_request", {})
            context += f"""
This is an ad-hoc modification of {adhoc.get('inherited_from', 'the parent analysis')}.
Apply: {adhoc.get('delta_filter', '')}
Original: {adhoc.get('original_text', '')}"""

    # Corner-case info (same for both conditions)
    corner = task_def.get("corner_case", {})
    corner_info = ""
    if corner:
        corner_info = f"\n\nData Note: {corner.get('trap_type', '')}. {corner.get('graph_defence', '')}"

    from experiments.harness.validation import build_result_contract
    contract = build_result_contract(task_def)
    contract_block = f"\n\n{contract}" if contract else ""

    user_prompt = f"""Generate R code for the following analysis.

Task: {task_def.get('description', '')}

AI-STAT Validation (verdict: {state.get('stat_verdict', 'N/A')}):
{state.get('stat_validation', 'No validation available')}

{context}{corner_info}

Generate complete, executable R code. Return ONLY the R code block.{contract_block}"""

    response_text, tokens = _call_llm(client, model, AI_SP_SYSTEM, user_prompt, temperature=temperature)

    return {
        "generated_code": response_text,
        "messages_log": state.get("messages_log", []) + [
            {"agent": "AI-SP", "role": "user", "content": user_prompt[:500]},
            {"agent": "AI-SP", "role": "assistant", "content": response_text[:500]},
        ],
        "total_tokens": state.get("total_tokens", 0) + tokens,
    }


# =============================================================================
# Workflow Builder
# =============================================================================

def build_and_run_workflow(
    task_def: dict,
    condition: str,
    provider: str,
    graph_tools: InMemoryGraphTools | None = None,
    temperature: float = 0.3,
) -> dict:
    """
    Build and execute the 2-agent LangGraph workflow.

    Args:
        task_def: Task definition dict
        condition: "graph_constrained" or "flat_baseline"
        provider: "deepseek" or "glm"
        graph_tools: InMemoryGraphTools instance (required for graph condition)
        temperature: LLM temperature

    Returns:
        {
            "generated_code": str,
            "stat_validation": str,
            "stat_verdict": str,
            "messages_log": list,
            "total_tokens": int,
        }
    """
    from langgraph.graph import StateGraph, START, END

    client, model_name = _get_llm_client(provider)

    # Build the graph
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("init", init_node)
    workflow.add_node(
        "sp_codegen",
        lambda s: sp_codegen_node(s, client, model_name, temperature=temperature),
    )

    if condition == "graph_constrained":
        # GRAPH: INIT → STAT_REVIEW → SP_CODEGEN → END (2-agent pipeline)
        workflow.add_node(
            "stat_review",
            lambda s: stat_review_node(s, client, model_name, temperature=temperature),
        )
        workflow.add_edge(START, "init")
        workflow.add_edge("init", "stat_review")
        workflow.add_edge("stat_review", "sp_codegen")
        workflow.add_edge("sp_codegen", END)
    else:
        # FLAT BASELINE: INIT → SP_CODEGEN → END (single-agent, no validation)
        workflow.add_edge(START, "init")
        workflow.add_edge("init", "sp_codegen")
        workflow.add_edge("sp_codegen", END)

    # Compile
    app = workflow.compile()

    # Run
    initial_state: AgentState = {
        "task_id": task_def.get("task_id", "unknown"),
        "task_def": task_def,
        "endpoint_id": task_def.get("graph_node", ""),
        "tier": task_def.get("tier", 1),
        "is_adhoc": task_def.get("is_adhoc", False),
        "condition": condition,
        "graph_tools": graph_tools if condition == "graph_constrained" else None,
        "stat_validation": "",
        "stat_verdict": "",
        "generated_code": "",
        "messages_log": [],
        "total_tokens": 0,
    }

    result = app.invoke(initial_state)

    return {
        "generated_code": result.get("generated_code", ""),
        "stat_validation": result.get("stat_validation", ""),
        "stat_verdict": result.get("stat_verdict", ""),
        "messages_log": result.get("messages_log", []),
        "total_tokens": result.get("total_tokens", 0),
    }
