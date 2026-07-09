"""Deterministic structured-JSON scorer for governance tasks (no R needed).

Governance tasks (DM-lineage / amendment / regression) produce a *determination*,
not executable code. Scoring their free-form prose by lexical markers is too
brittle to ablate against (a real model phrases things differently every run).

Instead, the agent emits a single machine-checkable line:

    GOVERNANCE_JSON: {"verdict": "...", "issue": "...", "blocked": true,
                       "severity": "high", "affected_nodes": [...],
                       "population": "ITT", "dataset": "ADADAS"}

and we check fields deterministically. This is model-agnostic and, crucially,
**ablatable**: ``affected_nodes`` can only be correct when ``graph_context`` is
on, and ``issue`` detection depends on the AI-DM stage — so removing a mechanism
moves the score.

Assertion types (parallel to the executable ``executable_*`` family):
    governance_equals    result_path == expected (bool/str/num, str case-insensitive)
    governance_contains  expected substring is in str(result_path) (case-insensitive)
    governance_nodes     result_path is a list that includes every expected node id
"""

from __future__ import annotations

import json
import re
from typing import Any

from experiments.harness.validation import AssertionResult, ValidationResult, _dig

_MARKER = "GOVERNANCE_JSON:"


def _balanced_objects(text: str) -> list[str]:
    """Return every top-level balanced ``{...}`` substring, in order.

    Brace-matches while respecting double-quoted strings and escapes, so a
    ``}`` inside a string value does not prematurely close the object. This is
    far more robust than a greedy ``\\{.*\\}`` regex, which over-captures across
    multiple objects and surrounding prose.
    """
    objs: list[str] = []
    depth = 0
    start = -1
    in_str = False
    escape = False
    for i, ch in enumerate(text or ""):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                objs.append(text[start:i + 1])
                start = -1
    return objs


def _loads_lenient(payload: str) -> dict[str, Any] | None:
    """Parse a JSON object, tolerating the malformations LLMs commonly emit.

    Tries strict JSON first, then progressively: trailing commas removed, and
    single-quoted keys/strings normalized to double quotes. Returns ``None`` if
    nothing yields a ``dict``.
    """
    candidates = [payload]
    # drop trailing commas before a closing brace/bracket: {"a": 1,} / [1,2,]
    candidates.append(re.sub(r",(\s*[}\]])", r"\1", payload))
    # last resort: single quotes -> double quotes (only when no double quotes present,
    # so we never corrupt a valid mixed string)
    if '"' not in payload and "'" in payload:
        candidates.append(payload.replace("'", '"'))
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def parse_governance_json(text: str) -> dict[str, Any] | None:
    """Extract the governance determination object from a model artifact.

    Robust to the ways models (notably GLM) wrap the line: markdown code fences,
    trailing commentary after the object, the JSON spanning several lines after
    the marker, trailing commas, and single quotes. Resolution order:

    1. From the last ``GOVERNANCE_JSON:`` marker, take the first balanced
       ``{...}`` after it (covers same-line and multi-line emissions, ignoring
       any trailing prose) and lenient-parse it.
    2. Fall back to the **last** balanced ``{...}`` anywhere in the text that
       parses to a dict, so a model that emits a bare object (no marker) — or
       puts prose objects earlier — is still scorable.
    """
    body = text or ""
    idx = body.rfind(_MARKER)
    if idx != -1:
        after = body[idx + len(_MARKER):]
        for block in _balanced_objects(after):
            obj = _loads_lenient(block)
            if obj is not None:
                return obj
    # fallback: last balanced object in the whole text that parses to a dict
    for block in reversed(_balanced_objects(body)):
        obj = _loads_lenient(block)
        if obj is not None:
            return obj
    return None


def build_governance_contract(task: dict[str, Any]) -> str:
    """Instruct the agent to emit the GOVERNANCE_JSON line for this task."""
    schema = (task.get("governance", {}) or {}).get("result_schema") or []
    if not schema:
        return ""
    keys = ", ".join(str(s.get("key")) for s in schema)
    quantities = "\n".join(f"- {s.get('key')}: {s.get('description', '')}" for s in schema)
    return (
        "Governance output contract (identical for all conditions):\n"
        "After your reasoning, print exactly one line that begins with "
        "'GOVERNANCE_JSON:' followed by a compact JSON object with these keys: "
        f"{keys}. Use the affected graph-node ids exactly as given in the graph "
        "context; do not invent node ids. Report your actual determination.\n"
        "Required fields:\n" + quantities
    )


def _eq(value: Any, expected: Any) -> bool:
    if isinstance(expected, bool):
        return bool(value) == expected
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        try:
            return float(value) == float(expected)
        except (TypeError, ValueError):
            return False
    return str(value).strip().lower() == str(expected).strip().lower()


class GovernanceEvaluator:
    """Score a governance task's ``governance_*`` assertions against its JSON line."""

    def evaluate(self, task: dict[str, Any], artifact: str) -> ValidationResult:
        assertions = task.get("deterministic_assertions") or []
        parsed = parse_governance_json(artifact)
        checks: list[AssertionResult] = []
        for a in assertions:
            aid = str(a.get("assertion_id", ""))
            kind = str(a.get("type", ""))
            path = str(a.get("result_path", ""))
            expected = a.get("expected")
            if parsed is None:
                checks.append(AssertionResult(aid, str(expected), False, "no GOVERNANCE_JSON object"))
                continue
            value = _dig(parsed, path) if path else parsed
            if value is None:
                checks.append(AssertionResult(aid, str(expected), False, f"missing field '{path}'"))
                continue
            if kind == "governance_nodes":
                want = [str(n).lower() for n in (expected or [])]
                have = [str(n).lower() for n in (value if isinstance(value, list) else [value])]
                ok = all(n in have for n in want)
                reason = f"{path}={have} expected superset of {want}"
            elif kind == "governance_contains":
                ok = str(expected).strip().lower() in str(value).strip().lower()
                reason = f"{path}={value!r} expected to contain {expected!r}"
            else:  # governance_equals (default)
                ok = _eq(value, expected)
                reason = f"{path}={value!r} expected {expected!r}"
            checks.append(AssertionResult(aid, str(expected), ok, reason))
        passed = sum(c.passed for c in checks)
        return ValidationResult(
            score=passed / len(checks) if checks else 0.0,
            passed=passed, total=len(checks), checks=checks,
        )
