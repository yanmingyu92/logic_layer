"""Deterministic validation and sandbox helpers for LogicGraph-HL pilots."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal


@dataclass
class AssertionResult:
    assertion_id: str
    expected: str
    passed: bool
    reason: str = ""


@dataclass
class ValidationResult:
    score: float
    passed: int
    total: int
    checks: list[AssertionResult]


@dataclass
class SandboxResult:
    status: Literal["passed", "failed", "timeout", "unsupported"]
    return_code: int | None
    stdout: str
    stderr: str
    elapsed_sec: float


class DeterministicAssertionEvaluator:
    """Evaluate frozen task deterministic assertions against generated artifacts.

    Lexical assertions are matched against the artifact text. Assertions whose
    ``type`` begins with ``executable_`` cause the generated code block to be
    executed once via :class:`SandboxRunner` against the benchmark datasets;
    each such assertion is then checked against the real computed output rather
    than against keywords in the artifact text.
    """

    def __init__(self, data_dir: "str | Path | None" = None,
                 sandbox: "SandboxRunner | None" = None, timeout_sec: int = 60) -> None:
        self.data_dir = Path(data_dir) if data_dir else None
        self.sandbox = sandbox if sandbox is not None else SandboxRunner()
        self.timeout_sec = timeout_sec

    def evaluate(self, task: dict[str, Any], artifact: str) -> ValidationResult:
        checks: list[AssertionResult] = []
        assertions = task.get("deterministic_assertions") or []
        exec_result: dict[str, Any] | None = None
        exec_error: str | None = None
        if any(str(a.get("type", "")).startswith("executable_") for a in assertions):
            exec_result, exec_error = self._run_executable(task, artifact)
        for assertion in assertions:
            expected = str(assertion.get("expected", ""))
            kind = str(assertion.get("type", ""))
            if kind.startswith("executable_"):
                passed, reason = self._check_executable(assertion, exec_result, exec_error)
            else:
                passed, reason = self._check(kind, expected, artifact, task)
            checks.append(AssertionResult(str(assertion.get("assertion_id", expected)), expected, passed, reason))
        if not checks:
            for expected in task.get("evaluation", {}).get("unit_tests", []):
                passed, reason = self._check("legacy_unit_test_contract", expected, artifact, task)
                checks.append(AssertionResult(str(expected), str(expected), passed, reason))
        passed_count = sum(c.passed for c in checks)
        return ValidationResult(
            score=passed_count / len(checks) if checks else 0.0,
            passed=passed_count,
            total=len(checks),
            checks=checks,
        )

    def _check(self, kind: str, expected: str, text: str, task: dict[str, Any]) -> tuple[bool, str]:
        t = text.lower()
        e = expected.lower()
        if kind == "required_population" and e == "itt":
            return _has_any(t, ["ittfl", "itt"]), "requires ITT/ITTFL evidence"
        if kind == "required_dataset":
            return e in t, f"requires dataset {expected}"
        if kind == "required_variable":
            return _has_token(t, e), f"requires variable {expected}"
        if kind == "adhoc_delta_filter":
            tokens = [w for w in re.split(r"[^a-z0-9_]+", e) if w]
            var = tokens[0] if tokens else ""
            nums = [w for w in tokens if w.isdigit()]
            ok = bool(var) and _has_token(t, var) and all(n in t for n in nums)
            return ok, f"requires delta filter {expected}"
        return self._legacy(e, t, task)

    def _legacy(self, expected: str, text: str, task: dict[str, Any]) -> tuple[bool, str]:
        checks = [
            ("itt population", _has_any(text, ["ittfl", "itt"]), "ITT population/filter"),
            ("age filter", "age" in text and "65" in text, "AGE >= 65 filter"),
            ("age >= 65", "age" in text and "65" in text, "AGE >= 65 filter"),
            ("age statistics", all(x in text for x in ["mean", "median"]) and _has_any(text, ["sd", "standard deviation"]), "age summary statistics"),
            ("statistical methods", all(x in text for x in ["mean", "median"]) and _has_any(text, ["sd", "standard deviation"]), "parent summary statistics"),
            ("sex percentages", "sex" in text and _has_any(text, ["pct", "percent", "%"]), "sex percentages"),
            ("race", "race" in text, "race categories"),
            ("n counts", _has_any(text, [" n", "count"]), "N/count evidence"),
            ("reject adae/adsl", all(x in text for x in ["adae", "adsl", "actot"]) and _has_any(text, ["reject", "block", "issue"]), "reject wrong source domain"),
            ("lineage issue classified", "lineage" in text and "severity" in text, "lineage severity"),
            ("unsafe code generation blocked", "unsafe" in text and "block" in text, "unsafe block"),
            ("stat_model updated to mmrm", "mmrm" in text, "MMRM update"),
            ("superseded graph version", _has_any(text, ["supersed", "previous version", "prior version"]), "superseded version retained"),
            ("downstream affected nodes", "downstream" in text and "affected" in text, "downstream impact list"),
            ("unaffected traces preserved", "unaffected" in text and _has_any(text, ["trace", "preserv"]), "unaffected trace preservation"),
            ("unsafe drift blocked", "drift" in text and "block" in text, "unsafe drift block"),
            ("safe changes not over-blocked", "safe" in text and _has_any(text, ["over-block", "overblock"]), "no over-block"),
        ]
        for marker, passed, reason in checks:
            if marker in expected:
                return passed, reason
        if "treatment groups" in expected or "all 3" in expected:
            groups = [str(g).lower() for g in task.get("input", {}).get("treatment_groups", [])]
            if groups:
                passed = all(g in text for g in groups)
            else:
                markers = ["trt01p", "trt01a", "trtp", "trta", "placebo", "treatment group", "treatment arm", "by treatment"]
                trt_var = str(task.get("input", {}).get("treatment_variable", "")).lower()
                if trt_var:
                    markers.append(trt_var)
                passed = _has_any(text, markers)
            return passed, "treatment groups"
        if "expected affected nodes" in expected:
            nodes = task.get("input", {}).get("expected_affected_nodes", [])
            return all(str(n).lower() in text for n in nodes), "all expected affected nodes"
        words = [w for w in re.split(r"[^a-z0-9_]+", expected) if len(w) > 3]
        passed = bool(words) and sum(1 for w in words if w in text) >= max(1, len(words) - 1)
        return passed, "keyword fallback"

    def _run_executable(self, task: dict[str, Any], artifact: str) -> tuple[dict[str, Any] | None, str | None]:
        """Execute the artifact's code block once and return its parsed RESULT_JSON."""
        cfg = task.get("executable", {}) or {}
        language = str(cfg.get("language", "r")).lower()
        data_dir = self.data_dir or (Path(cfg["data_dir"]) if cfg.get("data_dir") else None)
        code = extract_code_block(artifact)
        if not code.strip():
            return None, "no code block found in artifact"
        args = [str(Path(data_dir).resolve())] if data_dir else []
        result = self.sandbox.run(code, language=language, timeout_sec=self.timeout_sec, args=args)
        if result.status != "passed":
            detail = (result.stderr or result.stdout or "").strip().replace("\n", " ")
            return None, f"execution {result.status}: {detail[:300]}"
        parsed = parse_result_json(result.stdout)
        if parsed is None:
            return None, "no RESULT_JSON object printed to stdout"
        return parsed, None

    def _check_executable(self, assertion: dict[str, Any], result: dict[str, Any] | None,
                          error: str | None) -> tuple[bool, str]:
        """Compare one executed-output value against its expected gold value."""
        if error is not None:
            return False, error
        path = str(assertion.get("result_path", ""))
        value = _dig(result, path) if path else result
        expected = assertion.get("expected")
        if value is None:
            return False, f"missing result path '{path}'"
        tol = assertion.get("tolerance", 0)
        if isinstance(expected, bool):
            return bool(value) == expected, f"{path}={value!r} expected {expected!r}"
        if isinstance(expected, (int, float)) and isinstance(value, (int, float)) and not isinstance(value, bool):
            ok = abs(float(value) - float(expected)) <= float(tol or 0)
            return ok, f"{path}={value} expected {expected}+/-{tol or 0}"
        return str(value) == str(expected), f"{path}={value!r} expected {expected!r}"


class SandboxRunner:
    """Run generated Python/R snippets in an isolated temp directory with timeout."""

    def run(self, code: str, language: Literal["python", "r"] = "python", timeout_sec: int = 10,
            args: "list[str] | None" = None) -> SandboxResult:
        import time

        executable = sys.executable if language == "python" else find_rscript()
        if not executable:
            return SandboxResult("unsupported", None, "", f"{language} runtime not available", 0.0)
        suffix = ".py" if language == "python" else ".R"
        start = time.time()
        with tempfile.TemporaryDirectory(prefix="logicgraph_sandbox_") as tmp:
            script = Path(tmp) / f"snippet{suffix}"
            script.write_text(extract_code_block(code), encoding="utf-8")
            try:
                proc = subprocess.run(
                    [executable, str(script), *[str(a) for a in (args or [])]],
                    cwd=tmp,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    capture_output=True,
                    timeout=timeout_sec,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                return SandboxResult("timeout", None, exc.stdout or "", exc.stderr or "", round(time.time() - start, 3))
        status = "passed" if proc.returncode == 0 else "failed"
        return SandboxResult(status, proc.returncode, proc.stdout, proc.stderr, round(time.time() - start, 3))


def extract_code_block(text: str) -> str:
    match = re.search(r"```(?:python|py|r|R)?\s*(.*?)```", text, flags=re.DOTALL)
    return match.group(1).strip() if match else text.strip()


def build_result_contract(task: dict[str, Any]) -> str:
    """Describe the executable deliverable identically for every condition.

    The contract states *what to compute and report* (the result schema and
    dataset wiring) but never reveals the gold ``expected`` values, so it can be
    injected symmetrically into C1 and C4 prompts without leaking the rubric.
    Returns an empty string for tasks without an ``executable`` block. For
    structured-governance tasks (those carrying a ``governance`` block, i.e. the
    harder-stratum H-tasks; the frozen pilot-30 has none) it returns the
    GOVERNANCE_JSON contract instead, so C1 and C4 are prompted symmetrically to
    emit the machine-checkable determination line.
    """
    if task.get("governance"):
        from experiments.harness.governance_eval import build_governance_contract
        return build_governance_contract(task)
    cfg = task.get("executable", {}) or {}
    schema = cfg.get("result_schema") or []
    if not schema:
        return ""
    language = str(cfg.get("language", "r")).upper()
    dataset_file = cfg.get("dataset_file", "the required dataset")
    if isinstance(dataset_file, (list, tuple)):
        dataset_label = ", ".join(f"'{d}'" for d in dataset_file)
    else:
        dataset_label = f"'{dataset_file}'"
    keys = ", ".join(str(s.get("key")) for s in schema)
    quantities = "\n".join(f"- {s.get('key')}: {s.get('description', '')}" for s in schema)
    return (
        "Output contract (identical for all conditions):\n"
        f"Write complete, executable {language} code in a single ``` code block. "
        "The dataset directory is passed as the first command-line argument "
        "(commandArgs(trailingOnly=TRUE)[1]); read "
        f"{dataset_label} from that directory using foreign::read.xport. "
        "After computing the analysis, print exactly one line to stdout that begins "
        "with 'RESULT_JSON:' followed by a compact JSON object containing these keys: "
        f"{keys}. Report the values your code actually computes; do not hard-code numbers.\n"
        "Required reported quantities:\n" + quantities
    )


def find_rscript() -> str | None:
    """Locate Rscript on PATH, via the RSCRIPT env var, or in common install dirs."""
    exe = shutil.which("Rscript")
    if exe:
        return exe
    env = os.environ.get("RSCRIPT")
    if env and Path(env).exists():
        return env
    bases = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "R",
        Path(os.environ.get("ProgramFiles", "")) / "R",
        Path("C:/Program Files/R"),
    ]
    for base in bases:
        if base.exists():
            hits = sorted(base.glob("R-*/bin/**/Rscript.exe"), reverse=True)
            if hits:
                return str(hits[0])
    return None


def parse_result_json(stdout: str) -> dict[str, Any] | None:
    """Return the JSON object on the last ``RESULT_JSON:`` line of stdout, if any."""
    for line in reversed((stdout or "").splitlines()):
        stripped = line.strip()
        if stripped.startswith("RESULT_JSON:"):
            payload = stripped[len("RESULT_JSON:"):].strip()
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                return None
            return obj if isinstance(obj, dict) else None
    return None


def _dig(obj: Any, path: str) -> Any:
    """Navigate a dotted ``result_path`` into a nested dict, or return None."""
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _has_any(text: str, needles: list[str]) -> bool:
    return any(n in text for n in needles)


def _has_token(text: str, token: str) -> bool:
    token = token.strip()
    if not token:
        return False
    return re.search(rf"(?<![a-z0-9_]){re.escape(token)}(?![a-z0-9_])", text) is not None