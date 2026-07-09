"""Heuristic repair loop with trial JSONL persistence."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from experiments.harness.validation import DeterministicAssertionEvaluator, ValidationResult


RepairFn = Callable[[dict[str, Any], str, ValidationResult], str]


@dataclass
class AttemptRecord:
    task_id: str
    condition: str
    attempt: int
    passed: bool
    score: float
    checks_passed: int
    checks_total: int
    failed_assertions: list[str]
    artifact_sha256: str
    elapsed_sec: float
    timestamp: str
    model: str = "unknown"
    run_id: str = "unknown"
    repetition: int | None = None
    provider: str = "unknown"
    calibration_output_file: str | None = None


@dataclass
class RepairLoopResult:
    artifact: str
    validation: ValidationResult
    attempts: list[AttemptRecord]
    repaired: bool


class TrialRecorder:
    """Append attempt metadata to JSONL without storing raw generated artifacts."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: AttemptRecord) -> None:
        with self.path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


class RepairLoop:
    def __init__(self, evaluator: DeterministicAssertionEvaluator | None = None,
                 recorder: TrialRecorder | None = None, max_attempts: int = 5) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.evaluator = evaluator or DeterministicAssertionEvaluator()
        self.recorder = recorder
        self.max_attempts = max_attempts

    def run(self, task: dict[str, Any], initial_artifact: str, repair_fn: RepairFn,
            condition: str = "c4_lite", model: str = "unknown",
            run_id: str = "unknown", repetition: int | None = None,
            provider: str = "unknown", calibration_output_file: str | None = None) -> RepairLoopResult:
        artifact = initial_artifact
        attempts: list[AttemptRecord] = []
        best_artifact = artifact
        best_validation: ValidationResult | None = None
        repaired = False
        provider_name = provider if provider != "unknown" else model
        for attempt in range(1, self.max_attempts + 1):
            start = time.time()
            validation = self.evaluator.evaluate(task, artifact)
            record = self._record(
                task, condition, model, attempt, artifact, validation, time.time() - start,
                run_id=run_id, repetition=repetition, provider=provider_name,
                calibration_output_file=calibration_output_file,
            )
            attempts.append(record)
            if self._is_better_attempt(artifact, validation, best_artifact, best_validation):
                best_artifact = artifact
                best_validation = validation
            if self.recorder:
                self.recorder.append(record)
            if validation.score >= 1.0:
                return RepairLoopResult(artifact, validation, attempts, repaired)
            if attempt == self.max_attempts:
                return RepairLoopResult(best_artifact, best_validation or validation, attempts, repaired)
            artifact = repair_fn(task, artifact, validation)
            repaired = True
        return RepairLoopResult(artifact, validation, attempts, repaired)

    @staticmethod
    def _is_better_attempt(candidate_artifact: str, candidate_validation: ValidationResult,
                           best_artifact: str, best_validation: ValidationResult | None) -> bool:
        """Prefer the highest-scoring non-empty artifact instead of blindly returning the last repair."""
        if best_validation is None:
            return True
        if candidate_validation.score > best_validation.score:
            return True
        if candidate_validation.score < best_validation.score:
            return False
        candidate_nonempty = bool(candidate_artifact.strip())
        best_nonempty = bool(best_artifact.strip())
        if candidate_nonempty != best_nonempty:
            return candidate_nonempty
        return candidate_validation.passed > best_validation.passed

    @staticmethod
    def _record(task: dict[str, Any], condition: str, model: str, attempt: int, artifact: str,
                validation: ValidationResult, elapsed: float, run_id: str = "unknown",
                repetition: int | None = None, provider: str = "unknown",
                calibration_output_file: str | None = None) -> AttemptRecord:
        failed = [c.assertion_id for c in validation.checks if not c.passed]
        return AttemptRecord(
            task_id=str(task.get("task_id", "unknown")),
            condition=condition,
            attempt=attempt,
            passed=validation.score >= 1.0,
            score=round(validation.score, 6),
            checks_passed=validation.passed,
            checks_total=validation.total,
            failed_assertions=failed,
            artifact_sha256=hashlib.sha256(artifact.encode("utf-8")).hexdigest(),
            elapsed_sec=round(elapsed, 3),
            timestamp=datetime.now(timezone.utc).isoformat(),
            model=model,
            run_id=run_id,
            repetition=repetition,
            provider=provider,
            calibration_output_file=calibration_output_file,
        )


def failed_assertion_prompt(validation: ValidationResult) -> str:
    failed = [c for c in validation.checks if not c.passed]
    return "\n".join(f"- {c.assertion_id}: expected {c.expected}; reason={c.reason}" for c in failed)