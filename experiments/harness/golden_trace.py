"""Golden trace store and selective regression checks."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from agents.tools.graph_mcp.versioned_store import GraphEdge, VersionedLogicGraph


@dataclass
class TraceCheck:
    node_id: str
    path: str
    status: str
    expected_sha256: str
    actual_sha256: str = ""
    reason: str = ""


@dataclass
class SelectiveRegressionResult:
    changed_node: str
    impacted_nodes: list[str]
    checks: list[TraceCheck]

    @property
    def passed(self) -> bool:
        return all(check.status == "passed" for check in self.checks)


class GoldenTraceStore:
    def __init__(self, root: str | Path = ".") -> None:
        self.root = Path(root)

    def verify(self, path: str, expected_sha256: str = "") -> TraceCheck:
        trace_path = self.root / path
        if not trace_path.exists():
            return TraceCheck("", path, "missing", expected_sha256, reason="gold trace file not found")
        actual = hashlib.sha256(trace_path.read_bytes()).hexdigest()
        if expected_sha256 and actual != expected_sha256:
            return TraceCheck("", path, "failed", expected_sha256, actual, "checksum mismatch")
        return TraceCheck("", path, "passed", expected_sha256, actual)

    def selective_regression(self, graph: VersionedLogicGraph, changed_node: str) -> SelectiveRegressionResult:
        resolved = graph.resolve_id(changed_node)
        impacted = graph.downstream_impact(resolved)
        trace_edges = [edge for edge in graph.edges if edge.edge_type == "HAS_GOLDEN_TRACE" and edge.source in impacted]
        checks = [self._check_edge(edge) for edge in sorted(trace_edges, key=lambda e: (e.source, e.target))]
        return SelectiveRegressionResult(resolved, impacted, checks)

    def _check_edge(self, edge: GraphEdge) -> TraceCheck:
        props = dict(edge.properties)
        check = self.verify(edge.target, str(props.get("expected_sha256", "")))
        check.node_id = edge.source
        return check


def summarize_regression(result: SelectiveRegressionResult) -> dict:
    return {
        "changed_node": result.changed_node,
        "impacted_count": len(result.impacted_nodes),
        "trace_checks": len(result.checks),
        "passed": result.passed,
        "failed_or_missing": [c.path for c in result.checks if c.status != "passed"],
    }