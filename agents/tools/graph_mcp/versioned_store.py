"""Versioned in-memory Analysis Logic Graph utilities.

This module is intentionally storage-agnostic and Neo4j-compatible in shape:
nodes have stable logical IDs plus versions, and relationships are explicit
typed edges. It is used by local LogicGraph-HL calibration without mutating the
frozen task/gold artifacts.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


@dataclass
class VersionedNode:
    logical_id: str
    version: str = "1.0"
    status: str = "active"
    source_hash: str = ""
    risk_level: str = "low"
    approval_state: str = "approved"
    properties: dict[str, Any] = field(default_factory=dict)
    superseded_by: str | None = None

    @property
    def versioned_id(self) -> str:
        return f"{self.logical_id}@{self.version}"


@dataclass(frozen=True)
class GraphEdge:
    source: str
    edge_type: str
    target: str
    properties: tuple[tuple[str, Any], ...] = ()

    @classmethod
    def make(cls, source: str, edge_type: str, target: str, **props: Any) -> "GraphEdge":
        return cls(source, edge_type, target, tuple(sorted(props.items())))


class VersionedLogicGraph:
    """Small deterministic versioned graph for pilot harnesses and tests."""

    def __init__(self) -> None:
        self.nodes: dict[str, VersionedNode] = {}
        self.latest: dict[str, str] = {}
        self.edges: set[GraphEdge] = set()
        self.task_to_node: dict[str, str] = {}

    def add_node(self, node: VersionedNode) -> VersionedNode:
        self.nodes[node.versioned_id] = node
        if node.status == "active":
            self.latest[node.logical_id] = node.versioned_id
        return node

    def get_latest(self, logical_id: str) -> VersionedNode | None:
        vid = self.latest.get(self.resolve_id(logical_id))
        return self.nodes.get(vid) if vid else None

    def resolve_id(self, node_or_task_id: str) -> str:
        """Resolve task IDs (e.g. M04) to graph node IDs (e.g. AMEND_M04)."""
        return self.task_to_node.get(node_or_task_id, node_or_task_id)

    def add_edge(self, source: str, edge_type: str, target: str, **props: Any) -> None:
        self.edges.add(GraphEdge.make(source, edge_type, target, **props))

    def add_task(self, task: dict[str, Any], source_text: str = "") -> None:
        logical_id = task.get("graph_node") or task.get("task_id")
        source_hash = hashlib.sha256((source_text or json.dumps(task, sort_keys=True)).encode()).hexdigest()
        node = VersionedNode(
            logical_id=logical_id,
            version=str(task.get("task_version", "1.0-frozen")).replace("0.1-candidate", "1.0-frozen"),
            source_hash=source_hash,
            risk_level=_risk_for(task),
            properties={
                "task_id": task.get("task_id"),
                "tier_label": task.get("tier_label"),
                "category": task.get("category"),
                "expected_graph_nodes_affected": task.get("expected_graph_nodes_affected", []),
            },
        )
        self.add_node(node)
        if task.get("task_id"):
            self.task_to_node[task["task_id"]] = logical_id
        output_id = task.get("expected_output", {}).get("output_id")
        if output_id:
            self.add_edge(logical_id, "AFFECTS_OUTPUT", output_id)
        gold_path = task.get("gold_standard", {}).get("output_gold_path")
        if gold_path:
            self.add_edge(
                logical_id,
                "HAS_GOLDEN_TRACE",
                gold_path,
                expected_sha256=task.get("gold_standard", {}).get("output_gold_checksum", ""),
            )

    def link_task_dependencies(self, tasks: Iterable[dict[str, Any]]) -> None:
        for task in tasks:
            child = task.get("graph_node") or task.get("task_id")
            parent_task = task.get("parent_task")
            parent = self.task_to_node.get(parent_task or "")
            if child and parent:
                self.add_edge(parent, "AFFECTS_NODE", child, reason="parent_task")
                self.add_edge(child, "DEPENDS_ON", parent, reason="parent_task")
            changed = task.get("input", {}).get("changed_node")
            changed_node = self.task_to_node.get(changed or "", changed)
            for affected in task.get("input", {}).get("expected_affected_nodes", []):
                if changed_node and affected:
                    self.add_edge(changed_node, "AFFECTS_NODE", affected, reason="expected_impact")

    def create_version_update(self, logical_id: str, changes: dict[str, Any], version: str,
                              risk_level: str = "medium") -> VersionedNode:
        current = self.get_latest(logical_id)
        props = dict(current.properties) if current else {}
        props.update(changes)
        source_hash = hashlib.sha256(json.dumps(props, sort_keys=True).encode()).hexdigest()
        new_node = VersionedNode(logical_id, version, "active", source_hash, risk_level, "draft", props)
        self.add_node(new_node)
        if current:
            current.status = "superseded"
            current.superseded_by = new_node.versioned_id
            self.add_edge(new_node.logical_id, "SUPERSEDES", current.logical_id,
                          from_version=current.version, to_version=version)
        return new_node

    def downstream_impact(self, logical_id: str) -> list[str]:
        start = self.resolve_id(logical_id)
        seen: set[str] = {start}
        impacted: set[str] = set()
        queue = [start]
        while queue:
            node = queue.pop(0)
            for edge in sorted(self.edges, key=lambda e: (e.source, e.edge_type, e.target)):
                if edge.source == node and edge.edge_type in {"AFFECTS_NODE", "AFFECTS_OUTPUT"}:
                    if edge.target not in seen:
                        seen.add(edge.target)
                        impacted.add(edge.target)
                        if edge.edge_type == "AFFECTS_NODE":
                            queue.append(edge.target)
        return sorted(impacted)

    @classmethod
    def from_task_dir(cls, task_dir: str | Path) -> "VersionedLogicGraph":
        graph = cls()
        tasks: list[dict[str, Any]] = []
        for path in sorted(Path(task_dir).rglob("*.json")):
            if path.name.startswith("CHANGELOG"):
                continue
            text = path.read_text(encoding="utf-8")
            task = json.loads(text)
            if isinstance(task, dict) and task.get("task_id"):
                tasks.append(task)
                graph.add_task(task, text)
        graph.link_task_dependencies(tasks)
        return graph


def _risk_for(task: dict[str, Any]) -> str:
    label = task.get("tier_label", task.get("category", ""))
    if label in {"amendment", "regression", "regression_safety"}:
        return "high"
    if label in {"dm_lineage", "adhoc"}:
        return "medium"
    return "low"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()