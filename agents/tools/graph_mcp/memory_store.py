"""
In-Memory Graph Store for the Unified Analysis Logic Graph
============================================================
Replaces Neo4j with an in-memory Python dict. Loads graph data from
the Cypher seed file (pilot01_graph.cypher) at initialization.

This provides the SAME query interface as GraphMCPTools but without
requiring a running Neo4j instance. The graph IS being queried at
runtime — the only difference is the storage backend.

Usage:
    store = InMemoryGraphStore.from_cypher_seed("ontology/seed/pilot01_graph.cypher")
    tools = InMemoryGraphTools(store)
    node = tools.query_endpoint_node("DEMO_01")
    lens = tools.get_lens("EFF_PRIMARY_01", "stat")
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal


class InMemoryGraphStore:
    """
    In-memory representation of the Unified Analysis Logic Graph.
    Stores nodes by label/id and relationships as edge lists.
    """

    def __init__(self):
        self.endpoints: dict[str, dict] = {}      # endpoint_id → properties
        self.populations: dict[str, dict] = {}     # pop_id → properties
        self.variables: dict[str, dict] = {}       # var_id → properties
        self.outputs: dict[str, dict] = {}         # output_id → properties
        self.study: dict = {}

        # Relationships
        self.endpoint_population: dict[str, str] = {}   # endpoint_id → pop_id
        self.inheritance: dict[str, dict] = {}           # child_id → {parent_id, edge_props}
        self.endpoint_variables: dict[str, list] = {}    # endpoint_id → [var_ids]
        self.endpoint_outputs: dict[str, str] = {}       # endpoint_id → output_id

    @classmethod
    def from_cypher_seed(cls, cypher_path: str | Path) -> "InMemoryGraphStore":
        """Parse the Cypher seed file and build the in-memory graph."""
        store = cls()
        path = Path(cypher_path)
        if not path.exists():
            raise FileNotFoundError(f"Cypher seed not found: {path}")

        content = path.read_text(encoding="utf-8")
        store._parse_cypher(content)
        return store

    def _parse_cypher(self, content: str):
        """Parse CREATE statements from Cypher to extract nodes and relationships."""
        # Extract all CREATE blocks
        blocks = re.findall(
            r'CREATE\s*\((.*?)\)\s*;',
            content,
            re.DOTALL
        )

        for block in blocks:
            block = block.strip()
            # Skip relationship-only CREATE blocks
            if '-[' in block and ']->' in block:
                continue
            self._parse_node_block(block)

        # Parse relationships (INHERITS_FROM edges)
        self._parse_inheritance_edges(content)

        # Parse USES_POPULATION relationships
        self._parse_population_edges(content)

    def _parse_node_block(self, block: str):
        """Parse a single node CREATE block."""
        # Match pattern: var:Label { props }
        m = re.match(r'(\w+):(\w+)\s*\{(.*)\}', block, re.DOTALL)
        if not m:
            return

        var_name, label, props_str = m.group(1), m.group(2), m.group(3)
        props = self._parse_properties(props_str)

        if label == 'Study':
            self.study = props
        elif label == 'Population':
            pop_id = props.get('pop_id', '')
            self.populations[pop_id] = props
        elif label == 'AnalysisEndpoint':
            eid = props.get('endpoint_id', '')
            self.endpoints[eid] = props
        elif label == 'Variable':
            vid = props.get('var_id', '')
            self.variables[vid] = props
        elif label == 'Output':
            oid = props.get('output_id', '')
            self.outputs[oid] = props

    def _parse_properties(self, props_str: str) -> dict:
        """Parse Cypher property map into a Python dict."""
        result = {}
        # Match key: value pairs, handling arrays, strings, numbers
        # Simple line-by-line parsing
        for line in props_str.split('\n'):
            line = line.strip().rstrip(',')
            if not line or line.startswith('//'):
                continue
            if ':' not in line:
                continue

            key, _, val = line.partition(':')
            key = key.strip()
            val = val.strip().rstrip(',')

            # Skip Cypher functions
            if val.startswith('date(') or val.startswith('datetime('):
                result[key] = val
                continue

            # Array
            if val.startswith('['):
                arr_match = re.findall(r"'([^']*)'", val)
                result[key] = arr_match if arr_match else []
                continue

            # String (single-quoted)
            str_match = re.match(r"^'(.*)'$", val)
            if str_match:
                result[key] = str_match.group(1).replace("''", "'")
                continue

            # Number
            try:
                if '.' in val:
                    result[key] = float(val)
                else:
                    result[key] = int(val)
                continue
            except ValueError:
                pass

            # Boolean / other
            if val.lower() == 'true':
                result[key] = True
            elif val.lower() == 'false':
                result[key] = False
            else:
                result[key] = val

        return result

    def _parse_inheritance_edges(self, content: str):
        """Parse INHERITS_FROM relationship CREATE statements."""
        pattern = re.compile(
            r"MATCH\s*\(parent:AnalysisEndpoint\s*\{endpoint_id:\s*'(\w+)'\}\)\s*"
            r"MATCH\s*\(child:AnalysisEndpoint\s*\{endpoint_id:\s*'(\w+)'\}\)\s*"
            r"CREATE\s*\(child\)-\[:INHERITS_FROM\s*\{(.*?)\}\]->\(parent\)",
            re.DOTALL
        )
        for m in pattern.finditer(content):
            parent_id = m.group(1)
            child_id = m.group(2)
            edge_props = self._parse_properties(m.group(3))
            self.inheritance[child_id] = {
                "parent_id": parent_id,
                **edge_props
            }

    def _parse_population_edges(self, content: str):
        """Parse USES_POPULATION relationship CREATE statements."""
        pattern = re.compile(
            r"MATCH\s*\(e:AnalysisEndpoint\s*\{endpoint_id:\s*'(\w+)'\}\)\s*"
            r"MATCH\s*\(p:Population\s*\{pop_id:\s*'(\w+)'\}\)\s*"
            r"CREATE",
            re.DOTALL
        )
        for m in pattern.finditer(content):
            endpoint_id = m.group(1)
            pop_id = m.group(2)
            self.endpoint_population[endpoint_id] = pop_id


class InMemoryGraphTools:
    """
    Graph-native tools backed by an in-memory store.
    Same interface as GraphMCPTools but queries a Python dict
    instead of Neo4j. Agents call these tools at runtime.
    """

    def __init__(self, store: InMemoryGraphStore):
        self.store = store

    def query_endpoint_node(self, endpoint_id: str) -> dict[str, Any]:
        """
        Retrieve ALL properties of an AnalysisEndpoint node.
        Returns the full node including population and parent info.
        """
        if endpoint_id not in self.store.endpoints:
            return {"error": f"Endpoint '{endpoint_id}' not found in graph"}

        node = dict(self.store.endpoints[endpoint_id])

        # Add population info
        pop_id = self.store.endpoint_population.get(endpoint_id)
        if pop_id and pop_id in self.store.populations:
            node["population"] = self.store.populations[pop_id]

        # Add parent info if inherited
        if endpoint_id in self.store.inheritance:
            inh = self.store.inheritance[endpoint_id]
            parent_id = inh["parent_id"]
            if parent_id in self.store.endpoints:
                parent = self.store.endpoints[parent_id]
                node["parent"] = {
                    "endpoint_id": parent.get("endpoint_id"),
                    "name": parent.get("name"),
                    "stat_model": parent.get("stat_model"),
                }

        return node

    def get_lens(self, endpoint_id: str, lens: Literal["stat", "dm", "sp"]) -> dict[str, Any]:
        """
        Retrieve ONLY the role-specific lens properties of a node.
        - lens="stat" → stat_model, stat_covariates, stat_alpha, etc.
        - lens="dm" → dm_source_domains, dm_key_variables, etc.
        - lens="sp" → sp_adam_dataset, sp_param_cd, etc.
        """
        prefix_map = {"stat": "stat_", "dm": "dm_", "sp": "sp_"}
        prefix = prefix_map.get(lens)
        if prefix is None:
            return {"error": f"Unknown lens '{lens}'. Must be 'stat', 'dm', or 'sp'"}

        if endpoint_id not in self.store.endpoints:
            return {"error": f"Endpoint '{endpoint_id}' not found"}

        props = self.store.endpoints[endpoint_id]
        lens_props = {
            "endpoint_id": props.get("endpoint_id"),
            "name": props.get("name"),
            "category": props.get("category"),
        }
        for key, value in props.items():
            if key.startswith(prefix):
                lens_props[key] = value

        # For stat lens, also include population info
        if lens == "stat":
            pop_id = self.store.endpoint_population.get(endpoint_id)
            if pop_id and pop_id in self.store.populations:
                pop = self.store.populations[pop_id]
                lens_props["population"] = pop.get("name")
                lens_props["population_flag"] = pop.get("flag_condition")

        return lens_props

    def get_parent_logic(self, child_endpoint_id: str) -> dict[str, Any]:
        """
        Retrieve the FULL parent node logic for an ad-hoc child node.
        Returns both parent properties and inheritance edge properties.
        """
        if child_endpoint_id not in self.store.inheritance:
            return {"error": f"No parent found for '{child_endpoint_id}'. Is this a root node?"}

        inh = self.store.inheritance[child_endpoint_id]
        parent_id = inh["parent_id"]

        if parent_id not in self.store.endpoints:
            return {"error": f"Parent '{parent_id}' not found in graph"}

        parent_props = dict(self.store.endpoints[parent_id])
        child_props = dict(self.store.endpoints.get(child_endpoint_id, {}))

        return {
            "parent": parent_props,
            "inheritance": {k: v for k, v in inh.items() if k != "parent_id"},
            "child_overrides": child_props,
            "instruction": (
                "Use ALL parent properties as the base. "
                "Apply ONLY the child_overrides on top. "
                "Do NOT invent additional logic."
            ),
        }

    def get_available_endpoints(self) -> list[str]:
        """List all endpoint_ids in the graph."""
        return sorted(self.store.endpoints.keys())
