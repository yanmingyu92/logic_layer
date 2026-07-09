"""
Graph-Native MCP Tools for the Unified Analysis Logic Graph
=============================================================
These tools are ONLY available to the graph-constrained condition (Test group).
The flat baseline condition uses standard_tools.py instead.

Tools:
1. query_endpoint_node — Retrieve full node properties from Neo4j
2. get_lens — Retrieve role-specific lens (STAT, DM, or SP)
3. get_parent_logic — Retrieve inherited logic for ad-hoc requests
4. flag_downstream_impact — Check cascade effects of node changes
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


# =============================================================================
# Tool Schemas (Pydantic models for LangGraph tool binding)
# =============================================================================

class QueryEndpointNodeInput(BaseModel):
    """Input schema for query_endpoint_node tool."""
    endpoint_id: str = Field(description="The endpoint_id to query (e.g., 'EFF_PRIMARY_01')")


class GetLensInput(BaseModel):
    """Input schema for get_lens tool."""
    endpoint_id: str = Field(description="The endpoint_id to query")
    lens: Literal["stat", "dm", "sp"] = Field(description="Which lens to retrieve: 'stat', 'dm', or 'sp'")


class GetParentLogicInput(BaseModel):
    """Input schema for get_parent_logic tool."""
    child_endpoint_id: str = Field(description="The ad-hoc child endpoint_id")


class FlagDownstreamImpactInput(BaseModel):
    """Input schema for flag_downstream_impact tool."""
    endpoint_id: str = Field(description="The parent endpoint_id that changed")
    changed_property: str = Field(description="The property that was modified (e.g., 'stat_model')")


# =============================================================================
# Tool Implementations
# =============================================================================

class GraphMCPTools:
    """
    Graph-native MCP tools that query Neo4j for analysis logic.
    These tools enforce deterministic access to the Logic Graph —
    agents CANNOT invent analysis logic, they must query it.
    """

    def __init__(self, neo4j_driver):
        self.driver = neo4j_driver

    def query_endpoint_node(self, endpoint_id: str) -> dict[str, Any]:
        """
        Retrieve ALL properties of an AnalysisEndpoint node.
        Returns the full node including STAT, DM, and SP lens properties.

        This is the primary tool for agents to understand what analysis to perform.
        """
        query = """
        MATCH (e:AnalysisEndpoint {endpoint_id: $endpoint_id})
        OPTIONAL MATCH (e)-[:USES_POPULATION]->(p:Population)
        OPTIONAL MATCH (e)-[:REQUIRES_VARIABLE]->(v:Variable)
        OPTIONAL MATCH (e)-[:PRODUCES]->(o:Output)
        OPTIONAL MATCH (e)-[:INHERITS_FROM]->(parent:AnalysisEndpoint)
        RETURN e {.*,
            population: p {.*},
            variables: collect(DISTINCT v {.*}),
            outputs: collect(DISTINCT o {.*}),
            parent: parent {.endpoint_id, .name, .stat_model}
        } AS node
        """
        with self.driver.session() as session:
            result = session.run(query, endpoint_id=endpoint_id)
            record = result.single()
            if record is None:
                return {"error": f"Endpoint '{endpoint_id}' not found in graph"}
            return dict(record["node"])

    def get_lens(self, endpoint_id: str, lens: str) -> dict[str, Any]:
        """
        Retrieve ONLY the role-specific lens properties of a node.

        - lens="stat" → stat_model, stat_covariates, stat_alpha, etc.
        - lens="dm" → dm_source_domains, dm_key_variables, dm_missing_handling, etc.
        - lens="sp" → sp_adam_dataset, sp_param_cd, sp_analysis_var, etc.

        This enables role-based access control — AI-STAT sees STAT lens,
        AI-DM sees DM lens, AI-SP sees SP lens.
        """
        prefix_map = {
            "stat": "stat_",
            "dm": "dm_",
            "sp": "sp_",
        }
        prefix = prefix_map.get(lens)
        if prefix is None:
            return {"error": f"Unknown lens '{lens}'. Must be 'stat', 'dm', or 'sp'"}

        query = """
        MATCH (e:AnalysisEndpoint {endpoint_id: $endpoint_id})
        RETURN e {.*} AS props
        """
        with self.driver.session() as session:
            result = session.run(query, endpoint_id=endpoint_id)
            record = result.single()
            if record is None:
                return {"error": f"Endpoint '{endpoint_id}' not found"}

            props = dict(record["props"])
            # Filter to only lens-specific properties + core identifiers
            lens_props = {
                "endpoint_id": props.get("endpoint_id"),
                "name": props.get("name"),
                "category": props.get("category"),
            }
            for key, value in props.items():
                if key.startswith(prefix):
                    lens_props[key] = value
            return lens_props

    def get_parent_logic(self, child_endpoint_id: str) -> dict[str, Any]:
        """
        Retrieve the FULL parent node logic for an ad-hoc child node.
        Returns both the parent's properties and the INHERITS_FROM edge
        properties (which specify what was inherited and what is delta).

        This is the KEY TOOL for ad-hoc inheritance:
        - The child inherits ALL parent properties
        - The child ONLY stores the delta (the override)
        """
        query = """
        MATCH (child:AnalysisEndpoint {endpoint_id: $child_id})
              -[r:INHERITS_FROM]->(parent:AnalysisEndpoint)
        RETURN parent {.*} AS parent_props,
               r {.*} AS inheritance_edge,
               child {.*} AS child_props
        """
        with self.driver.session() as session:
            result = session.run(query, child_id=child_endpoint_id)
            record = result.single()
            if record is None:
                return {"error": f"No parent found for '{child_endpoint_id}'. Is this a root node?"}

            return {
                "parent": dict(record["parent_props"]),
                "inheritance": dict(record["inheritance_edge"]),
                "child_overrides": dict(record["child_props"]),
                "instruction": (
                    "Use ALL parent properties as the base. "
                    "Apply ONLY the child_overrides on top. "
                    "Do NOT invent additional logic."
                ),
            }

    def flag_downstream_impact(self, endpoint_id: str, changed_property: str) -> dict[str, Any]:
        """
        Detect all downstream nodes that would be affected if a property
        of the given endpoint changes.

        This implements the CASCADE DETECTION for CC-08 (SAP amendment).
        When a parent node's stat_model changes, all children that inherit
        stat_model are automatically flagged as needing re-derivation.
        """
        query = """
        MATCH (parent:AnalysisEndpoint {endpoint_id: $endpoint_id})
              <-[r:INHERITS_FROM]-(child:AnalysisEndpoint)
        WHERE $changed_property IN r.inherited_properties
        RETURN child.endpoint_id AS child_id,
               child.name AS child_name,
               child.state AS current_state,
               r.inherited_properties AS inherited_props,
               r.delta AS delta_description
        """
        with self.driver.session() as session:
            result = session.run(
                query,
                endpoint_id=endpoint_id,
                changed_property=changed_property,
            )
            affected = []
            for record in result:
                affected.append({
                    "endpoint_id": record["child_id"],
                    "name": record["child_name"],
                    "current_state": record["current_state"],
                    "inherited_properties": record["inherited_props"],
                    "delta": record["delta_description"],
                    "action_required": "RE-DERIVE: Parent property changed",
                })

            return {
                "parent_endpoint_id": endpoint_id,
                "changed_property": changed_property,
                "n_affected": len(affected),
                "affected_nodes": affected,
                "warning": (
                    f"Changing '{changed_property}' on '{endpoint_id}' affects "
                    f"{len(affected)} downstream node(s). All must be re-derived."
                    if affected
                    else f"No downstream nodes affected by '{changed_property}' change."
                ),
            }
