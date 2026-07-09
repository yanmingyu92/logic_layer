"""
Flat Baseline MCP Tools (ClinAgent-style)
==========================================
These tools are available to the FLAT baseline condition (Control group).
They provide document-based access to analysis logic WITHOUT graph constraints.

The key difference from graph_mcp tools:
- No Neo4j queries → reads SAP text directly
- No inheritance mechanism → must re-derive logic from scratch for ad-hoc
- No downstream impact detection → no cascade awareness
- No lens-based access control → all agents see everything
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


# =============================================================================
# Tool Schemas
# =============================================================================

class ReadSAPSectionInput(BaseModel):
    """Input schema for read_sap_section tool."""
    section_ref: str = Field(description="SAP section reference (e.g., 'Section 9.4')")


class ReadDataSpecInput(BaseModel):
    """Input schema for read_data_spec tool."""
    dataset: str = Field(description="ADaM dataset name (e.g., 'ADADAS')")


class ReadMockShellInput(BaseModel):
    """Input schema for read_mock_shell tool."""
    output_id: str = Field(description="Output identifier (e.g., 'T_14_2_1')")


# =============================================================================
# Tool Implementations
# =============================================================================

class FlatBaselineTools:
    """
    Standard document-based tools mimicking the ClinAgent approach.
    Agents read SAP text, dataset specifications, and mock shells directly.
    No graph constraints are applied.
    """

    def __init__(self, sap_path: Path, data_dir: Path, mock_shell_dir: Path):
        self.sap_path = sap_path
        self.data_dir = data_dir
        self.mock_shell_dir = mock_shell_dir
        self._sap_text = None

    @property
    def sap_text(self) -> str:
        """Lazy-load SAP text."""
        if self._sap_text is None:
            if self.sap_path.exists():
                self._sap_text = self.sap_path.read_text(encoding="utf-8")
            else:
                self._sap_text = ""
        return self._sap_text

    def read_sap_section(self, section_ref: str) -> dict[str, Any]:
        """
        Read a section of the SAP document by reference.

        Unlike the graph tool (which returns structured node properties),
        this returns RAW TEXT that the agent must parse and interpret.
        This is where flat agents are prone to hallucination.
        """
        # Simple section extraction by searching for section header
        sap = self.sap_text
        if not sap:
            return {"error": "SAP document not found", "section_ref": section_ref}

        # Find section header (simplified — real implementation would parse structure)
        section_start = sap.lower().find(section_ref.lower())
        if section_start == -1:
            return {
                "section_ref": section_ref,
                "content": "",
                "warning": f"Section '{section_ref}' not found in SAP. Agent must infer from context.",
            }

        # Extract ~2000 chars from section start
        section_text = sap[section_start:section_start + 2000]
        return {
            "section_ref": section_ref,
            "content": section_text,
            "format": "raw_text",
            "note": "This is unstructured text. You must interpret the analysis requirements.",
        }

    def read_data_spec(self, dataset: str) -> dict[str, Any]:
        """
        Read dataset specification (variable list, types, labels).

        Unlike the graph tool (which returns the exact variables needed),
        this returns ALL variables in the dataset — the agent must determine
        which ones are relevant.
        """
        # In practice, would read from define.xml or spec Excel
        # For the experiment, we provide a simplified spec
        spec_path = self.data_dir / f"{dataset.lower()}_spec.json"
        if spec_path.exists():
            import json
            return json.loads(spec_path.read_text())

        return {
            "dataset": dataset,
            "variables": [],
            "warning": f"Specification for '{dataset}' not found. Agent must infer from data.",
        }

    def read_mock_shell(self, output_id: str) -> dict[str, Any]:
        """
        Read mock shell template for output formatting.

        This is the same for both conditions — the mock shell provides
        the expected output format.
        """
        # Search for matching mock shell
        for f in self.mock_shell_dir.glob("*.rtf"):
            if output_id.lower().replace("_", "") in f.stem.lower().replace("_", ""):
                return {
                    "output_id": output_id,
                    "template_path": str(f),
                    "format": "RTF",
                }

        return {
            "output_id": output_id,
            "warning": f"Mock shell for '{output_id}' not found.",
        }
