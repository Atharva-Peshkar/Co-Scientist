"""Tool registry that creates and distributes tools to agents.

The registry is the single place where tool instances are created and
configured from ``Settings``.  Each agent type gets a curated subset of
tools appropriate for its role.
"""

from __future__ import annotations

import logging
from typing import Dict, List

from co_scientist.config.settings import Settings
from co_scientist.llm.providers import ToolDef
from co_scientist.tools.academic_search import AcademicSearchTool
from co_scientist.tools.gemini_search import GeminiSearchTool
from co_scientist.tools.pdf_reader import PDFReaderTool
from co_scientist.tools.web_search import WebSearchTool

logger = logging.getLogger(__name__)

# Which tools each agent type receives.
_AGENT_TOOL_MAP: Dict[str, List[str]] = {
    "generation": ["web_search", "academic_search", "read_paper_pdf"],
    "reflection": ["web_search", "academic_search", "read_paper_pdf"],
    "evolution": ["web_search", "academic_search", "read_paper_pdf"],
    "experiment_designer": ["web_search", "academic_search", "read_paper_pdf"],
    "meta_review": ["web_search", "academic_search"],
    "meta-review": ["web_search", "academic_search"],
    "experiment_designer": ["web_search", "academic_search"],
    "coding": ["web_search"],
    "prosecution": ["web_search", "academic_search"],
    "defense": ["web_search", "academic_search"],
    "verdict_tribunal": ["web_search", "academic_search"],
    "visualization": [],
    "paper_writer": [],
    "reproducibility": [],
    "ranking": [],
    "proximity": [],
}


class ToolRegistry:
    """Central registry that creates tool instances and hands them to agents."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._tools: Dict[str, ToolDef] = {}

        if not settings.search_enabled:
            logger.info("ToolRegistry: search disabled, no tools created.")
            return

        # -- Web search ------------------------------------------------
        try:
            web = WebSearchTool()
            self._tools["web_search"] = web.get_tool_def()
            logger.info("ToolRegistry: web_search enabled")
        except Exception as exc:
            logger.warning("ToolRegistry: failed to create WebSearchTool: %s", exc)

        # -- Academic search -------------------------------------------
        try:
            academic = AcademicSearchTool(
                openalex_email=settings.search_openalex_email,
                semantic_scholar_api_key=settings.search_semantic_scholar_api_key,
            )
            self._tools["academic_search"] = academic.get_tool_def()
            logger.info("ToolRegistry: academic_search enabled")
        except Exception as exc:
            logger.warning("ToolRegistry: failed to create AcademicSearchTool: %s", exc)

        # -- PDF reader ------------------------------------------------
        try:
            pdf = PDFReaderTool(max_pages=settings.search_pdf_max_pages)
            self._tools["read_paper_pdf"] = pdf.get_tool_def()
            logger.info("ToolRegistry: read_paper_pdf enabled")
        except Exception as exc:
            logger.warning("ToolRegistry: failed to create PDFReaderTool: %s", exc)

        # -- Gemini grounded search ------------------------------------
        try:
            gemini = GeminiSearchTool(api_key=settings.gemini_api_key)
            self._tools["gemini_search"] = gemini.get_tool_def()
            logger.info("ToolRegistry: gemini_search enabled")
        except Exception as exc:
            logger.warning("ToolRegistry: failed to create GeminiSearchTool: %s", exc)

    def get_tools(self) -> List[ToolDef]:
        """Return all available tools as ToolDef objects."""
        return list(self._tools.values())

    def get_tools_for_agent(self, agent_name: str) -> List[ToolDef]:
        """Return the tools appropriate for *agent_name*.

        Agent names are matched case-insensitively. Unknown agents receive
        an empty tool list.
        """
        normalized = agent_name.lower().strip().replace("-", "_")
        allowed_names = _AGENT_TOOL_MAP.get(normalized)
        if allowed_names is None:
            # Try the original with hyphens too
            allowed_names = _AGENT_TOOL_MAP.get(agent_name.lower().strip(), [])
        if not allowed_names:
            return []
        return [
            self._tools[name]
            for name in allowed_names
            if name in self._tools
        ]
