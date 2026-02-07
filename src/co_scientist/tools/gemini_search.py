"""Gemini-grounded search tool for grey literature discovery.

Uses Gemini 2.0 Flash with native Google Search grounding to find
information that does not appear in traditional academic databases:
blog posts, technical reports, documentation, industry whitepapers, etc.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict

from co_scientist.llm.providers import ToolDef

logger = logging.getLogger(__name__)


class GeminiSearchTool:
    """Use Gemini 2.0 Flash with Google Search grounding."""

    def __init__(self, api_key: str | None = None) -> None:
        self._api_key = api_key or os.environ.get("GEMINI_API_KEY")

    def search(self, query: str) -> str:
        """Send a query to Gemini with Google Search grounding enabled.

        Returns the model's grounded response as plain text.
        Returns an empty string if no API key is configured or on any error.
        """
        if not self._api_key:
            logger.info("GeminiSearchTool: no API key configured, returning empty.")
            return ""

        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self._api_key)

            google_search_tool = types.Tool(
                google_search=types.GoogleSearch()
            )

            response = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=query,
                config=types.GenerateContentConfig(
                    tools=[google_search_tool],
                    temperature=0.1,
                    max_output_tokens=2048,
                ),
            )

            return response.text or ""
        except ImportError:
            logger.warning(
                "google-genai package not installed. "
                "Install with: pip install google-genai"
            )
            return ""
        except Exception as exc:
            logger.warning("Gemini grounded search failed: %s", exc)
            return ""

    def get_tool_def(self) -> ToolDef:
        """Return a ToolDef for use with LLMProvider tool-use loops."""

        def _execute(tool_input: Dict[str, Any]) -> str:
            query = tool_input.get("query", "")
            if not query:
                return "Error: 'query' is required."
            result = self.search(query)
            if not result:
                return "No results from Gemini grounded search."
            return result

        return ToolDef(
            name="gemini_search",
            description=(
                "Search the web using Gemini 2.0 Flash with Google Search "
                "grounding. Useful for finding grey literature such as blog "
                "posts, technical reports, and documentation that may not "
                "appear in academic databases."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to send to Gemini with Google Search grounding.",
                    },
                },
                "required": ["query"],
            },
            execute_fn=_execute,
        )
