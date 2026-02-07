"""Web search tool using DuckDuckGo.

Provides general-purpose web search for agents that need to find
information beyond the academic literature (blog posts, documentation,
news articles, etc.).
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List

from co_scientist.llm.providers import ToolDef

logger = logging.getLogger(__name__)


class WebSearchTool:
    """DuckDuckGo-based web search with exponential backoff."""

    def search(self, query: str, max_results: int = 8) -> List[Dict[str, str]]:
        """Run a web search and return a list of results.

        Each result is a dict with keys: title, url, snippet.
        Returns an empty list on timeout or after exhausting retries.
        """
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS

        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                ddgs = DDGS()
                raw = list(ddgs.text(query, max_results=max_results))
                results: List[Dict[str, str]] = []
                for item in raw:
                    results.append({
                        "title": item.get("title", ""),
                        "url": item.get("href", item.get("link", "")),
                        "snippet": item.get("body", item.get("snippet", "")),
                    })
                return results
            except Exception as exc:
                last_exc = exc
                exc_str = str(exc).lower()
                if "ratelimit" in exc_str or "rate" in exc_str or "429" in exc_str:
                    wait = 2 ** attempt
                    logger.warning(
                        "DuckDuckGo rate limit hit (attempt %d/3), backing off %ds",
                        attempt + 1,
                        wait,
                    )
                    time.sleep(wait)
                    continue
                if "timeout" in exc_str or "timed out" in exc_str:
                    logger.warning("DuckDuckGo search timed out for query: %s", query)
                    return []
                # Unknown error — log and retry with backoff
                logger.warning(
                    "DuckDuckGo search error (attempt %d/3): %s", attempt + 1, exc
                )
                time.sleep(2 ** attempt)

        logger.error("DuckDuckGo search failed after 3 retries: %s", last_exc)
        return []

    def get_tool_def(self) -> ToolDef:
        """Return a ToolDef for use with LLMProvider tool-use loops."""

        def _execute(tool_input: Dict[str, Any]) -> str:
            query = tool_input.get("query", "")
            max_results = tool_input.get("max_results", 8)
            if not query:
                return "Error: 'query' is required."
            results = self.search(query, max_results=max_results)
            if not results:
                return "No results found."
            lines: List[str] = []
            for r in results:
                lines.append(
                    f"Title: {r['title']}\n"
                    f"URL: {r['url']}\n"
                    f"Snippet: {r['snippet']}\n---"
                )
            return "\n".join(lines)

        return ToolDef(
            name="web_search",
            description=(
                "Search the web using DuckDuckGo. Returns titles, URLs, and "
                "snippets for the top results. Use this for general information, "
                "blog posts, documentation, and news."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query string.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results to return (default 8).",
                    },
                },
                "required": ["query"],
            },
            execute_fn=_execute,
        )
