"""Academic literature search combining Semantic Scholar, arXiv, and OpenAlex.

This tool gives agents access to the scientific literature across three
complementary sources:
  - Semantic Scholar: high-quality metadata, citation graphs, recommendations
  - arXiv: preprints sorted by submission date for cutting-edge work
  - OpenAlex: broad open-access bibliometric data with inverted-index abstracts
"""

from __future__ import annotations

import logging
import urllib.parse
from typing import Any, Dict, List, Optional

import requests

from co_scientist.llm.providers import ToolDef
from co_scientist.utils.resilience import RateLimiter, retry_with_backoff

logger = logging.getLogger(__name__)

_VALID_SOURCES = {"semantic_scholar", "arxiv", "openalex"}


class AcademicSearchTool:
    """Unified academic search across Semantic Scholar, arXiv, and OpenAlex."""

    def __init__(
        self,
        openalex_email: str = "",
        semantic_scholar_api_key: Optional[str] = None,
    ) -> None:
        self._openalex_email = openalex_email
        self._s2_api_key = semantic_scholar_api_key

        # Per-source rate limiters
        self._s2_limiter = RateLimiter(requests_per_second=1.0, burst_size=1)
        self._arxiv_limiter = RateLimiter(requests_per_second=1.0 / 3.0, burst_size=1)  # 1 req/3s
        self._openalex_limiter = RateLimiter(requests_per_second=10.0, burst_size=10)

    # ------------------------------------------------------------------
    # Semantic Scholar
    # ------------------------------------------------------------------

    def search_semantic_scholar(
        self, query: str, max_results: int = 10
    ) -> List[Dict[str, Any]]:
        """Keyword search via Semantic Scholar API."""
        try:
            from semanticscholar import SemanticScholar

            self._s2_limiter.acquire()
            sch = SemanticScholar(api_key=self._s2_api_key) if self._s2_api_key else SemanticScholar()
            results = sch.search_paper(
                query,
                limit=max_results,
                fields=["title", "abstract", "authors", "url", "year", "citationCount", "externalIds"],
            )
            papers: List[Dict[str, Any]] = []
            for paper in results[:max_results]:
                authors = []
                if paper.authors:
                    authors = [a.get("name", str(a)) if isinstance(a, dict) else str(a) for a in paper.authors]
                papers.append({
                    "title": paper.title or "",
                    "authors": authors,
                    "abstract": paper.abstract or "",
                    "url": paper.url or "",
                    "year": getattr(paper, "year", None),
                    "citation_count": getattr(paper, "citationCount", 0),
                    "paper_id": paper.paperId if hasattr(paper, "paperId") else "",
                    "source": "semantic_scholar",
                })
            return papers
        except Exception as exc:
            logger.warning("Semantic Scholar search failed: %s", exc)
            return []

    def get_recommended(
        self, paper_id: str, max_results: int = 50
    ) -> List[Dict[str, Any]]:
        """Get recommended papers for a given Semantic Scholar paper ID."""
        try:
            from semanticscholar import SemanticScholar

            self._s2_limiter.acquire()
            sch = SemanticScholar(api_key=self._s2_api_key) if self._s2_api_key else SemanticScholar()
            results = sch.get_recommended_papers(
                paper_id,
                limit=max_results,
                fields=["title", "abstract", "authors", "url", "year", "citationCount"],
            )
            papers: List[Dict[str, Any]] = []
            for paper in results[:max_results]:
                authors = []
                if paper.authors:
                    authors = [a.get("name", str(a)) if isinstance(a, dict) else str(a) for a in paper.authors]
                papers.append({
                    "title": paper.title or "",
                    "authors": authors,
                    "abstract": paper.abstract or "",
                    "url": paper.url or "",
                    "year": getattr(paper, "year", None),
                    "citation_count": getattr(paper, "citationCount", 0),
                    "paper_id": paper.paperId if hasattr(paper, "paperId") else "",
                    "source": "semantic_scholar",
                })
            return papers
        except Exception as exc:
            logger.warning("Semantic Scholar recommendations failed for %s: %s", paper_id, exc)
            return []

    def get_citations(
        self, paper_id: str, max_results: int = 20
    ) -> List[Dict[str, Any]]:
        """Get influential citing papers for a given Semantic Scholar paper ID."""
        try:
            from semanticscholar import SemanticScholar

            self._s2_limiter.acquire()
            sch = SemanticScholar(api_key=self._s2_api_key) if self._s2_api_key else SemanticScholar()
            paper = sch.get_paper(
                paper_id,
                fields=["citations", "citations.title", "citations.abstract",
                         "citations.authors", "citations.url", "citations.year",
                         "citations.citationCount"],
            )
            citations_raw = getattr(paper, "citations", []) or []
            # Sort by citation count (most-cited first) as a proxy for influence
            ordered = sorted(
                citations_raw,
                key=lambda c: getattr(c, "citationCount", 0) or 0,
                reverse=True,
            )

            papers: List[Dict[str, Any]] = []
            for cit in ordered[:max_results]:
                authors = []
                if cit.authors:
                    authors = [a.get("name", str(a)) if isinstance(a, dict) else str(a) for a in cit.authors]
                papers.append({
                    "title": cit.title or "",
                    "authors": authors,
                    "abstract": cit.abstract or "",
                    "url": cit.url or "",
                    "year": getattr(cit, "year", None),
                    "citation_count": getattr(cit, "citationCount", 0),
                    "paper_id": cit.paperId if hasattr(cit, "paperId") else "",
                    "source": "semantic_scholar",
                })
            return papers
        except Exception as exc:
            logger.warning("Semantic Scholar citations failed for %s: %s", paper_id, exc)
            return []

    # ------------------------------------------------------------------
    # arXiv
    # ------------------------------------------------------------------

    def search_arxiv(
        self, query: str, max_results: int = 10
    ) -> List[Dict[str, Any]]:
        """Search arXiv via the Atom API, sorted by submission date."""
        try:
            import feedparser

            self._arxiv_limiter.acquire()

            encoded_query = urllib.parse.quote(query)
            url = (
                f"http://export.arxiv.org/api/query"
                f"?search_query=all:{encoded_query}"
                f"&start=0&max_results={max_results}"
                f"&sortBy=submittedDate&sortOrder=descending"
            )
            feed = feedparser.parse(url)
            papers: List[Dict[str, Any]] = []
            for entry in feed.entries[:max_results]:
                authors = [a.get("name", "") for a in entry.get("authors", [])]
                # Prefer the abstract link or the main link
                link = ""
                for lnk in entry.get("links", []):
                    if lnk.get("type") == "text/html":
                        link = lnk.get("href", "")
                        break
                if not link:
                    link = entry.get("link", "")
                papers.append({
                    "title": entry.get("title", "").replace("\n", " ").strip(),
                    "authors": authors,
                    "abstract": entry.get("summary", "").replace("\n", " ").strip(),
                    "url": link,
                    "year": entry.get("published", "")[:4] if entry.get("published") else None,
                    "published_date": entry.get("published", ""),
                    "source": "arxiv",
                })
            return papers
        except Exception as exc:
            logger.warning("arXiv search failed: %s", exc)
            return []

    # ------------------------------------------------------------------
    # OpenAlex
    # ------------------------------------------------------------------

    def search_openalex(
        self, query: str, max_results: int = 10
    ) -> List[Dict[str, Any]]:
        """Search OpenAlex works API."""
        try:
            self._openalex_limiter.acquire()
            params: Dict[str, Any] = {
                "search": query,
                "per_page": max_results,
            }
            if self._openalex_email:
                params["mailto"] = self._openalex_email

            resp = self._get_with_retry(
                "https://api.openalex.org/works",
                params=params,
                timeout=15,
            )
            data = resp.json()

            papers: List[Dict[str, Any]] = []
            for work in data.get("results", [])[:max_results]:
                abstract = self._reconstruct_abstract(
                    work.get("abstract_inverted_index")
                )
                authorships = work.get("authorships", [])
                authors = [
                    a.get("author", {}).get("display_name", "")
                    for a in authorships
                    if a.get("author", {}).get("display_name")
                ]
                year = work.get("publication_year")
                url = work.get("doi") or work.get("id", "")
                if url and url.startswith("https://doi.org/"):
                    pass  # already a full URL
                elif url and not url.startswith("http"):
                    url = f"https://openalex.org/works/{url}"
                papers.append({
                    "title": work.get("title", "") or "",
                    "authors": authors,
                    "abstract": abstract,
                    "url": url,
                    "year": year,
                    "citation_count": work.get("cited_by_count", 0),
                    "openalex_id": work.get("id", ""),
                    "source": "openalex",
                })
            return papers
        except Exception as exc:
            logger.warning("OpenAlex search failed: %s", exc)
            return []

    def search_openalex_sorted(
        self, query: str, max_results: int = 10, sort: str = "cited_by_count:desc"
    ) -> List[Dict[str, Any]]:
        """Search OpenAlex with custom sorting (e.g. by citation count)."""
        try:
            self._openalex_limiter.acquire()
            params: Dict[str, Any] = {
                "search": query,
                "per_page": max_results,
                "sort": sort,
            }
            if self._openalex_email:
                params["mailto"] = self._openalex_email

            resp = self._get_with_retry(
                "https://api.openalex.org/works",
                params=params,
                timeout=15,
            )
            data = resp.json()

            papers: List[Dict[str, Any]] = []
            for work in data.get("results", [])[:max_results]:
                abstract = self._reconstruct_abstract(
                    work.get("abstract_inverted_index")
                )
                authorships = work.get("authorships", [])
                authors = [
                    a.get("author", {}).get("display_name", "")
                    for a in authorships
                    if a.get("author", {}).get("display_name")
                ]
                year = work.get("publication_year")
                url = work.get("doi") or work.get("id", "")
                if url and url.startswith("https://doi.org/"):
                    pass
                elif url and not url.startswith("http"):
                    url = f"https://openalex.org/works/{url}"
                papers.append({
                    "title": work.get("title", "") or "",
                    "authors": authors,
                    "abstract": abstract,
                    "url": url,
                    "year": year,
                    "citation_count": work.get("cited_by_count", 0),
                    "openalex_id": work.get("id", ""),
                    "source": "openalex",
                })
            return papers
        except Exception as exc:
            logger.warning("OpenAlex sorted search failed: %s", exc)
            return []

    # ------------------------------------------------------------------
    # Unified search
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        sources: Optional[List[str]] = None,
        max_results_per_source: int = 5,
    ) -> str:
        """Search across academic sources and return formatted text results."""
        if sources is None:
            sources = list(_VALID_SOURCES)
        sources = [s for s in sources if s in _VALID_SOURCES]
        if not sources:
            sources = list(_VALID_SOURCES)

        all_results: List[Dict[str, Any]] = []
        for source in sources:
            if source == "semantic_scholar":
                all_results.extend(
                    self.search_semantic_scholar(query, max_results=max_results_per_source)
                )
            elif source == "arxiv":
                all_results.extend(
                    self.search_arxiv(query, max_results=max_results_per_source)
                )
            elif source == "openalex":
                all_results.extend(
                    self.search_openalex(query, max_results=max_results_per_source)
                )

        if not all_results:
            return "No academic papers found."

        lines: List[str] = []
        for r in all_results:
            authors_str = ", ".join(r.get("authors", [])[:5])
            if len(r.get("authors", [])) > 5:
                authors_str += " et al."
            abstract = r.get("abstract", "")
            if len(abstract) > 500:
                abstract = abstract[:500] + "..."
            lines.append(
                f"Title: {r.get('title', 'Untitled')}\n"
                f"Authors: {authors_str}\n"
                f"Abstract: {abstract}\n"
                f"URL: {r.get('url', '')}\n"
                f"Source: {r.get('source', 'unknown')}\n---"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # ToolDef
    # ------------------------------------------------------------------

    def get_tool_def(self) -> ToolDef:
        """Return a ToolDef for use with LLMProvider tool-use loops."""

        def _execute(tool_input: Dict[str, Any]) -> str:
            query = tool_input.get("query", "")
            if not query:
                return "Error: 'query' is required."
            sources = tool_input.get("sources", None)
            max_results_per_source = tool_input.get("max_results_per_source", 5)
            return self.search(
                query,
                sources=sources,
                max_results_per_source=max_results_per_source,
            )

        return ToolDef(
            name="academic_search",
            description=(
                "Search academic literature across Semantic Scholar, arXiv, and "
                "OpenAlex. Returns paper titles, authors, abstracts, and URLs. "
                "Use this for finding scientific papers, understanding the state "
                "of the art, and identifying research gaps."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The academic search query.",
                    },
                    "sources": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["semantic_scholar", "arxiv", "openalex"],
                        },
                        "description": (
                            "Which academic sources to search. "
                            "Defaults to all three if omitted."
                        ),
                    },
                    "max_results_per_source": {
                        "type": "integer",
                        "description": "Maximum results per source (default 5).",
                    },
                },
                "required": ["query"],
            },
            execute_fn=_execute,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @retry_with_backoff(max_retries=3, base_delay=2.0, max_delay=30.0)
    def _get_with_retry(self, url: str, params: Dict[str, Any], timeout: int = 15) -> requests.Response:
        """HTTP GET with retry on 429 / 5xx."""
        resp = requests.get(url, params=params, timeout=timeout)
        if resp.status_code == 429 or resp.status_code >= 500:
            resp.raise_for_status()
        resp.raise_for_status()
        return resp

    @staticmethod
    def _reconstruct_abstract(
        inverted_index: Optional[Dict[str, List[int]]],
    ) -> str:
        """Reconstruct an abstract from an OpenAlex inverted index."""
        if not inverted_index:
            return ""
        try:
            word_positions: List[tuple[int, str]] = []
            for word, positions in inverted_index.items():
                for pos in positions:
                    word_positions.append((pos, word))
            word_positions.sort(key=lambda x: x[0])
            return " ".join(w for _, w in word_positions)
        except Exception:
            return ""
