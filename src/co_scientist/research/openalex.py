"""OpenAlex API client for scholarly paper search.

Uses the free OpenAlex REST API to search for academic works and retrieve
metadata including titles, abstracts, authors, and citation counts.
"""

from __future__ import annotations

import logging
from typing import List, Optional
from uuid import uuid4

import requests

from co_scientist.models import PaperRecord, PaperSource

logger = logging.getLogger(__name__)

_BASE_URL = "https://api.openalex.org/works"
_REQUEST_TIMEOUT = 30  # seconds


class OpenAlexClient:
    """Thin wrapper around the OpenAlex REST API."""

    def __init__(self, mailto: Optional[str] = None) -> None:
        """Initialise the client.

        Parameters
        ----------
        mailto:
            E-mail address sent in the ``User-Agent`` header so that
            requests land in the OpenAlex *polite pool* (faster rate limits).
        """
        self._session = requests.Session()
        ua = "CoScientist/1.0"
        if mailto:
            ua += f" (mailto:{mailto})"
        self._session.headers.update({"User-Agent": ua})

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(self, query: str, limit: int = 20) -> List[PaperRecord]:
        """Keyword search for papers, sorted by relevance.

        Parameters
        ----------
        query:
            Free-text search string.
        limit:
            Maximum number of results (capped at 200 by OpenAlex).

        Returns
        -------
        List[PaperRecord]
        """
        params = {
            "search": query,
            "per_page": min(limit, 200),
            "sort": "relevance_score:desc",
        }
        return self._fetch(params)

    def get_seed_paper(self, topic: str) -> Optional[PaperRecord]:
        """Return the single most-cited paper for *topic*.

        Useful for seeding a literature review with a landmark paper.
        """
        params = {
            "search": topic,
            "per_page": 1,
            "sort": "cited_by_count:desc",
        }
        results = self._fetch(params)
        return results[0] if results else None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fetch(self, params: dict) -> List[PaperRecord]:
        """Execute a request against the OpenAlex API and parse results."""
        try:
            resp = self._session.get(
                _BASE_URL, params=params, timeout=_REQUEST_TIMEOUT
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.error("OpenAlex request failed: %s", exc)
            return []

        data = resp.json()
        results: List[PaperRecord] = []
        for work in data.get("results", []):
            try:
                record = self._parse_work(work)
                results.append(record)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Skipping work %s: %s",
                    work.get("id", "unknown"),
                    exc,
                )
        return results

    @staticmethod
    def _reconstruct_abstract(
        inverted_index: Optional[dict],
    ) -> str:
        """Rebuild plain-text abstract from an OpenAlex inverted index.

        The ``abstract_inverted_index`` field maps each word to a list of
        integer positions.  We invert it back to a positional list to
        reconstruct the original text.
        """
        if not inverted_index:
            return ""
        position_word: dict[int, str] = {}
        for word, positions in inverted_index.items():
            for pos in positions:
                position_word[pos] = word
        if not position_word:
            return ""
        max_pos = max(position_word.keys())
        tokens = [position_word.get(i, "") for i in range(max_pos + 1)]
        return " ".join(tokens)

    @staticmethod
    def _parse_work(work: dict) -> PaperRecord:
        """Convert an OpenAlex work JSON object into a ``PaperRecord``."""
        openalex_id = work.get("id", "")
        title = work.get("title") or "Untitled"

        # Abstract
        abstract = OpenAlexClient._reconstruct_abstract(
            work.get("abstract_inverted_index")
        )

        # Authors
        authors: List[str] = []
        for authorship in work.get("authorships", []):
            author_obj = authorship.get("author", {})
            name = author_obj.get("display_name")
            if name:
                authors.append(name)

        # Venue / host
        primary_location = work.get("primary_location") or {}
        source_obj = primary_location.get("source") or {}
        venue = source_obj.get("display_name")

        # Publication date
        published_date = work.get("publication_date")

        # URL — prefer DOI, fall back to OpenAlex landing page
        doi = work.get("doi")
        url = doi if doi else openalex_id

        # PDF URL
        best_oa = work.get("best_oa_location") or {}
        pdf_url = best_oa.get("pdf_url")

        # Citation count
        citation_count = work.get("cited_by_count")

        return PaperRecord(
            id=openalex_id or str(uuid4()),
            title=title,
            abstract=abstract,
            authors=authors,
            venue=venue,
            published_date=published_date,
            url=url,
            pdf_url=pdf_url,
            citation_count=citation_count,
            source=PaperSource.OPENALEX,
        )
