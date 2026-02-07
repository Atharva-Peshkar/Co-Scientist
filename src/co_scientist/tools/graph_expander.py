"""Citation-graph expander implementing the Seed & Expand strategy.

Given a research topic, finds the most-cited paper (the "Seed") via
OpenAlex, then expands outward through Semantic Scholar recommendations,
influential citations, and recent arXiv preprints. Results are
deduplicated and returned as PaperRecord objects ready for the pipeline.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Dict, List, Optional

from co_scientist.models import PaperRecord, PaperSource
from co_scientist.tools.academic_search import AcademicSearchTool

logger = logging.getLogger(__name__)


def _normalize_title(title: str) -> str:
    """Lowercase, strip whitespace and punctuation for dedup."""
    import re

    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def _make_paper_id(title: str, url: str) -> str:
    """Generate a deterministic short ID from title+url."""
    raw = f"{title}|{url}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _source_from_str(source_str: str) -> PaperSource:
    """Map a source string to PaperSource enum."""
    mapping = {
        "semantic_scholar": PaperSource.SEMANTIC_SCHOLAR,
        "arxiv": PaperSource.ARXIV,
        "openalex": PaperSource.OPENALEX,
    }
    return mapping.get(source_str, PaperSource.OTHER)


class GraphExpander:
    """Seed & Expand strategy for building a comprehensive paper corpus.

    Steps:
      1. OpenAlex: find top-1 paper by citation count (the Seed)
      2. Semantic Scholar: get recommended papers + influential citations
      3. arXiv: get recent preprints sorted by submission date
      4. Deduplicate by normalized title and return PaperRecord list
    """

    def __init__(
        self,
        academic_search: Optional[AcademicSearchTool] = None,
        openalex_email: str = "",
        semantic_scholar_api_key: Optional[str] = None,
    ) -> None:
        if academic_search is not None:
            self._search = academic_search
        else:
            self._search = AcademicSearchTool(
                openalex_email=openalex_email,
                semantic_scholar_api_key=semantic_scholar_api_key,
            )

    def expand(self, topic: str, max_papers: int = 100) -> List[PaperRecord]:
        """Run the full Seed & Expand pipeline for *topic*.

        Returns up to *max_papers* deduplicated PaperRecord objects.
        """
        logger.info("GraphExpander: expanding topic=%r, max_papers=%d", topic, max_papers)
        all_raw: List[Dict[str, Any]] = []

        # Step 1: OpenAlex — find the Seed
        # Use relevance sort first (top 5), then pick the one with highest citations
        # among those. This ensures topical relevance before citation importance.
        seed_paper_id: Optional[str] = None
        try:
            import time as _time
            openalex_candidates = self._search.search_openalex(
                topic, max_results=5,
            )
            if openalex_candidates:
                # Pick the most-cited among the relevance-sorted top 5
                seed = max(openalex_candidates, key=lambda p: p.get("citation_count", 0) or 0)
                all_raw.append(seed)
                logger.info(
                    "GraphExpander seed: %s (citations: %s)",
                    seed.get("title", "?"),
                    seed.get("citation_count", "?"),
                )
                # Brief delay before hitting Semantic Scholar
                _time.sleep(1)
                seed_paper_id = self._find_s2_paper_id(seed)
        except Exception as exc:
            logger.warning("GraphExpander step 1 (OpenAlex seed) failed: %s", exc)

        # Step 2: Semantic Scholar — recommendations + citations from seed
        if seed_paper_id:
            import time as _time
            try:
                recommended = self._search.get_recommended(
                    seed_paper_id, max_results=min(50, max_papers)
                )
                all_raw.extend(recommended)
                logger.info(
                    "GraphExpander: %d recommended papers from Semantic Scholar",
                    len(recommended),
                )
            except Exception as exc:
                logger.warning("GraphExpander step 2a (recommendations) failed: %s", exc)

            _time.sleep(2)  # Rate-limit protection between S2 calls

            try:
                citations = self._search.get_citations(
                    seed_paper_id, max_results=min(20, max_papers)
                )
                all_raw.extend(citations)
                logger.info(
                    "GraphExpander: %d citing papers from Semantic Scholar",
                    len(citations),
                )
            except Exception as exc:
                logger.warning("GraphExpander step 2b (citations) failed: %s", exc)
        else:
            # Fallback: keyword search on Semantic Scholar
            try:
                s2_results = self._search.search_semantic_scholar(
                    topic, max_results=min(20, max_papers)
                )
                all_raw.extend(s2_results)
                logger.info(
                    "GraphExpander: %d papers from Semantic Scholar keyword search",
                    len(s2_results),
                )
            except Exception as exc:
                logger.warning("GraphExpander step 2 (S2 fallback) failed: %s", exc)

        # Step 3: arXiv — recent preprints (use short keyword query for arXiv)
        try:
            arxiv_query = self._extract_keywords(topic, max_terms=4)
            arxiv_results = self._search.search_arxiv(
                arxiv_query, max_results=min(20, max_papers)
            )
            all_raw.extend(arxiv_results)
            logger.info(
                "GraphExpander: %d papers from arXiv",
                len(arxiv_results),
            )
        except Exception as exc:
            logger.warning("GraphExpander step 3 (arXiv) failed: %s", exc)

        # Step 4: Deduplicate and convert to PaperRecord
        records = self._deduplicate(all_raw, max_papers)
        logger.info("GraphExpander: returning %d deduplicated papers", len(records))
        return records

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_keywords(topic: str, max_terms: int = 4) -> str:
        """Extract core keywords from a topic string for APIs that need short queries."""
        import re
        stopwords = {
            "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for",
            "from", "how", "if", "in", "into", "is", "it", "of", "on", "or", "that",
            "the", "to", "use", "using", "with", "improve", "improving", "based",
            "novel", "new", "better", "toward", "towards", "method", "approach",
            "explore", "enhance", "develop", "via", "through",
        }
        tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", topic)]
        keywords = []
        for t in tokens:
            if len(t) < 3 or t in stopwords:
                continue
            if t not in keywords:
                keywords.append(t)
            if len(keywords) >= max_terms:
                break
        return " ".join(keywords) if keywords else topic

    def _find_s2_paper_id(self, paper: Dict[str, Any]) -> Optional[str]:
        """Try to find a Semantic Scholar paper ID for a paper dict.

        First checks if the paper already has a paper_id. Otherwise,
        searches Semantic Scholar by title.
        """
        if paper.get("paper_id"):
            return paper["paper_id"]
        title = paper.get("title", "")
        if not title:
            return None
        try:
            results = self._search.search_semantic_scholar(title, max_results=1)
            if results:
                return results[0].get("paper_id")
        except Exception as exc:
            logger.debug("Could not find S2 paper ID for %r: %s", title, exc)
        return None

    @staticmethod
    def _deduplicate(
        raw_papers: List[Dict[str, Any]], max_papers: int
    ) -> List[PaperRecord]:
        """Deduplicate by normalized title, convert to PaperRecord."""
        seen_titles: set[str] = set()
        records: List[PaperRecord] = []

        for p in raw_papers:
            title = p.get("title", "")
            if not title:
                continue
            norm = _normalize_title(title)
            if norm in seen_titles:
                continue
            seen_titles.add(norm)

            authors = p.get("authors", [])
            if isinstance(authors, list):
                authors = [str(a) for a in authors]
            else:
                authors = []

            url = p.get("url", "")
            source_str = p.get("source", "other")
            published = p.get("published_date") or (
                str(p["year"]) if p.get("year") else None
            )

            records.append(
                PaperRecord(
                    id=_make_paper_id(title, url),
                    title=title,
                    abstract=p.get("abstract", ""),
                    authors=authors,
                    url=url,
                    published_date=published,
                    source=_source_from_str(source_str),
                )
            )
            if len(records) >= max_papers:
                break

        return records
