from __future__ import annotations

import logging
import re
import time
import xml.etree.ElementTree as ET
from typing import List

import requests

from co_scientist.models import PaperRecord, PaperSource

logger = logging.getLogger(__name__)


class ResearchIngestionService:
    _STOPWORDS = {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do",
        "does", "for", "from", "if", "in", "into", "is", "it", "must",
        "of", "on", "or", "that", "the", "to", "under", "use", "uses",
        "using", "with", "how", "what", "which", "who", "why", "when",
        "about", "also", "been", "being", "but", "could", "did", "each",
        "few", "had", "has", "have", "her", "here", "him", "his", "its",
        "may", "more", "most", "new", "not", "now", "only", "our", "out",
        "own", "should", "some", "such", "than", "their", "them", "then",
        "there", "these", "they", "this", "those", "through", "very",
        "was", "were", "will", "would", "your",
        # Task-specific noise (leftover from old experiment prompts)
        "experiment", "final", "find", "json", "line", "output", "prints",
        "reports", "seed", "stdout", "strict",
        # Research noise words
        "approach", "based", "better", "develop", "developing", "enable",
        "enhance", "enhancing", "explore", "exploring", "improve",
        "improving", "investigate", "investigating", "method", "methods",
        "novel", "propose", "proposed", "study", "toward", "towards",
    }

    def __init__(self, timeout_sec: int = 20) -> None:
        self.timeout_sec = timeout_sec

    def ingest(self, query: str, limit_per_source: int = 20) -> List[PaperRecord]:
        papers: List[PaperRecord] = []
        papers.extend(self._from_arxiv(query, limit_per_source))
        papers.extend(self._from_semantic_scholar(query, limit_per_source))
        papers.extend(self._from_openreview(query, limit_per_source))
        papers.extend(self._from_pmlr(query, limit_per_source))
        papers.extend(self._from_cvf(query, limit_per_source))
        papers.extend(self._from_openalex(query, limit_per_source))
        return self._dedupe(papers)

    def _from_arxiv(self, query: str, limit: int) -> List[PaperRecord]:
        terms = self._keywords(query, max_terms=6)
        if len(terms) >= 3:
            # Use 2 core terms with AND, rest with OR for broader matching
            core = "+AND+".join([f"all:{t}" for t in terms[:2]])
            extra = "+OR+".join([f"all:{t}" for t in terms[2:]])
            search_query = f"({core})+AND+({extra})"
        elif terms:
            search_query = "+AND+".join([f"all:{t}" for t in terms])
        else:
            search_query = "all:" + requests.utils.quote(query)
        url = (
            "http://export.arxiv.org/api/query?search_query="
            + search_query
            + f"&start=0&max_results={limit}&sortBy=submittedDate&sortOrder=descending"
        )
        try:
            r = requests.get(url, timeout=self.timeout_sec)
            r.raise_for_status()
            root = ET.fromstring(r.text)
        except Exception as exc:
            logger.warning("arXiv ingestion failed: %s", exc)
            return []

        ns = {"atom": "http://www.w3.org/2005/Atom"}
        items: List[PaperRecord] = []
        for entry in root.findall("atom:entry", ns):
            item_id = entry.findtext("atom:id", default="", namespaces=ns)
            title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
            summary = (entry.findtext("atom:summary", default="", namespaces=ns) or "").strip()
            published = entry.findtext("atom:published", default=None, namespaces=ns)
            authors = [a.findtext("atom:name", default="", namespaces=ns) for a in entry.findall("atom:author", ns)]
            if not title:
                continue
            items.append(
                PaperRecord(
                    id=item_id or title,
                    title=title,
                    abstract=summary,
                    authors=[a for a in authors if a],
                    venue="arXiv",
                    published_date=published,
                    url=item_id,
                    source=PaperSource.ARXIV,
                )
            )
        return items

    def _from_openreview(self, query: str, limit: int) -> List[PaperRecord]:
        # Use the OpenReview v2 API which supports proper full-text search.
        url = "https://api2.openreview.net/notes/search"
        terms = self._keywords(query, max_terms=5)
        search_query = " ".join(terms) if terms else query
        params = {"query": search_query, "limit": limit}
        try:
            payload = None
            headers = {"User-Agent": "co-scientist/0.1 (+https://github.com/Atharva-Peshkar/Co-Scientist)"}
            for attempt in range(5):
                r = requests.get(url, params=params, headers=headers, timeout=self.timeout_sec)
                if r.status_code == 429 and attempt < 4:
                    wait = 3 * (2 ** attempt)  # 3, 6, 12, 24 seconds
                    logger.info("OpenReview rate limited, retrying in %ds (attempt %d/5)", wait, attempt + 1)
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                payload = r.json()
                break
        except Exception as exc:
            logger.warning("OpenReview ingestion failed: %s", exc)
            return []

        notes = payload.get("notes", []) if isinstance(payload, dict) else []
        by_forum: dict = {}
        for note in notes:
            if not isinstance(note, dict):
                continue
            forum = str(note.get("forum") or note.get("id") or "").strip()
            if not forum or forum in by_forum:
                continue
            content = note.get("content", {})
            if not isinstance(content, dict):
                continue
            # v2 API wraps values in {"value": ...}
            title_raw = content.get("title", "")
            title = str(title_raw.get("value") if isinstance(title_raw, dict) else title_raw or "").strip()
            abstract_raw = content.get("abstract", "")
            abstract = str(abstract_raw.get("value") if isinstance(abstract_raw, dict) else abstract_raw or "").strip()
            authors_raw = content.get("authors", [])
            if isinstance(authors_raw, dict):
                authors_raw = authors_raw.get("value", [])
            authors = [str(a) for a in (authors_raw if isinstance(authors_raw, list) else []) if str(a).strip()]
            venue_raw = content.get("venue", "OpenReview")
            venue = str(venue_raw.get("value") if isinstance(venue_raw, dict) else venue_raw or "OpenReview").strip()
            if not title:
                continue
            by_forum[forum] = PaperRecord(
                id=forum,
                title=title,
                abstract=abstract,
                authors=authors,
                venue=venue,
                published_date=None,
                url=f"https://openreview.net/forum?id={forum}",
                source=PaperSource.OPENREVIEW,
            )
            if len(by_forum) >= limit:
                break

        return list(by_forum.values())

    def _from_semantic_scholar(self, query: str, limit: int) -> List[PaperRecord]:
        url = "https://api.semanticscholar.org/graph/v1/paper/search"
        terms = self._keywords(query, max_terms=6)
        search = " ".join(terms) if terms else query
        params = {
            "query": search,
            "limit": limit,
            "fields": "title,abstract,authors,venue,year,url",
        }
        try:
            payload = None
            headers = {"User-Agent": "co-scientist/0.1 (+https://github.com/Atharva-Peshkar/Co-Scientist)"}
            for attempt in range(4):
                r = requests.get(url, params=params, headers=headers, timeout=self.timeout_sec)
                if r.status_code == 429 and attempt < 3:
                    time.sleep(2**attempt)
                    continue
                r.raise_for_status()
                payload = r.json()
                break
        except Exception as exc:
            logger.warning("Semantic Scholar ingestion failed: %s", exc)
            return []

        data = payload.get("data", []) if isinstance(payload, dict) else []
        items: List[PaperRecord] = []
        for paper in data:
            if not isinstance(paper, dict):
                continue
            paper_id = str(paper.get("paperId") or "").strip()
            title = str(paper.get("title") or "").strip()
            if not title:
                continue
            abstract = str(paper.get("abstract") or "")
            authors_payload = paper.get("authors") if isinstance(paper.get("authors"), list) else []
            authors = [str(a.get("name")) for a in authors_payload if isinstance(a, dict) and a.get("name")]
            venue = str(paper.get("venue") or "Semantic Scholar").strip()
            year = paper.get("year")
            published_date = str(year) if isinstance(year, int) else None
            url_value = str(paper.get("url") or "").strip() or None
            items.append(
                PaperRecord(
                    id=paper_id or title,
                    title=title,
                    abstract=abstract,
                    authors=authors,
                    venue=venue,
                    published_date=published_date,
                    url=url_value,
                    source=PaperSource.SEMANTIC_SCHOLAR,
                )
            )
        return items

    def _from_pmlr(self, query: str, limit: int) -> List[PaperRecord]:
        # Search recent PMLR volumes (ICML, AISTATS, etc.) for matching papers.
        # The homepage only lists volume names; individual papers are on volume pages.
        # We search the 3 most recent large volumes.
        _RECENT_VOLUMES = ["v235", "v238", "v234"]  # ICML 2024, AISTATS 2024, ICML 2023
        terms = set(self._keywords(query, max_terms=6))
        if not terms:
            return []

        items: List[PaperRecord] = []
        for vol in _RECENT_VOLUMES:
            if len(items) >= limit:
                break
            url = f"https://proceedings.mlr.press/{vol}/"
            try:
                r = requests.get(url, timeout=self.timeout_sec)
                r.raise_for_status()
            except Exception as exc:
                logger.warning("PMLR volume %s fetch failed: %s", vol, exc)
                continue
            # Papers are in: <p class="title">Paper Title Here</p>
            paper_titles = re.findall(r'<p class="title">\s*([^<]+?)\s*</p>', r.text)
            for title in paper_titles:
                title = title.strip()
                if not title:
                    continue
                title_lower = title.lower()
                # Match if at least 2 keywords appear in the title
                matches = sum(1 for t in terms if t in title_lower)
                if matches >= 2:
                    items.append(
                        PaperRecord(
                            id=f"pmlr-{vol}-{title[:40]}",
                            title=title,
                            abstract="",
                            authors=[],
                            venue=f"PMLR {vol}",
                            published_date=None,
                            url=f"https://proceedings.mlr.press/{vol}/",
                            source=PaperSource.PMLR,
                        )
                    )
                    if len(items) >= limit:
                        break
        return items

    def _from_cvf(self, query: str, limit: int) -> List[PaperRecord]:
        # Search recent CVF conference pages (CVPR, ICCV, ECCV) for matching papers.
        # Paper titles are in: <dt class="ptitle"><br><a href="...">Title</a></dt>
        # ECCV is hosted on ecva.net, not CVF. Only include CVF-hosted conferences.
        _RECENT_CONFS = ["CVPR2025", "CVPR2024", "ICCV2023"]
        terms = set(self._keywords(query, max_terms=6))
        if not terms:
            return []

        items: List[PaperRecord] = []
        for conf in _RECENT_CONFS:
            if len(items) >= limit:
                break
            url = f"https://openaccess.thecvf.com/{conf}?day=all"
            try:
                r = requests.get(url, timeout=30)  # These pages are large (~7MB)
                r.raise_for_status()
            except Exception as exc:
                logger.warning("CVF %s fetch failed: %s", conf, exc)
                continue
            # Pattern: <dt class="ptitle"><br><a href="/content/...html">Title</a></dt>
            paper_links = re.findall(
                r'class="ptitle">(?:<br>)?\s*<a href="([^"]+)">([^<]+)</a>',
                r.text,
            )
            for href, title in paper_links:
                title = title.strip()
                if not title:
                    continue
                title_lower = title.lower()
                # Match if at least 2 keywords appear in the title
                matches = sum(1 for t in terms if t in title_lower)
                if matches >= 2:
                    full_url = href if href.startswith("http") else f"https://openaccess.thecvf.com{href}"
                    items.append(
                        PaperRecord(
                            id=f"cvf-{conf}-{title[:40]}",
                            title=title,
                            abstract="",
                            authors=[],
                            venue=conf,
                            published_date=None,
                            url=full_url,
                            source=PaperSource.CVF,
                        )
                    )
                    if len(items) >= limit:
                        break
        return items

    def _from_openalex(self, query: str, limit: int) -> List[PaperRecord]:
        """Fetch papers from OpenAlex via the dedicated client."""
        try:
            from co_scientist.research.openalex import OpenAlexClient
            client = OpenAlexClient()
            return client.search(query, limit=limit)
        except Exception as exc:
            logger.warning("OpenAlex ingestion failed: %s", exc)
            return []

    @staticmethod
    def _keywords(query: str, max_terms: int) -> List[str]:
        tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", query or "")]
        out: List[str] = []
        seen = set()
        for t in tokens:
            if len(out) >= max_terms:
                break
            if len(t) < 2:
                continue
            # Keep important 2-char technical acronyms
            _SHORT_KEEP = {"ai", "ml", "cv", "3d", "2d", "ar", "vr", "mr", "ct", "ir"}
            if len(t) == 2 and t not in _SHORT_KEEP:
                continue
            if t in ResearchIngestionService._STOPWORDS:
                continue
            if t in seen:
                continue
            seen.add(t)
            out.append(t)
        return out

    @staticmethod
    def _extract_field(content: dict, key: str) -> str:
        value = content.get(key)
        if isinstance(value, dict):
            return str(value.get("value", ""))
        if isinstance(value, list):
            return " ".join(str(v) for v in value)
        return str(value or "")

    @staticmethod
    def _extract_list(content: dict, key: str) -> List[str]:
        value = content.get(key)
        if isinstance(value, dict):
            v = value.get("value", [])
            if isinstance(v, list):
                return [str(x) for x in v]
            return [str(v)]
        if isinstance(value, list):
            return [str(x) for x in value]
        return []

    @staticmethod
    def _dedupe(papers: List[PaperRecord]) -> List[PaperRecord]:
        by_key = {}
        for p in papers:
            key = (p.title.lower().strip(), p.source.value)
            if key not in by_key:
                by_key[key] = p
        return list(by_key.values())
