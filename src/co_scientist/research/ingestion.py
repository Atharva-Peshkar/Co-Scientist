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
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "experiment",
        "final",
        "find",
        "for",
        "from",
        "if",
        "in",
        "into",
        "is",
        "it",
        "json",
        "line",
        "must",
        "of",
        "on",
        "or",
        "output",
        "prints",
        "reports",
        "seed",
        "stdout",
        "strict",
        "that",
        "the",
        "to",
        "under",
        "use",
        "uses",
        "using",
        "with",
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
        return self._dedupe(papers)

    def _from_arxiv(self, query: str, limit: int) -> List[PaperRecord]:
        terms = self._keywords(query, max_terms=4)
        if terms:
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
        # NOTE: The OpenReview /notes endpoint does NOT support free-form search.
        # Use the dedicated search endpoint instead.
        url = "https://api.openreview.net/notes/search"
        terms = self._keywords(query, max_terms=3)
        term = " ".join(terms) if terms else query
        params = {"term": term, "limit": limit, "offset": 0}
        try:
            payload = None
            headers = {"User-Agent": "co-scientist/0.1 (+https://github.com/Atharva-Peshkar/Co-Scientist)"}
            for attempt in range(4):
                r = requests.get(url, params=params, headers=headers, timeout=self.timeout_sec)
                if r.status_code == 429 and attempt < 3:
                    # Rate-limited. Back off and retry.
                    time.sleep(2**attempt)
                    continue
                r.raise_for_status()
                payload = r.json()
                break
        except Exception as exc:
            logger.warning("OpenReview ingestion failed: %s", exc)
            return []

        notes = payload.get("notes", []) if isinstance(payload, dict) else []
        by_forum = {}
        for note in notes:
            if not isinstance(note, dict):
                continue
            forum = str(note.get("forum") or note.get("id") or "").strip()
            if not forum:
                continue
            fc = note.get("forumContent", {}) if isinstance(note.get("forumContent"), dict) else {}
            title = str(fc.get("title") or "").strip()
            abstract = str(fc.get("abstract") or "").strip()
            authors = fc.get("authors") if isinstance(fc.get("authors"), list) else []
            authors = [str(a) for a in authors if str(a).strip()]
            venue = str(fc.get("venue") or "OpenReview").strip()
            venueid = str(fc.get("venueid") or "").strip()
            if venueid and venueid != venue:
                venue = venueid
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
        url = "https://proceedings.mlr.press/"
        try:
            r = requests.get(url, timeout=self.timeout_sec)
            r.raise_for_status()
            html = r.text
        except Exception as exc:
            logger.warning("PMLR ingestion failed: %s", exc)
            return []

        titles = re.findall(r"<a href=\"(v\d+/.+?\.html)\">([^<]+)</a>", html)
        items: List[PaperRecord] = []
        lowered_query = query.lower()
        for href, title in titles:
            if lowered_query not in title.lower():
                continue
            items.append(
                PaperRecord(
                    id=href,
                    title=title.strip(),
                    abstract="",
                    authors=[],
                    venue="PMLR",
                    published_date=None,
                    url=f"https://proceedings.mlr.press/{href}",
                    source=PaperSource.PMLR,
                )
            )
            if len(items) >= limit:
                break
        return items

    def _from_cvf(self, query: str, limit: int) -> List[PaperRecord]:
        url = "https://openaccess.thecvf.com/menu"
        try:
            r = requests.get(url, timeout=self.timeout_sec)
            r.raise_for_status()
            html = r.text
        except Exception as exc:
            logger.warning("CVF ingestion failed: %s", exc)
            return []

        pattern = re.compile(r"href='([^']+)'[^>]*>([^<]+)</a>")
        matches = pattern.findall(html)
        items: List[PaperRecord] = []
        lowered_query = query.lower()
        for href, text in matches:
            title = text.strip()
            if lowered_query not in title.lower():
                continue
            full_url = href if href.startswith("http") else f"https://openaccess.thecvf.com/{href.lstrip('/')}"
            items.append(
                PaperRecord(
                    id=href,
                    title=title,
                    abstract="",
                    authors=[],
                    venue="CVF",
                    published_date=None,
                    url=full_url,
                    source=PaperSource.CVF,
                )
            )
            if len(items) >= limit:
                break
        return items

    @staticmethod
    def _keywords(query: str, max_terms: int) -> List[str]:
        tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", query or "")]
        out: List[str] = []
        seen = set()
        for t in tokens:
            if len(out) >= max_terms:
                break
            if len(t) < 3:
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
