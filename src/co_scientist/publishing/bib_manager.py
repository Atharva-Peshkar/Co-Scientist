"""BibTeX reference manager.

Manages citations, generates unique cite keys, deduplicates,
and writes .bib files for LaTeX compilation.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional


class BibManager:
    """Manages BibTeX references for the paper."""

    def __init__(self) -> None:
        self._entries: Dict[str, str] = {}  # cite_key -> bibtex entry
        self._used_keys: set = set()

    def add_paper(
        self,
        title: str,
        authors: List[str],
        year: Optional[str] = None,
        venue: Optional[str] = None,
        url: Optional[str] = None,
        doi: Optional[str] = None,
    ) -> str:
        """Add a paper and return its cite key.

        Generates keys like ``smith2024attention`` and deduplicates.
        """
        key = self._generate_key(authors, year, title)

        # Deduplicate by normalized title
        norm_title = self._normalize_title(title)
        for existing_key, existing_entry in self._entries.items():
            if self._normalize_title(self._extract_field(existing_entry, "title")) == norm_title:
                return existing_key

        author_str = " and ".join(authors) if authors else "Unknown"
        fields = [
            f"  author = {{{author_str}}}",
            f"  title = {{{title}}}",
        ]
        if year:
            fields.append(f"  year = {{{year}}}")
        if venue:
            fields.append(f"  booktitle = {{{venue}}}")
        if url:
            fields.append(f"  url = {{{url}}}")
        if doi:
            fields.append(f"  doi = {{{doi}}}")

        entry = "@article{" + key + ",\n" + ",\n".join(fields) + "\n}"
        self._entries[key] = entry
        return key

    def write_bib(self, path: Path) -> Path:
        """Write all entries to a .bib file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        content = "\n\n".join(self._entries.values())
        path.write_text(content + "\n", encoding="utf-8")
        return path

    def get_entries(self) -> Dict[str, str]:
        """Return all entries as {cite_key: bibtex_string}."""
        return dict(self._entries)

    def get_cite_keys(self) -> List[str]:
        """Return all cite keys in insertion order."""
        return list(self._entries.keys())

    def _generate_key(self, authors: List[str], year: Optional[str], title: str) -> str:
        """Generate a cite key like ``smith2024attention``."""
        # First author's last name
        surname = "unknown"
        if authors:
            parts = authors[0].strip().split()
            if parts:
                surname = self._ascii_lower(parts[-1])

        # Year
        yr = (year or "").strip()[:4]
        if not yr.isdigit():
            yr = ""

        # First significant word from title
        title_word = ""
        stop_words = {"a", "an", "the", "of", "in", "on", "for", "to", "with", "and", "or"}
        for word in title.split():
            cleaned = self._ascii_lower(word)
            if cleaned and cleaned not in stop_words:
                title_word = cleaned[:12]
                break

        base = f"{surname}{yr}{title_word}"
        if not base:
            base = "ref"

        # Ensure uniqueness
        key = base
        counter = 2
        while key in self._used_keys:
            key = f"{base}{chr(96 + counter)}"  # smith2024attentionb, c, ...
            counter += 1

        self._used_keys.add(key)
        return key

    @staticmethod
    def _ascii_lower(text: str) -> str:
        """Convert to ASCII lowercase, stripping diacritics."""
        nfkd = unicodedata.normalize("NFKD", text)
        ascii_text = nfkd.encode("ascii", "ignore").decode("ascii")
        return re.sub(r"[^a-z0-9]", "", ascii_text.lower())

    @staticmethod
    def _normalize_title(title: str) -> str:
        """Normalize title for deduplication."""
        return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()

    @staticmethod
    def _extract_field(bibtex: str, field_name: str) -> str:
        """Extract a field value from a bibtex entry."""
        pattern = rf"{field_name}\s*=\s*\{{([^}}]*)\}}"
        m = re.search(pattern, bibtex)
        return m.group(1) if m else ""
