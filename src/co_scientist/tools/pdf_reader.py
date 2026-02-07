"""PDF reader tool for downloading and extracting text from academic papers.

Downloads a PDF from a URL, extracts text using pdfplumber, and returns
the content as a string suitable for LLM consumption.
"""

from __future__ import annotations

import io
import logging
from typing import Any, Dict

import requests

from co_scientist.llm.providers import ToolDef

logger = logging.getLogger(__name__)

# Limits
_MAX_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB
_MAX_OUTPUT_CHARS = 30_000
_DEFAULT_MAX_PAGES = 20
_DOWNLOAD_TIMEOUT = 15  # seconds


class PDFReaderTool:
    """Download and extract text from PDF URLs."""

    def __init__(self, max_pages: int = _DEFAULT_MAX_PAGES) -> None:
        self._max_pages = max_pages

    def extract(self, url: str, max_pages: int | None = None) -> str:
        """Download a PDF from *url* and return its text content.

        Returns an empty string on download failure, wrong content type,
        oversized files, or extraction errors.
        """
        if max_pages is None:
            max_pages = self._max_pages

        # --- Download -------------------------------------------------
        try:
            resp = requests.get(url, timeout=_DOWNLOAD_TIMEOUT, stream=True)
        except requests.exceptions.Timeout:
            logger.warning("PDF download timed out: %s", url)
            return ""
        except requests.exceptions.RequestException as exc:
            logger.warning("PDF download failed for %s: %s", url, exc)
            return ""

        if resp.status_code in (403, 404):
            logger.warning("PDF download returned %d: %s", resp.status_code, url)
            return ""
        if not resp.ok:
            logger.warning("PDF download returned %d: %s", resp.status_code, url)
            return ""

        # --- Validate content type ------------------------------------
        content_type = resp.headers.get("Content-Type", "")
        if "application/pdf" not in content_type and not url.lower().endswith(".pdf"):
            logger.warning(
                "URL does not appear to be a PDF (Content-Type: %s): %s",
                content_type,
                url,
            )
            return ""

        # --- Check size -----------------------------------------------
        content_length = resp.headers.get("Content-Length")
        try:
            content_length_int = int(content_length) if content_length else 0
        except (ValueError, TypeError):
            content_length_int = 0
        if content_length_int > _MAX_SIZE_BYTES:
            logger.warning(
                "PDF too large (%s bytes, limit %d): %s",
                content_length,
                _MAX_SIZE_BYTES,
                url,
            )
            return ""

        pdf_bytes = resp.content
        if len(pdf_bytes) > _MAX_SIZE_BYTES:
            logger.warning(
                "PDF too large (%d bytes, limit %d): %s",
                len(pdf_bytes),
                _MAX_SIZE_BYTES,
                url,
            )
            return ""

        # --- Extract text ---------------------------------------------
        try:
            import pdfplumber

            text_parts: list[str] = []
            with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
                for i, page in enumerate(pdf.pages):
                    if i >= max_pages:
                        text_parts.append(
                            f"\n[... truncated at page {max_pages} ...]"
                        )
                        break
                    page_text = page.extract_text() or ""
                    text_parts.append(page_text)

            full_text = "\n\n".join(text_parts).strip()
            if len(full_text) > _MAX_OUTPUT_CHARS:
                full_text = full_text[:_MAX_OUTPUT_CHARS] + "\n[... truncated ...]"
            return full_text
        except Exception as exc:
            logger.warning("PDF text extraction failed for %s: %s", url, exc)
            return ""

    def get_tool_def(self) -> ToolDef:
        """Return a ToolDef for use with LLMProvider tool-use loops."""

        def _execute(tool_input: Dict[str, Any]) -> str:
            url = tool_input.get("url", "")
            if not url:
                return "Error: 'url' is required."
            max_pages = tool_input.get("max_pages", self._max_pages)
            text = self.extract(url, max_pages=max_pages)
            if not text:
                return "Could not extract text from the PDF."
            return text

        return ToolDef(
            name="read_paper_pdf",
            description=(
                "Download and extract text from a PDF at a given URL. "
                "Use this to read the full text of academic papers when you "
                "have a direct PDF link."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The URL of the PDF to download and read.",
                    },
                    "max_pages": {
                        "type": "integer",
                        "description": (
                            "Maximum number of pages to extract (default 20)."
                        ),
                    },
                },
                "required": ["url"],
            },
            execute_fn=_execute,
        )
