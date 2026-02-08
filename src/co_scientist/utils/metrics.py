"""Pipeline metrics: per-node timing, LLM call counts, token usage."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from co_scientist.utils.resilience import get_token_tracker

logger = logging.getLogger(__name__)


class PipelineMetrics:
    """Singleton that collects per-node timing and LLM usage for a run."""

    _instance: Optional[PipelineMetrics] = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._node_timings: Dict[str, Dict[str, Any]] = {}
        self._llm_call_count = 0
        self._data_lock = threading.Lock()

    @classmethod
    def get(cls) -> PipelineMetrics:
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    @classmethod
    def reset(cls) -> None:
        with cls._lock:
            cls._instance = None

    def node_start(self, name: str) -> None:
        with self._data_lock:
            self._node_timings[name] = {"start": time.monotonic(), "end": None, "duration_sec": None}

    def node_end(self, name: str) -> None:
        with self._data_lock:
            entry = self._node_timings.get(name)
            if entry and entry["start"] is not None:
                entry["end"] = time.monotonic()
                entry["duration_sec"] = round(entry["end"] - entry["start"], 2)

    def record_llm_call(self) -> None:
        with self._data_lock:
            self._llm_call_count += 1

    def export_json(self, run_dir: Path) -> Path:
        """Write ``pipeline_metrics.json`` to the run directory."""
        tracker = get_token_tracker()
        token_summary = tracker.summary() if tracker else {}

        with self._data_lock:
            payload = {
                "node_timings": {
                    name: {"duration_sec": info.get("duration_sec")}
                    for name, info in self._node_timings.items()
                },
                "llm_call_count": self._llm_call_count,
                "token_usage": token_summary,
            }

        path = run_dir / "pipeline_metrics.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Pipeline metrics exported to %s", path)
        return path
