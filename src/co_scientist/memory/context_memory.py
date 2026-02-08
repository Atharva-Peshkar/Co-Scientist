"""Persistent shared memory accessible to all agents.

From the paper (Section 3.1): "the co-scientist uses a persistent context
memory to store and retrieve states of the agents and the system."
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class ContextMemory:
    """Persistent shared memory accessible to all agents.

    Stores meta-review feedback, supervisor statistics, research overview,
    and any other key-value data that agents need to share across iterations.
    """

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self._store: Dict[str, Any] = {}
        self._memory_path = run_dir / "context_memory.json"
        self._lock = threading.Lock()

        # Attempt to load existing memory from disk
        if self._memory_path.exists():
            self.load()

    # ------------------------------------------------------------------
    # Core read / write
    # ------------------------------------------------------------------

    def write(self, key: str, value: Any) -> None:
        """Write a value to memory."""
        with self._lock:
            self._store[key] = value
            logger.debug("Memory write: %s", key)

    def read(self, key: str, default: Any = None) -> Any:
        """Read a value from memory."""
        with self._lock:
            return self._store.get(key, default)

    # ------------------------------------------------------------------
    # Agent context formatting
    # ------------------------------------------------------------------

    def get_agent_context(self, agent_name: str) -> str:
        """Return a formatted context string for the given agent.

        Includes (when available):
        - Meta-review feedback -- appended to all agent prompts
        - Research overview
        - Supervisor statistics summary
        """
        sections: list[str] = []

        # Meta-review feedback
        feedback: Optional[str] = self.read("meta_review_feedback")
        if feedback:
            sections.append(
                "## Meta-Review Feedback (apply to your work)\n"
                f"{feedback}"
            )

        # Research overview
        overview: Optional[str] = self.read("research_overview")
        if overview:
            sections.append(
                "## Research Overview\n"
                f"{overview}"
            )

        # Research plan (Paper Section 3.2)
        research_plan: Any = self.read("research_plan")
        if research_plan and isinstance(research_plan, dict):
            plan_lines = ["## Research Plan"]
            plan_lines.append(f"Domain: {research_plan.get('domain', 'unknown')}")
            plan_lines.append(f"Evaluation criteria: {', '.join(research_plan.get('evaluation_criteria', []))}")
            plan_lines.append(f"Constraints: {', '.join(research_plan.get('constraints', []))}")
            plan_lines.append(f"Preferences: {', '.join(research_plan.get('preferences', []))}")
            plan_lines.append(f"Key terms: {', '.join(research_plan.get('key_terms', []))}")
            plan_lines.append(f"Success criteria: {research_plan.get('success_criteria', 'Not specified')}")
            sections.append("\n".join(plan_lines))

        # Supervisor statistics
        stats: Optional[Dict[str, Any]] = self.read("supervisor_stats")
        if stats:
            lines = ["## System Statistics"]
            for stat_key, stat_value in stats.items():
                label = stat_key.replace("_", " ").capitalize()
                lines.append(f"- {label}: {stat_value}")
            sections.append("\n".join(lines))

        if not sections:
            return ""

        header = f"=== Context Memory (agent: {agent_name}) ==="
        body = "\n\n".join(sections)
        return f"{header}\n\n{body}\n"

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    def get_supervisor_stats(self) -> dict:
        """Return current supervisor statistics."""
        return self.read("supervisor_stats", default={})

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self) -> None:
        """Persist memory to disk as JSON."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            try:
                with open(self._memory_path, "w", encoding="utf-8") as fh:
                    json.dump(self._store, fh, indent=2, default=str)
                logger.info("Context memory saved to %s", self._memory_path)
            except (OSError, TypeError) as exc:
                logger.error("Failed to save context memory: %s", exc)

    def load(self) -> None:
        """Load memory from disk."""
        if not self._memory_path.exists():
            logger.debug("No memory file found at %s", self._memory_path)
            return
        with self._lock:
            try:
                with open(self._memory_path, "r", encoding="utf-8") as fh:
                    self._store = json.load(fh)
                logger.info(
                    "Context memory loaded from %s (%d keys)",
                    self._memory_path,
                    len(self._store),
                )
            except (OSError, json.JSONDecodeError) as exc:
                logger.error("Failed to load context memory: %s", exc)
                self._store = {}
