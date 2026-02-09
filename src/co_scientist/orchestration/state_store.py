from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from co_scientist.models import ResearchState

logger = logging.getLogger(__name__)


class StateStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def save(self, run_id: str, state: ResearchState) -> Path:
        out_dir = self.root / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "state.json"
        path.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load(self, run_id: str) -> ResearchState:
        path = self.root / run_id / "state.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        return ResearchState.model_validate(raw)

    # -- Checkpoint / resume ------------------------------------------------

    def save_checkpoint(
        self,
        run_id: str,
        node_name: str,
        state: ResearchState,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Persist a checkpoint after a graph node completes.

        Writes two files inside ``{root}/{run_id}/checkpoints/``:
        * ``{node_name}.json`` — the full state at that node
        * ``latest.json``      — pointer to the most recent checkpoint
        """
        cp_dir = self.root / run_id / "checkpoints"
        cp_dir.mkdir(parents=True, exist_ok=True)

        payload = {
            "node_name": node_name,
            "state": json.loads(state.model_dump_json()),
        }
        if extra:
            payload["extra"] = extra

        # Write node-specific checkpoint
        node_path = cp_dir / f"{node_name}.json"
        node_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        # Write latest pointer
        latest_path = cp_dir / "latest.json"
        latest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        logger.debug("Checkpoint saved: %s/%s", run_id, node_name)
        return node_path

    def prune_checkpoints(self, run_id: str, keep: int = 5) -> None:
        """Delete old checkpoints, keeping only the most recent `keep`."""
        cp_dir = self.root / run_id / "checkpoints"
        if not cp_dir.exists():
            return
        files = sorted(
            cp_dir.glob("*.json"),
            key=lambda f: f.stat().st_mtime,
            reverse=True,
        )
        # Never delete latest.json
        files = [f for f in files if f.name != "latest.json"]
        for old in files[keep:]:
            try:
                old.unlink()
            except Exception:
                pass

    def get_latest_checkpoint(
        self, run_id: str
    ) -> Optional[Tuple[str, ResearchState, Dict[str, Any]]]:
        """Load the most recent checkpoint for *run_id*.

        Returns ``(node_name, state, extra)`` or ``None`` if no checkpoint exists.
        """
        latest_path = self.root / run_id / "checkpoints" / "latest.json"
        if not latest_path.exists():
            return None
        try:
            raw = json.loads(latest_path.read_text(encoding="utf-8"))
            node_name = raw["node_name"]
            state = ResearchState.model_validate(raw["state"])
            extra = raw.get("extra", {})
            return node_name, state, extra
        except Exception as exc:
            logger.warning("Failed to load checkpoint for %s: %s", run_id, exc)
            return None
