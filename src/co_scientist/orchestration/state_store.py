from __future__ import annotations

import json
from pathlib import Path

from co_scientist.models import ResearchState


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
