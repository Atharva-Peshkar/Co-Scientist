from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

from co_scientist.config import Settings
from co_scientist.models import ResearchState
from co_scientist.orchestration.graph import PipelineState, build_graph

logger = logging.getLogger(__name__)


class CoScientistPipeline:
    """Thin entry-point that delegates to the LangGraph orchestration graph."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._graph = build_graph(settings)

    def run(self, goal: str, constraints: Dict[str, str], execute_remote: bool = True) -> Tuple[str, ResearchState]:
        run_id = datetime.utcnow().strftime("run_%Y%m%d_%H%M%S")
        run_dir = self.settings.run_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        state = ResearchState(goal=goal, constraints=constraints)

        initial: PipelineState = {
            "goal": goal,
            "constraints": constraints,
            "run_id": run_id,
            "run_dir": str(run_dir),
            "execute_remote": execute_remote,
            "max_iterations": self.settings.max_iterations,
            "top_k": self.settings.top_k_hypotheses,
            "tournament_matches": self.settings.tournament_matches,
            "iteration": 0,
            "research_state": state,
        }

        compiled = self._graph.compile()
        logger.info("Starting LangGraph pipeline run: %s", run_id)
        result = compiled.invoke(initial)

        final_state: ResearchState = result["research_state"]
        return run_id, final_state
