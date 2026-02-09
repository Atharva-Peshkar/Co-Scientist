from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

from co_scientist.config import Settings
from co_scientist.models import ResearchState
from co_scientist.orchestration.graph import PipelineState, build_graph
from co_scientist.utils.resilience import TokenTracker, set_token_tracker
from co_scientist.utils.validation import validate_constraints, validate_goal

logger = logging.getLogger(__name__)


class CoScientistPipeline:
    """Thin entry-point that delegates to the LangGraph orchestration graph."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._graph = build_graph(settings)

    def run(
        self,
        goal: str,
        constraints: Dict[str, str],
        execute_remote: bool = True,
        resume_run_id: Optional[str] = None,
        budget_usd: float = 50.0,
    ) -> Tuple[str, ResearchState]:
        # -- Input validation --
        goal = validate_goal(goal)
        constraints = validate_constraints(constraints)

        # -- Token budget --
        def _budget_alert(pct: float, cost: float, budget: float) -> None:
            logger.warning(
                "TOKEN BUDGET ALERT: %.0f%% used ($%.2f / $%.2f)",
                pct, cost, budget,
            )

        tracker = TokenTracker(budget_usd=budget_usd, budget_alert_callback=_budget_alert)
        set_token_tracker(tracker)

        # -- Override novelty weight from frontend if provided --
        if isinstance(constraints, dict) and 'novelty_weight' in constraints:
            nw = max(0.0, min(1.0, float(constraints['novelty_weight'])))
            self.settings.novelty_quality_alpha = 1.0 - nw
            self.settings.novelty_alpha_floor = min(self.settings.novelty_alpha_floor, 1.0 - nw)
            logger.info("Novelty weight set to %.2f (quality_alpha=%.2f, floor=%.2f)", nw, self.settings.novelty_quality_alpha, self.settings.novelty_alpha_floor)

        # -- Configure compute --
        if isinstance(constraints, dict):
            # Reuse existing instance if provided
            instance_id = constraints.get('reuse_instance') or constraints.get('instance_id')
            if instance_id:
                # Store on settings for LabManagerAgent to pick up
                self.settings.lambda_reuse_instance_id = instance_id  # type: ignore[attr-defined]
                logger.info("Reusing existing Lambda instance: %s", instance_id)

            # GPU type selection
            if 'gpu' in constraints:
                ALLOWED_GPUS = {
                    'gpu_1x_h100_sxm5', 'gpu_1x_gh200', 'gpu_8x_h100_sxm5',
                    'gpu_1x_a100_sxm4', 'gpu_8x_a100_80gb_sxm4',
                    'gpu_1x_a10', 'gpu_1x_a6000',
                }
                gpu = constraints.get('gpu', 'gpu_1x_h100_sxm5')
                if gpu not in ALLOWED_GPUS:
                    logger.warning("Invalid GPU type '%s', defaulting to gpu_1x_h100_sxm5", gpu)
                    gpu = 'gpu_1x_h100_sxm5'
                self.settings.lambda_instance_type = gpu
                logger.info("GPU: %s", gpu)

        # -- Resume or fresh run --
        if resume_run_id:
            run_id = resume_run_id
            run_dir = self.settings.run_root / run_id
            if not run_dir.exists():
                raise FileNotFoundError(f"Cannot resume: run directory not found: {run_dir}")

            from co_scientist.orchestration.state_store import StateStore
            store = StateStore(self.settings.run_root)
            cp = store.get_latest_checkpoint(run_id)
            if cp is not None:
                node_name, state, extra = cp
                logger.info("Resuming run %s from checkpoint: %s", run_id, node_name)
            else:
                state = store.load(run_id)
                node_name = None
                logger.info("Resuming run %s from state.json (no checkpoint)", run_id)
        else:
            run_id = datetime.utcnow().strftime("run_%Y%m%d_%H%M%S")
            run_dir = self.settings.run_root / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            state = ResearchState(goal=goal, constraints=constraints)
            node_name = None

        initial: PipelineState = {
            "goal": goal,
            "constraints": constraints,
            "run_id": run_id,
            "run_dir": str(run_dir),
            "execute_remote": execute_remote,
            "max_iterations": self.settings.max_iterations,
            "top_k": self.settings.top_k_hypotheses,
            "tournament_matches": self.settings.tournament_matches,
            "iteration": state.iteration,
            "research_state": state,
        }

        # Pass resume info so graph nodes can skip already-completed work
        if node_name:
            initial["_resume_after"] = node_name  # type: ignore[typeddict-unknown-key]

        compiled = self._graph.compile()
        logger.info("Starting LangGraph pipeline run: %s", run_id)
        result = compiled.invoke(initial)

        final_state: ResearchState = result["research_state"]

        # Export token usage summary
        usage = tracker.summary()
        logger.info(
            "Run %s finished — total LLM cost: $%.4f / $%.2f budget",
            run_id, usage["total_cost_usd"], budget_usd,
        )

        return run_id, final_state
