from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

from co_scientist.agents import (
    CodingAgent,
    EvolutionAgent,
    GenerationAgent,
    LabManagerAgent,
    MetaReviewAgent,
    PaperWriterAgent,
    ProximityAgent,
    RankingAgent,
    ReflectionAgent,
)
from co_scientist.analysis import VerdictEngine
from co_scientist.config import Settings
from co_scientist.llm import CodexClient
from co_scientist.models import Hypothesis, HypothesisStatus, ResearchState
from co_scientist.orchestration.state_store import StateStore
from co_scientist.publishing import LatexBuilder
from co_scientist.research import GapMiningService, ResearchIngestionService


class CoScientistPipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.llm = CodexClient(
            model=settings.co_sci_model,
            api_key=settings.openai_api_key,
            timeout_sec=settings.openai_timeout_sec,
            max_output_tokens=settings.openai_max_output_tokens,
            temperature=settings.openai_temperature,
        )

        self.ingestion = ResearchIngestionService()
        self.gap_mining = GapMiningService(self.llm)
        self.generation = GenerationAgent(self.llm)
        self.reflection = ReflectionAgent(self.llm)
        self.proximity = ProximityAgent()
        self.ranking = RankingAgent(self.llm, k_factor=settings.tournament_k_factor)
        self.evolution = EvolutionAgent(self.llm)
        self.meta_review = MetaReviewAgent(self.llm)
        self.coding = CodingAgent(self.llm)
        self.lab = LabManagerAgent(settings)
        self.verdicts = VerdictEngine(self.llm)
        self.paper_writer = PaperWriterAgent(LatexBuilder(settings.cvpr_template_path))

        self.state_store = StateStore(settings.run_root)

    def run(self, goal: str, constraints: Dict[str, str], execute_remote: bool = True) -> Tuple[str, ResearchState]:
        run_id = datetime.utcnow().strftime("run_%Y%m%d_%H%M%S")
        run_dir = self.settings.run_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        state = ResearchState(goal=goal, constraints=constraints)
        state.papers = self.ingestion.ingest(goal, limit_per_source=20)
        state.gaps = self.gap_mining.identify_gaps(goal, state.papers, limit=8)
        self.state_store.save(run_id, state)

        for _ in range(self.settings.max_iterations):
            generated = self.generation.run(
                goal=goal,
                gaps=state.gaps,
                papers=state.papers,
                count=self.settings.top_k_hypotheses,
                iteration=state.iteration,
                meta_feedback=(state.meta_review.prompt_feedback if state.meta_review else ""),
                existing_titles=[h.title for h in state.hypotheses],
            )
            state.hypotheses.extend(generated)

            new_reviews = []
            for h in state.hypotheses:
                if h.status == HypothesisStatus.PENDING:
                    review = self.reflection.run(h, state.papers)
                    new_reviews.append(review)
                    h.status = HypothesisStatus.REVIEWED
            state.reviews.extend(new_reviews)

            prox = self.proximity.run(state.hypotheses)
            matches = self.ranking.run_tournament(
                hypotheses=state.hypotheses,
                proximity=prox,
                num_matches=self.settings.tournament_matches,
            )
            state.matches.extend(matches)

            children = self.evolution.run(
                hypotheses=state.hypotheses,
                reviews=state.reviews,
                iteration=state.iteration + 1,
            )
            state.hypotheses.extend(children)

            state.meta_review = self.meta_review.run(state.hypotheses, state.reviews, state.matches)
            state.iteration += 1
            self.state_store.save(run_id, state)

        top = sorted(state.hypotheses, key=lambda h: h.elo_score, reverse=True)[: self.settings.top_k_hypotheses]
        self._execute_and_analyze(top, state, run_dir, execute_remote=execute_remote)
        self.paper_writer.write(goal=goal, papers=state.papers, hypotheses=top, verdicts=state.verdicts, run_dir=run_dir)
        self.state_store.save(run_id, state)
        return run_id, state

    def _execute_and_analyze(self, top: List[Hypothesis], state: ResearchState, run_dir: Path, execute_remote: bool) -> None:
        runs = []
        for idx, h in enumerate(top, start=1):
            h_dir = run_dir / f"h_{idx}_{h.id}"
            h_dir.mkdir(parents=True, exist_ok=True)

            plan = self.coding.build_experiment_plan(h)
            state.experiment_plans.append(plan)
            workspace = self.coding.write_workspace(plan, h, h_dir)

            if execute_remote:
                run = self.lab.execute(h, workspace, h_dir)
            else:
                run = None
            if run is not None:
                runs.append(run)

        state.runs.extend(runs)
        state.verdicts = self.verdicts.evaluate(top, state.runs)
