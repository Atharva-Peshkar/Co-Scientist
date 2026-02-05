from __future__ import annotations

import json
from collections import Counter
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
        self._write_literature_review(run_dir, state)
        self._write_gap_report(run_dir, state)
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
        self._write_analysis_report(run_dir, state)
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

    @staticmethod
    def _write_literature_review(run_dir: Path, state: ResearchState) -> None:
        path = run_dir / "literature_review.md"
        by_source = Counter([p.source.value for p in state.papers])
        lines: List[str] = []
        lines.append(f"# Literature Review\n\n**Goal:** {state.goal}\n")
        lines.append("## Source Counts")
        for source, count in sorted(by_source.items(), key=lambda kv: kv[1], reverse=True):
            lines.append(f"- {source}: {count}")
        lines.append("\n## Papers")
        for p in state.papers[:60]:
            venue = p.venue or "N/A"
            date = p.published_date or "N/A"
            url = p.url or ""
            lines.append(f"- [{p.source.value}] {p.title} ({venue}, {date})")
            if url:
                lines.append(f"  - URL: {url}")
            if p.abstract:
                abstract = p.abstract.strip().replace("\n", " ")
                lines.append(f"  - Abstract: {abstract[:800]}")
        path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    @staticmethod
    def _write_gap_report(run_dir: Path, state: ResearchState) -> None:
        path = run_dir / "gap_report.md"
        lines: List[str] = []
        lines.append(f"# Gap Report\n\n**Goal:** {state.goal}\n")
        if not state.gaps:
            lines.append("No gaps were identified.")
            path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
            return
        lines.append("## Ranked Gaps")
        for g in sorted(state.gaps, key=lambda x: (x.impact_score, x.testability_score), reverse=True):
            lines.append(f"- {g.title} (impact={g.impact_score:.2f}, testability={g.testability_score:.2f})")
            if g.description:
                lines.append(f"  - {g.description.strip()}")
        path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    @staticmethod
    def _write_analysis_report(run_dir: Path, state: ResearchState) -> None:
        path = run_dir / "analysis_report.md"
        by_id = {h.id: h for h in state.hypotheses}
        verdict_by_id = {v.hypothesis_id: v for v in state.verdicts}
        lines: List[str] = []
        lines.append(f"# Analysis Report\n\n**Goal:** {state.goal}\n")
        if not state.runs:
            lines.append("No experiment runs were executed.")
            path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
            return
        for r in state.runs:
            h = by_id.get(r.hypothesis_id)
            title = h.title if h else r.hypothesis_id
            lines.append(f"## {title}")
            lines.append(f"- Status: {r.status}")
            if r.instance_id or r.instance_ip:
                lines.append(f"- Instance: {r.instance_id or 'N/A'} ({r.instance_ip or 'N/A'})")
            if r.duration_sec is not None:
                lines.append(f"- Duration (sec): {r.duration_sec:.1f}")
            if r.metrics:
                lines.append("- Metrics:")
                for k, v in sorted(r.metrics.items()):
                    if isinstance(v, (int, float)):
                        lines.append(f"  - {k}: {v}")
                    else:
                        lines.append(f"  - {k}: {json.dumps(v)}")
            verdict = verdict_by_id.get(r.hypothesis_id)
            if verdict:
                lines.append(f"- Verdict: {verdict.verdict} (confidence={verdict.confidence:.2f})")
                if verdict.reasoning:
                    lines.append(f"- Reasoning: {verdict.reasoning.strip()}")
            lines.append("")
        path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
