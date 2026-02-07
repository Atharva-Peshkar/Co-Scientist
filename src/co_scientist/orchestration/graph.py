"""LangGraph-based orchestration for the co-scientist pipeline.

Wraps the existing agent calls into a StateGraph so the pipeline
runs as a proper LangGraph graph with conditional iteration.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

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
from co_scientist.llm import ClaudeClient
from co_scientist.models import (
    ExperimentPlan,
    ExperimentRun,
    GapItem,
    Hypothesis,
    HypothesisStatus,
    HypothesisVerdict,
    MetaReview,
    PaperRecord,
    ResearchState,
    ReviewBundle,
    TournamentMatch,
)
from co_scientist.orchestration.state_store import StateStore
from co_scientist.publishing import LatexBuilder
from co_scientist.research import GapMiningService, ResearchIngestionService

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Graph state schema
# ---------------------------------------------------------------------------
class PipelineState(TypedDict, total=False):
    """Typed dictionary that flows through the LangGraph nodes."""

    goal: str
    constraints: Dict[str, Any]
    run_id: str
    run_dir: str
    execute_remote: bool
    max_iterations: int
    top_k: int
    tournament_matches: int

    # Research artifacts (serializable lists/dicts)
    papers: List[Dict[str, Any]]
    gaps: List[Dict[str, Any]]
    hypotheses: List[Dict[str, Any]]
    reviews: List[Dict[str, Any]]
    matches: List[Dict[str, Any]]
    experiment_plans: List[Dict[str, Any]]
    runs: List[Dict[str, Any]]
    verdicts: List[Dict[str, Any]]
    meta_review: Optional[Dict[str, Any]]
    iteration: int

    # Internal bookkeeping
    research_state: Any  # ResearchState (rich pydantic; not serialized through graph)


# ---------------------------------------------------------------------------
# Node implementations
# ---------------------------------------------------------------------------

class PipelineNodes:
    """Holds all agent instances and provides node functions for the graph."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.llm = ClaudeClient(
            model=settings.co_sci_model,
            api_key=settings.anthropic_api_key,
            timeout_sec=settings.anthropic_timeout_sec,
            max_output_tokens=settings.anthropic_max_output_tokens,
            temperature=settings.anthropic_temperature,
        )
        self.ingestion = ResearchIngestionService()
        self.gap_mining = GapMiningService(self.llm)
        self.generation = GenerationAgent(self.llm)
        self.reflection = ReflectionAgent(self.llm)
        self.proximity = ProximityAgent()
        self.ranking = RankingAgent(self.llm, k_factor=settings.tournament_k_factor)
        self.evolution = EvolutionAgent(self.llm)
        self.meta_review_agent = MetaReviewAgent(self.llm)
        self.coding = CodingAgent(self.llm)
        self.lab = LabManagerAgent(settings)
        self.verdicts_engine = VerdictEngine(self.llm)
        self.paper_writer = PaperWriterAgent(LatexBuilder(settings.paper_template_path), self.llm)
        self.state_store = StateStore(settings.run_root)

    # -- helpers to bridge PipelineState <-> ResearchState --
    def _get_state(self, gs: PipelineState) -> ResearchState:
        return gs["research_state"]

    def _save(self, gs: PipelineState) -> None:
        self.state_store.save(gs["run_id"], self._get_state(gs))

    # -- node functions --
    def ingest(self, gs: PipelineState) -> dict:
        logger.info("[node] ingest — 📚 Fetching papers for: %s", gs["goal"][:80])
        state = self._get_state(gs)
        state.papers = self.ingestion.ingest(gs["goal"], limit_per_source=20)
        logger.info("   → Found %d papers across all sources", len(state.papers))
        self._save(gs)
        return {"research_state": state}

    def mine_gaps(self, gs: PipelineState) -> dict:
        logger.info("[node] mine_gaps — 🔍 Analyzing literature for research gaps...")
        state = self._get_state(gs)
        state.gaps = self.gap_mining.identify_gaps(gs["goal"], state.papers, limit=8)
        logger.info("   → Identified %d research gaps", len(state.gaps))

        from pathlib import Path
        run_dir = Path(gs["run_dir"])
        _write_literature_review(run_dir, state)
        _write_gap_report(run_dir, state)
        self._save(gs)
        return {"research_state": state}

    def generate(self, gs: PipelineState) -> dict:
        iteration = gs.get("iteration", 0)
        logger.info("[node] generate — 💡 Generating hypotheses (iteration %d)...", iteration)
        state = self._get_state(gs)
        generated = self.generation.run(
            goal=gs["goal"],
            gaps=state.gaps,
            papers=state.papers,
            count=gs["top_k"],
            iteration=state.iteration,
            meta_feedback=(state.meta_review.prompt_feedback if state.meta_review else ""),
            existing_titles=[h.title for h in state.hypotheses],
            constraints=state.constraints,
        )
        state.hypotheses.extend(generated)
        logger.info("   → Generated %d new hypotheses (total: %d)", len(generated), len(state.hypotheses))
        return {"research_state": state}

    def reflect(self, gs: PipelineState) -> dict:
        state = self._get_state(gs)
        pending = [h for h in state.hypotheses if h.status == HypothesisStatus.PENDING]
        logger.info("[node] reflect — 📝 Reviewing %d pending hypotheses (6-pass review)...", len(pending))
        for i, h in enumerate(state.hypotheses):
            if h.status == HypothesisStatus.PENDING:
                review = self.reflection.run(h, state.papers, constraints=state.constraints)
                state.reviews.append(review)
                h.status = HypothesisStatus.REVIEWED
                logger.info("   → Reviewed: %s", h.title[:60])
        logger.info("   → Completed %d reviews (total: %d)", len(pending), len(state.reviews))
        return {"research_state": state}

    def rank(self, gs: PipelineState) -> dict:
        logger.info("[node] rank — 🏆 Running Elo tournament (%d matches)...", gs["tournament_matches"])
        state = self._get_state(gs)
        prox = self.proximity.run(state.hypotheses)
        matches = self.ranking.run_tournament(
            hypotheses=state.hypotheses,
            proximity=prox,
            num_matches=gs["tournament_matches"],
        )
        state.matches.extend(matches)
        top = sorted(state.hypotheses, key=lambda h: h.elo_score, reverse=True)[:3]
        for h in top:
            logger.info("   → Top: %s (Elo=%.0f)", h.title[:50], h.elo_score)
        return {"research_state": state}

    def evolve(self, gs: PipelineState) -> dict:
        logger.info("[node] evolve — 🧬 Evolving top hypotheses...")
        state = self._get_state(gs)
        before = len(state.hypotheses)
        children = self.evolution.run(
            hypotheses=state.hypotheses,
            reviews=state.reviews,
            iteration=state.iteration + 1,
            constraints=state.constraints,
        )
        state.hypotheses.extend(children)
        logger.info("   → Created %d child hypotheses (total: %d)", len(children), len(state.hypotheses))
        return {"research_state": state}

    def meta_review(self, gs: PipelineState) -> dict:
        logger.info("[node] meta_review — 📊 Summarizing iteration feedback...")
        state = self._get_state(gs)
        state.meta_review = self.meta_review_agent.run(
            state.hypotheses, state.reviews, state.matches, constraints=state.constraints,
        )
        state.iteration += 1
        logger.info("   → Iteration %d complete — meta-review generated", state.iteration)
        self._save(gs)
        return {"research_state": state, "iteration": state.iteration}

    def code_and_execute(self, gs: PipelineState) -> dict:
        logger.info("[node] code_and_execute — 💻 Generating experiment code & running on Lambda...")
        from pathlib import Path
        state = self._get_state(gs)
        run_dir = Path(gs["run_dir"])
        top = sorted(state.hypotheses, key=lambda h: h.elo_score, reverse=True)[:gs["top_k"]]
        runs: List[ExperimentRun] = []
        for idx, h in enumerate(top, start=1):
            try:
                logger.info("   → Building experiment for hypothesis %d/%d: %s", idx, len(top), h.title[:50])
                h_dir = run_dir / f"h_{idx}_{h.id}"
                h_dir.mkdir(parents=True, exist_ok=True)
                plan = self.coding.build_experiment_plan(h, constraints=state.constraints)
                # Keep the matrix small for speed: 1 task, 2 baselines, 1 seed
                plan.benchmark_tasks = plan.benchmark_tasks[:1]
                plan.baselines = plan.baselines[:2]
                plan.seeds = plan.seeds[:1]
                state.experiment_plans.append(plan)
                logger.info("   → Writing workspace (tasks=%s, baselines=%s)", plan.benchmark_tasks, plan.baselines)
                workspace = self.coding.write_workspace(plan, h, h_dir, constraints=state.constraints)
                if gs.get("execute_remote", True):
                    logger.info("   🚀 Uploading & executing on Lambda GPU instance...")
                    run = self.lab.execute(h, workspace, h_dir)
                else:
                    run = None
                if run is not None:
                    runs.append(run)
                    logger.info("   → Execution %s — status: %s", h.title[:40], run.status)
            except Exception as exc:
                logger.warning("   ⚠️ Experiment for hypothesis %d failed (non-fatal): %s", idx, exc)
                # Create a failed run record so verdicts can still be generated
                runs.append(ExperimentRun(
                    hypothesis_id=h.id,
                    instance_id="",
                    instance_ip="",
                    status="FAILED",
                    stdout="",
                    stderr=str(exc),
                    metrics={},
                    duration_sec=0.0,
                    cost_usd=None,
                ))
        state.runs.extend(runs)
        logger.info("   → Completed %d experiment runs", len(runs))
        return {"research_state": state}

    def analyze(self, gs: PipelineState) -> dict:
        logger.info("[node] analyze — 📊 Analyzing experiment results & computing verdicts...")
        from pathlib import Path
        state = self._get_state(gs)
        run_dir = Path(gs["run_dir"])
        top = sorted(state.hypotheses, key=lambda h: h.elo_score, reverse=True)[:gs["top_k"]]
        try:
            state.verdicts = self.verdicts_engine.evaluate(top, state.runs)
            for v in state.verdicts:
                logger.info("   → Verdict: %s (confidence=%.2f)", v.verdict, v.confidence)
        except Exception as exc:
            logger.warning("   ⚠️ Verdict analysis failed (non-fatal): %s", exc)
            state.verdicts = []
        try:
            _write_analysis_report(run_dir, state)
        except Exception:
            pass
        return {"research_state": state}

    def write_paper(self, gs: PipelineState) -> dict:
        logger.info("[node] write_paper — 📄 Generating research paper...")
        from pathlib import Path
        state = self._get_state(gs)
        run_dir = Path(gs["run_dir"])
        top = sorted(state.hypotheses, key=lambda h: h.elo_score, reverse=True)[:gs["top_k"]]
        try:
            self.paper_writer.write(
                goal=gs["goal"],
                papers=state.papers,
                hypotheses=top,
                verdicts=state.verdicts,
                run_dir=run_dir,
                constraints=state.constraints,
            )
            logger.info("   → LaTeX paper written to %s/paper/main.tex", run_dir)
        except Exception as exc:
            logger.error("   ❌ Paper writing failed: %s", exc)
        self._save(gs)
        return {"research_state": state}

    def compile_pdf_remote(self, gs: PipelineState) -> dict:
        """Compile LaTeX to PDF on the Lambda instance."""
        if not gs.get("execute_remote", True):
            logger.info("[node] compile_pdf_remote — skipped (no remote execution)")
            return {}
        from pathlib import Path
        run_dir = Path(gs["run_dir"])
        paper_dir = run_dir / "paper"
        if not (paper_dir / "main.tex").exists():
            logger.warning("[node] compile_pdf_remote — no main.tex found")
            return {}
        logger.info("[node] compile_pdf_remote — 📤 Compiling PDF on Lambda instance...")
        try:
            self.lab.compile_latex_remote(paper_dir)
            pdf = paper_dir / "main.pdf"
            if pdf.exists():
                logger.info("   → PDF compiled successfully (%d KB)", pdf.stat().st_size // 1024)
            else:
                logger.warning("   → PDF compilation did not produce main.pdf")
        except Exception as exc:
            logger.warning("[node] compile_pdf_remote failed (non-fatal): %s", exc)
        return {}


# ---------------------------------------------------------------------------
# Conditional routing
# ---------------------------------------------------------------------------

def _should_continue(gs: PipelineState) -> str:
    """Route back to 'generate' if iterations remain, else proceed to execution."""
    current = gs.get("iteration", 0)
    max_iter = gs.get("max_iterations", 3)
    if current < max_iter:
        return "generate"
    return "code_and_execute"


# ---------------------------------------------------------------------------
# Report helpers (moved from pipeline.py so both paths can use them)
# ---------------------------------------------------------------------------
import json
from pathlib import Path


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


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_graph(settings: Settings) -> StateGraph:
    """Construct and return the (uncompiled) LangGraph StateGraph."""
    nodes = PipelineNodes(settings)

    graph = StateGraph(PipelineState)

    graph.add_node("ingest", nodes.ingest)
    graph.add_node("mine_gaps", nodes.mine_gaps)
    graph.add_node("generate", nodes.generate)
    graph.add_node("reflect", nodes.reflect)
    graph.add_node("rank", nodes.rank)
    graph.add_node("evolve", nodes.evolve)
    graph.add_node("meta_review", nodes.meta_review)
    graph.add_node("code_and_execute", nodes.code_and_execute)
    graph.add_node("analyze", nodes.analyze)
    graph.add_node("write_paper", nodes.write_paper)
    graph.add_node("compile_pdf_remote", nodes.compile_pdf_remote)

    # Linear flow: START -> ingest -> mine_gaps -> generate
    graph.add_edge(START, "ingest")
    graph.add_edge("ingest", "mine_gaps")
    graph.add_edge("mine_gaps", "generate")

    # Iterative loop: generate -> reflect -> rank -> evolve -> meta_review -> conditional
    graph.add_edge("generate", "reflect")
    graph.add_edge("reflect", "rank")
    graph.add_edge("rank", "evolve")
    graph.add_edge("evolve", "meta_review")

    # Conditional: if iterations remain -> generate, else -> code_and_execute
    graph.add_conditional_edges("meta_review", _should_continue)

    # Post-iteration: code_and_execute -> analyze -> write_paper -> compile_pdf -> END
    graph.add_edge("code_and_execute", "analyze")
    graph.add_edge("analyze", "write_paper")
    graph.add_edge("write_paper", "compile_pdf_remote")
    graph.add_edge("compile_pdf_remote", END)

    return graph
