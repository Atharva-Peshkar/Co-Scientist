"""LangGraph-based orchestration for the co-scientist pipeline.

Wraps the existing agent calls into a StateGraph so the pipeline
runs as a proper LangGraph graph with conditional iteration.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from co_scientist.agents import (
    CodingAgent,
    EvolutionAgent,
    ExperimentDesignerAgent,
    GenerationAgent,
    LabManagerAgent,
    MetaReviewAgent,
    PaperWriterAgent,
    ProximityAgent,
    RankingAgent,
    ReflectionAgent,
    ReproducibilityAgent,
    ReviewCommittee,
    SupervisorAgent,
    VerdictTribunalAgent,
    VisualizationAgent,
)
from co_scientist.agents.experiment_designer import ExperimentDesigner
from co_scientist.agents.ranking import conservative_score
from co_scientist.analysis import StatisticsEngine, ThompsonScheduler, VerdictEngine
from co_scientist.config import Settings
from co_scientist.llm import ClaudeClient
from co_scientist.llm.providers import LLMProvider, ClaudeProvider, GeminiProvider, ToolDef
from co_scientist.memory import ContextMemory
from co_scientist.models import (
    ComparisonResult,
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
    StatisticalAnalysis,
    TournamentMatch,
    VerdictDeliberation,
)
from co_scientist.orchestration.state_store import StateStore
from co_scientist.publishing import BibManager, LatexBuilder
from co_scientist.research import GapMiningService, ResearchIngestionService
from co_scientist.tools import ToolRegistry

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

    # Post-supervisor pipeline state
    experiment_designs: List[Dict[str, Any]]
    statistical_analyses: List[Dict[str, Any]]
    verdict_deliberations: List[Dict[str, Any]]
    paper_draft: Optional[Dict[str, Any]]
    figure_paths: List[str]
    thompson_state: Dict[str, Any]

    # Internal bookkeeping
    research_state: Any  # ResearchState (rich pydantic; not serialized through graph)
    _resume_after: Optional[str]  # node name to resume after (checkpoint)


# ---------------------------------------------------------------------------
# Node implementations
# ---------------------------------------------------------------------------

class PipelineNodes:
    """Holds all agent instances and provides node functions for the graph."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

        # -- Create LLM providers --
        self.claude_provider: LLMProvider | None = None
        self.gemini_provider: LLMProvider | None = None

        if settings.llm_provider in ("claude", "both"):
            self.claude_provider = ClaudeProvider(
                model=settings.co_sci_model,
                api_key=settings.anthropic_api_key,
                timeout_sec=settings.anthropic_timeout_sec,
                max_output_tokens=settings.anthropic_max_output_tokens,
                temperature=settings.anthropic_temperature,
            )

        if settings.llm_provider in ("gemini", "both"):
            self.gemini_provider = GeminiProvider(
                model=settings.gemini_model,
                api_key=settings.gemini_api_key,
                max_output_tokens=settings.gemini_max_output_tokens,
                temperature=settings.gemini_temperature,
            )

        # Default provider (used if per-agent assignment not specified)
        self.default_llm: LLMProvider = self.claude_provider or self.gemini_provider  # type: ignore[assignment]
        if self.default_llm is None:
            raise ValueError(
                "No LLM provider available. Set LLM_PROVIDER to 'claude' or 'gemini' "
                "and provide the corresponding API key (ANTHROPIC_API_KEY or GEMINI_API_KEY)."
            )

        # -- Create tools and memory --
        self.tool_registry = ToolRegistry(settings) if settings.search_enabled else None
        self._memory: ContextMemory | None = None  # Created per-run in supervisor_loop

        # Keep old ClaudeClient for backwards compat with agents not yet migrated
        # Only create it when Claude is available (api key present or provider is claude)
        if settings.llm_provider in ("claude", "both") or settings.anthropic_api_key:
            self.llm = ClaudeClient(
                model=settings.co_sci_model,
                api_key=settings.anthropic_api_key,
                timeout_sec=settings.anthropic_timeout_sec,
                max_output_tokens=settings.anthropic_max_output_tokens,
                temperature=settings.anthropic_temperature,
            )
        else:
            self.llm = None  # type: ignore[assignment]

        # -- Helper to get the right LLM for each agent --
        def _get_llm(agent_name: str) -> LLMProvider:
            if settings.llm_provider == "both":
                assignment = getattr(settings, f"{agent_name}_llm", "claude")
                if assignment == "gemini" and self.gemini_provider:
                    return self.gemini_provider
            return self.default_llm

        # -- Create tools per agent --
        def _get_tools(agent_name: str) -> list:
            if self.tool_registry:
                return self.tool_registry.get_tools_for_agent(agent_name)
            return []

        # -- Initialize agents with new interfaces --
        self.generation = GenerationAgent(_get_llm("generation"), _get_tools("generation"))
        self.reflection = ReflectionAgent(
            _get_llm("reflection"), _get_tools("reflection"),
            sequential=settings.reflection_sequential_passes,
        )
        self.proximity = ProximityAgent()
        self.ranking = RankingAgent(_get_llm("ranking"), k_factor=settings.tournament_k_factor)
        self.evolution = EvolutionAgent(_get_llm("evolution"), _get_tools("evolution"))
        self.meta_review_agent = MetaReviewAgent(_get_llm("meta_review"), _get_tools("meta_review"))

        # -- Experiment Designer (upstream PI agent for protocol drafting) --
        from co_scientist.agents.experiment_designer import ExperimentDesigner
        self.experiment_designer = ExperimentDesigner(
            self.default_llm,
            _get_tools("generation"),
        )

        # -- Post-supervisor agents (all use LLMProvider) --
        self.experiment_designer_agent = ExperimentDesignerAgent(
            _get_llm("experiment_designer"), _get_tools("experiment_designer"),
        )
        self.coding = CodingAgent(
            _get_llm("coding"), _get_tools("coding"),
        )
        self.verdict_tribunal = VerdictTribunalAgent(
            _get_llm("verdict_tribunal"), _get_tools("verdict_tribunal"),
        )
        self.viz_agent = VisualizationAgent(
            _get_llm("visualization"), _get_tools("visualization"),
        )
        self.paper_writer = PaperWriterAgent(
            builder=LatexBuilder(settings.paper_template_path),
            llm=_get_llm("paper_writer"),
            tools=_get_tools("paper_writer"),
            num_candidates=settings.paper_section_candidates,
            num_reviewers=settings.paper_num_reviewers,
        )
        self.reproducibility = ReproducibilityAgent(
            _get_llm("reproducibility"), _get_tools("reproducibility"),
        )

        # -- Analysis engines (pure math, no LLM) --
        self.stats_engine = StatisticsEngine(
            significance_level=settings.experiment_significance_level,
            conformal_coverage=settings.conformal_coverage,
        )
        self.thompson = ThompsonScheduler(
            alpha_prior=settings.thompson_alpha_prior,
            beta_prior=settings.thompson_beta_prior,
        )

        # -- Verdict engine (old, kept for compat) --
        if self.llm is not None:
            self.verdicts_engine = VerdictEngine(self.llm)
        else:
            self.verdicts_engine = None  # type: ignore[assignment]

        self.lab = LabManagerAgent(settings)

        # -- Experiment Designer (PI Agent) + Review Committee --
        self.experiment_designer = ExperimentDesigner(
            self.default_llm,
            _get_tools("experiment_designer"),
        )

        # Create OpenAI provider for committee if key available
        openai_provider = None
        if settings.openai_api_key:
            from co_scientist.llm.providers import OpenAIProvider
            openai_provider = OpenAIProvider(
                model=settings.openai_model,
                api_key=settings.openai_api_key,
                max_output_tokens=settings.openai_max_output_tokens,
                temperature=settings.openai_temperature,
            )

        self.review_committee = ReviewCommittee(
            claude_provider=self.claude_provider,
            gemini_provider=self.gemini_provider,
            openai_provider=openai_provider,
            tools=_get_tools("experiment_designer"),
        )

        # -- Ingestion --
        self.ingestion = ResearchIngestionService()
        self.gap_mining = GapMiningService(self.llm) if self.llm is not None else None  # type: ignore[arg-type]

        # -- Graph expander for Seed & Expand --
        self.graph_expander = None
        if settings.seed_expand_enabled:
            from co_scientist.tools import GraphExpander, AcademicSearchTool
            academic = AcademicSearchTool(
                openalex_email=settings.search_openalex_email,
                semantic_scholar_api_key=settings.search_semantic_scholar_api_key,
            )
            self.graph_expander = GraphExpander(academic_search=academic)

        self.state_store = StateStore(settings.run_root)

    # -- helpers to bridge PipelineState <-> ResearchState --
    def _get_state(self, gs: PipelineState) -> ResearchState:
        return gs["research_state"]

    def _save(self, gs: PipelineState, node_name: Optional[str] = None) -> None:
        state = self._get_state(gs)
        self.state_store.save(gs["run_id"], state)
        if node_name:
            self.state_store.save_checkpoint(gs["run_id"], node_name, state)
        self.state_store.prune_checkpoints(gs["run_id"])

    def _should_skip(self, gs: PipelineState, node_name: str) -> bool:
        """Return True if this node was already completed in a previous run."""
        resume_after = gs.get("_resume_after")
        if not resume_after:
            return False
        # The ordered node names in the pipeline
        node_order = [
            "ingest", "mine_gaps", "supervisor_loop", "experiment_design",
            "adaptive_execute", "statistical_analysis", "verdict_tribunal",
            "visualization", "multi_pass_paper", "reproducibility_package",
            "compile_pdf_remote",
        ]
        try:
            resume_idx = node_order.index(resume_after)
            current_idx = node_order.index(node_name)
        except ValueError:
            return False
        return current_idx <= resume_idx

    # -- node functions --
    def ingest(self, gs: PipelineState) -> dict:
        if self._should_skip(gs, "ingest"):
            logger.info("[node] ingest -- SKIPPED (resuming)")
            return {"research_state": self._get_state(gs)}
        logger.info("[node] ingest -- Fetching papers for: %s", gs["goal"][:80])
        state = self._get_state(gs)

        # Seed & Expand (if enabled)
        if self.graph_expander:
            try:
                graph_papers = self.graph_expander.expand(
                    gs["goal"], max_papers=self.settings.seed_expand_max_papers,
                )
                logger.info("Seed & Expand found %d papers", len(graph_papers))
                state.papers.extend(graph_papers)
            except Exception as exc:
                logger.warning("Seed & Expand failed: %s", exc)

        # Existing keyword-based ingestion
        keyword_papers = self.ingestion.ingest(gs["goal"], limit_per_source=20)
        state.papers.extend(keyword_papers)

        # Deduplicate
        state.papers = self._dedupe_papers(state.papers)
        logger.info("Total papers after dedup: %d", len(state.papers))
        self._save(gs, "ingest")
        return {"research_state": state}

    @staticmethod
    def _dedupe_papers(papers: list) -> list:
        """Deduplicate papers by normalized title."""
        import re
        seen: set = set()
        deduped: list = []
        for p in papers:
            key = re.sub(r"[^a-z0-9]+", " ", p.title.lower()).strip()
            if key not in seen:
                seen.add(key)
                deduped.append(p)
        return deduped

    def mine_gaps(self, gs: PipelineState) -> dict:
        if self._should_skip(gs, "mine_gaps"):
            logger.info("[node] mine_gaps -- SKIPPED (resuming)")
            return {"research_state": self._get_state(gs)}
        logger.info("[node] mine_gaps -- Analyzing literature for research gaps...")
        state = self._get_state(gs)
        if self.gap_mining is None:
            logger.warning("GapMiningService unavailable (no ClaudeClient); skipping gap mining")
            state.gaps = []
        else:
            state.gaps = self.gap_mining.identify_gaps(gs["goal"], state.papers, limit=8)
        logger.info("   → Identified %d research gaps", len(state.gaps))


        run_dir = Path(gs["run_dir"])
        _write_literature_review(run_dir, state)
        _write_gap_report(run_dir, state)
        self._save(gs, "mine_gaps")
        return {"research_state": state}

    def generate(self, gs: PipelineState) -> dict:
        iteration = gs.get("iteration", 0)
        logger.info("[node] generate -- Generating hypotheses (iteration %d)...", iteration)
        state = self._get_state(gs)

        # Set memory on agent (per-run)
        if self._memory:
            self.generation.memory = self._memory

        # Determine modes based on settings and iteration
        modes = ["literature_exploration"]
        if self.settings.generation_enable_debates and self.generation.tools:
            modes.append("simulated_debate")
        if self.settings.generation_enable_assumptions and self.generation.tools:
            modes.append("assumption_identification")
        if self.settings.generation_enable_expansion and iteration > 0 and self.generation.tools:
            modes.append("research_expansion")

        count_per_mode = max(1, gs["top_k"] // len(modes))

        for mode in modes:
            try:
                generated = self.generation.run(
                    goal=gs["goal"],
                    gaps=state.gaps,
                    papers=state.papers,
                    count=count_per_mode,
                    iteration=state.iteration,
                    meta_feedback=(state.meta_review.prompt_feedback if state.meta_review else ""),
                    existing_titles=[h.title for h in state.hypotheses],
                    constraints=state.constraints,
                    mode=mode,
                )
                state.hypotheses.extend(generated)
                logger.info("Generated %d hypotheses in %s mode", len(generated), mode)
            except Exception as exc:
                logger.warning("Generation mode %s failed: %s", mode, exc)

        logger.info("Total hypotheses after generate: %d", len(state.hypotheses))
        return {"research_state": state}

    def reflect(self, gs: PipelineState) -> dict:
        state = self._get_state(gs)
        if self._memory:
            self.reflection.memory = self._memory
        pending = [h for h in state.hypotheses if h.status == HypothesisStatus.PENDING]
        logger.info("[node] reflect -- Reviewing %d pending hypotheses...", len(pending))

        def _review_one(h: Hypothesis) -> ReviewBundle:
            return self.reflection.run(h, state.papers, constraints=state.constraints, state=state)

        if len(pending) > 1:
            # Parallel reflection — up to 4 concurrent reviews
            with ThreadPoolExecutor(max_workers=min(4, len(pending))) as pool:
                future_to_h = {pool.submit(_review_one, h): h for h in pending}
                for future in as_completed(future_to_h):
                    h = future_to_h[future]
                    try:
                        review = future.result()
                        state.reviews.append(review)
                        h.status = HypothesisStatus.REVIEWED
                        logger.info("Reviewed: %s", h.title[:60])
                    except Exception as exc:
                        logger.warning("Reflection failed for %s: %s", h.title[:40], exc)
        else:
            for h in pending:
                review = _review_one(h)
                state.reviews.append(review)
                h.status = HypothesisStatus.REVIEWED
                logger.info("Reviewed: %s", h.title[:60])

        logger.info("Completed %d reviews (total: %d)", len(pending), len(state.reviews))
        return {"research_state": state}

    def rank(self, gs: PipelineState) -> dict:
        logger.info("[node] rank — Running Elo tournament (%d matches)...", gs["tournament_matches"])
        state = self._get_state(gs)
        prox = self.proximity.run(state.hypotheses)
        matches = self.ranking.run_tournament(
            hypotheses=state.hypotheses,
            proximity=prox,
            num_matches=gs["tournament_matches"],
        )
        state.matches.extend(matches)
        top = sorted(
            state.hypotheses,
            key=lambda h: conservative_score(h.trueskill_mu, h.trueskill_sigma),
            reverse=True,
        )[:3]
        for h in top:
            logger.info(
                "   -> Top: %s (TrueSkill mu=%.1f, sigma=%.1f, Elo=%.0f)",
                h.title[:50], h.trueskill_mu, h.trueskill_sigma, h.elo_score,
            )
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
        logger.info("   -> Iteration %d complete — meta-review generated", state.iteration)
        self._save(gs, "meta_review")
        return {"research_state": state, "iteration": state.iteration}

    def supervisor_loop(self, gs: PipelineState) -> dict:
        """Dynamic supervisor-driven orchestration loop."""
        if self._should_skip(gs, "supervisor_loop"):
            logger.info("[node] supervisor_loop -- SKIPPED (resuming)")
            return {"research_state": self._get_state(gs)}
        state = self._get_state(gs)

        # Create memory for this run
        run_dir = Path(gs["run_dir"])
        memory = ContextMemory(run_dir)
        self._memory = memory

        # Store run_id so the supervisor can match pending expert input
        memory.write("run_id", gs["run_id"])

        # Set memory on all agents that support it
        self.generation.memory = memory
        self.reflection.memory = memory
        self.evolution.memory = memory
        self.meta_review_agent.memory = memory

        # Create supervisor with the correct LLM
        supervisor_llm = self.default_llm
        if self.settings.llm_provider == "both":
            assignment = self.settings.supervisor_llm
            if assignment == "gemini" and self.gemini_provider:
                supervisor_llm = self.gemini_provider

        supervisor = SupervisorAgent(supervisor_llm, memory, self.settings)

        agents = {
            "generation": self.generation,
            "reflection": self.reflection,
            "ranking": self.ranking,
            "proximity": self.proximity,
            "evolution": self.evolution,
            "meta_review": self.meta_review_agent,
        }

        state = supervisor.run(state, agents)

        # Persist memory and state
        memory.save()
        self._save(gs, "supervisor_loop")
        return {"research_state": state}

    def experiment_design(self, gs: PipelineState) -> dict:
        """PI Agent drafts protocol, Committee reviews, revision loop.

        If the committee repeatedly rejects the protocol (both attempts fail),
        the feedback is stored in context memory so the supervisor loop can
        use it to refine hypotheses in future runs.
        """
        if self._should_skip(gs, "experiment_design"):
            logger.info("[node] experiment_design -- SKIPPED (resuming)")
            return {"research_state": self._get_state(gs)}
        state = self._get_state(gs)
        run_dir = Path(gs["run_dir"])

        # Get top hypothesis by composite score (or TrueSkill if no composite)
        top = sorted(
            state.hypotheses,
            key=lambda h: h.composite_score if h.composite_score != 0.0 else
            conservative_score(h.trueskill_mu, h.trueskill_sigma),
            reverse=True,
        )

        if not top:
            logger.warning("[node] experiment_design -- No hypotheses available")
            return {"research_state": state}

        winner = top[0]
        logger.info(
            "[node] experiment_design -- Drafting protocol for: %s",
            winner.title[:60],
        )

        # Draft protocol with full research context
        protocol = self.experiment_designer.draft_protocol(
            hypothesis=winner,
            papers=state.papers,
            gaps=state.gaps,
            reviews=state.reviews,
            meta_review=state.meta_review,
            goal=gs["goal"],
        )

        # Review loop (max 2 retries)
        approved = False
        last_review = None
        for attempt in range(2):
            review = self.review_committee.review_protocol(protocol)
            last_review = review
            logger.info(
                "Committee review (attempt %d): %s", attempt + 1, review["status"]
            )

            if review["status"] == "APPROVED":
                approved = True
                break

            # Revise based on feedback
            protocol = self.experiment_designer.revise_protocol(
                protocol, review["consolidated_feedback"]
            )

        # If still rejected after 2 attempts, store feedback for future reference
        if not approved and last_review:
            logger.warning(
                "Protocol for '%s' was NOT approved after 2 attempts. "
                "Storing committee feedback for future hypothesis refinement.",
                winner.title[:60],
            )
            # Store rejection feedback on the hypothesis itself
            winner.critique += (
                f"\n\n[PROTOCOL REJECTED] Committee feedback: "
                f"{last_review.get('consolidated_feedback', 'No details')}"
            )
            # Also store in context memory so the supervisor can see it
            if self._memory:
                existing_feedback = self._memory.read("protocol_rejection_feedback", default="")
                self._memory.write(
                    "protocol_rejection_feedback",
                    existing_feedback + f"\n\nHypothesis '{winner.title}': "
                    f"{last_review.get('consolidated_feedback', '')}"
                )

        # Save protocol to disk (even if rejected — marked in the file)
        protocol_dir = run_dir / "protocols"
        protocol_dir.mkdir(parents=True, exist_ok=True)
        status_tag = "approved" if approved else "needs_revision"
        protocol_path = protocol_dir / f"{winner.id[:8]}_{status_tag}_protocol.md"

        # Add header with approval status
        header = (
            f"<!-- Status: {'APPROVED' if approved else 'REJECTED (needs revision)'} -->\n"
            f"<!-- Hypothesis: {winner.title} -->\n"
            f"<!-- Hypothesis ID: {winner.id} -->\n\n"
        )
        protocol_path.write_text(header + protocol, encoding="utf-8")
        logger.info("Protocol saved to %s (status: %s)", protocol_path, status_tag)

        self._save(gs, "experiment_design")
        return {"research_state": state}

    def code_and_execute(self, gs: PipelineState) -> dict:
        logger.info("[node] code_and_execute -- Generating experiment code & running on Lambda...")

        state = self._get_state(gs)
        if self.coding is None:
            logger.warning("CodingAgent unavailable; skipping code_and_execute")
            return {"research_state": state}
        run_dir = Path(gs["run_dir"])
        top = sorted(
            state.hypotheses,
            key=lambda h: conservative_score(h.trueskill_mu, h.trueskill_sigma),
            reverse=True,
        )[:gs["top_k"]]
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
        logger.info("[node] analyze -- Analyzing experiment results & computing verdicts...")

        state = self._get_state(gs)
        run_dir = Path(gs["run_dir"])
        if self.verdicts_engine is None:
            logger.warning("VerdictEngine unavailable; skipping analysis")
            return {"research_state": state}
        top = sorted(
            state.hypotheses,
            key=lambda h: conservative_score(h.trueskill_mu, h.trueskill_sigma),
            reverse=True,
        )[:gs["top_k"]]
        try:
            state.verdicts = self.verdicts_engine.evaluate(top, state.runs)
            for v in state.verdicts:
                logger.info("   → Verdict: %s (confidence=%.2f)", v.verdict, v.confidence)
        except Exception as exc:
            logger.warning("   ⚠️ Verdict analysis failed (non-fatal): %s", exc)
            state.verdicts = []
        try:
            _write_analysis_report(run_dir, state)
        except Exception as exc:
            logger.warning("Report writing failed (non-fatal): %s", exc)
        return {"research_state": state}

    def write_paper(self, gs: PipelineState) -> dict:
        logger.info("[node] write_paper -- Generating research paper...")

        state = self._get_state(gs)
        if self.paper_writer is None:
            logger.warning("PaperWriterAgent unavailable; skipping paper writing")
            self._save(gs, "write_paper")
            return {"research_state": state}
        run_dir = Path(gs["run_dir"])
        top = sorted(
            state.hypotheses,
            key=lambda h: conservative_score(h.trueskill_mu, h.trueskill_sigma),
            reverse=True,
        )[:gs["top_k"]]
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
            logger.error("Paper writing failed: %s", exc)
        self._save(gs, "write_paper")
        return {"research_state": state}

    # -- New post-supervisor nodes --

    def adaptive_execute(self, gs: PipelineState) -> dict:
        """Execute experiments with Thompson Sampling scheduling and cascading phases."""
        if self._should_skip(gs, "adaptive_execute"):
            logger.info("[node] adaptive_execute -- SKIPPED (resuming)")
            return {"research_state": self._get_state(gs)}
        logger.info("[node] adaptive_execute -- Running adaptive experiment execution...")
        state = self._get_state(gs)
        run_dir = Path(gs["run_dir"])

        if state.thompson_state:
            self.thompson = ThompsonScheduler.from_dict(state.thompson_state)

        top = sorted(state.hypotheses, key=lambda h: h.elo_score, reverse=True)[:gs["top_k"]]
        h_by_id = {h.id: h for h in top}

        # Generate structured experiment designs if not already present
        if not state.experiment_designs:
            state.experiment_designs = self.experiment_designer_agent.design_batch(
                hypotheses=top, constraints=state.constraints, phase=1,
            )
            for h in top:
                self.thompson.register(h.id)
            state.thompson_state = self.thompson.to_dict()
            logger.info("   -> Designed %d experiments", len(state.experiment_designs))

        design_by_h = {d.hypothesis_id: d for d in state.experiment_designs}

        schedule = self.thompson.get_schedule_order()
        if not schedule:
            schedule = [h.id for h in top]

        runs: List[ExperimentRun] = []
        for idx, h_id in enumerate(schedule, start=1):
            h = h_by_id.get(h_id)
            if h is None:
                continue
            design = design_by_h.get(h_id)
            try:
                logger.info("   -> [%d/%d] Building experiment for: %s", idx, len(schedule), h.title[:50])
                h_dir = run_dir / f"h_{idx}_{h.id}"
                h_dir.mkdir(parents=True, exist_ok=True)
                if design:
                    plan = self.coding.build_from_design(design, h, constraints=state.constraints)
                else:
                    plan = self.coding.build_experiment_plan(h, constraints=state.constraints)
                plan.benchmark_tasks = plan.benchmark_tasks[:1]
                plan.baselines = plan.baselines[:2]
                plan.seeds = plan.seeds[:1]
                state.experiment_plans.append(plan)
                workspace = self.coding.write_workspace(plan, h, h_dir, constraints=state.constraints)
                if gs.get("execute_remote", True):
                    run = self.lab.execute_cascading(
                        hypothesis=h, workspace_dir=workspace, run_dir=h_dir,
                        design=design, coding_agent=self.coding,
                    )
                else:
                    run = None
                if run is not None:
                    runs.append(run)
                    success = run.status == "COMPLETED"
                    self.thompson.update(h_id, success)
                    if not success:
                        self.thompson.terminate(h_id)
            except Exception as exc:
                logger.warning("   -> Experiment %d failed (non-fatal): %s", idx, exc)
                runs.append(ExperimentRun(hypothesis_id=h.id, status="FAILED", stderr=str(exc)))
                self.thompson.update(h_id, False)
                self.thompson.terminate(h_id)

        state.runs.extend(runs)
        state.thompson_state = self.thompson.to_dict()
        self._aggregate_run_results(run_dir)
        logger.info("   -> Completed %d experiment runs", len(runs))
        self._save(gs, "adaptive_execute")
        return {"research_state": state}

    @staticmethod
    def _aggregate_run_results(run_dir: Path) -> None:
        """Merge all h_*/run_results.json into run_dir/run_results.json."""
        from datetime import datetime, timezone
        all_results: list = []
        for h_dir in sorted(run_dir.glob("h_*")):
            rr = h_dir / "run_results.json"
            if rr.exists():
                try:
                    data = json.loads(rr.read_text(encoding="utf-8"))
                    for entry in data.get("results", []):
                        if isinstance(entry, dict):
                            all_results.append(entry)
                except Exception as exc:
                    logger.debug("Skipping malformed run_results.json in %s: %s", h_dir, exc)
        if not all_results:
            return
        agg: dict = {}
        counts: dict = {}
        for entry in all_results:
            metrics = entry.get("metrics", {})
            if isinstance(metrics, dict):
                am = metrics.get("aggregate_metrics", {})
                if isinstance(am, dict):
                    for k, v in am.items():
                        if isinstance(v, (int, float)):
                            agg[k] = agg.get(k, 0.0) + float(v)
                            counts[k] = counts.get(k, 0) + 1
        aggregated = {k: agg[k] / counts[k] for k in agg if counts.get(k, 0) > 0}
        payload = {
            "run_id": run_dir.name, "results": all_results,
            "result_count": len(all_results), "aggregated_metrics": aggregated,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        (run_dir / "run_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def statistical_analysis(self, gs: PipelineState) -> dict:
        """Run statistical analysis on experiment results."""
        if self._should_skip(gs, "statistical_analysis"):
            logger.info("[node] statistical_analysis -- SKIPPED (resuming)")
            return {"research_state": self._get_state(gs)}
        logger.info("[node] statistical_analysis -- Analyzing results...")
        import re as _re
        state = self._get_state(gs)
        run_dir = Path(gs["run_dir"])
        top = sorted(state.hypotheses, key=lambda h: h.elo_score, reverse=True)[:gs["top_k"]]
        runs_by_h = {r.hypothesis_id: r for r in state.runs}
        analyses: List[StatisticalAnalysis] = []
        for h in top:
            run = runs_by_h.get(h.id)
            if not run or not run.metrics:
                analyses.append(StatisticalAnalysis(hypothesis_id=h.id, summary="No data."))
                continue
            by_config = run.metrics.get("by_config", {}) if isinstance(run.metrics, dict) else {}
            candidate_results: Dict[str, List[float]] = {}
            baseline_results: Dict[str, Dict[str, List[float]]] = {}
            # Normalize metric names (LLM code uses different names)
            _ACC_KEYS = {"top1", "accuracy", "test_accuracy", "val_accuracy", "acc"}
            _PARAM_KEYS = {"params", "parameter_count", "num_params", "total_params"}
            def _normalize_key(k: str) -> str:
                if k in _ACC_KEYS:
                    return "top1"
                if k in _PARAM_KEYS:
                    return "params"
                return k
            for ck, cm in by_config.items():
                if not isinstance(cm, dict):
                    continue
                bl_m = _re.search(r"baseline=([^|]+)", str(ck))
                bl = bl_m.group(1) if bl_m else "unknown"
                for mk, mv in cm.items():
                    if isinstance(mv, (int, float)) and mv != 0:
                        nk = _normalize_key(mk)
                        if bl == "candidate":
                            candidate_results.setdefault(nk, []).append(float(mv))
                        else:
                            baseline_results.setdefault(bl, {}).setdefault(nk, []).append(float(mv))
            try:
                result = self.stats_engine.analyze_hypothesis(candidate_results, baseline_results)
                comparisons = [
                    ComparisonResult(
                        baseline=c.get("baseline", "?"), candidate_mean=c.get("candidate_mean", 0),
                        baseline_mean=c.get("baseline_mean", 0), p_value=c.get("p_value", 1),
                        effect_size=c.get("effect_size", 0), ci_lower=c.get("ci_lower", 0),
                        ci_upper=c.get("ci_upper", 0),
                        significant=c.get("significant_corrected", c.get("significant", False)),
                    ) for c in result.get("comparisons", [])
                ]
                analyses.append(StatisticalAnalysis(
                    hypothesis_id=h.id, comparisons=comparisons,
                    conformal_lower=result.get("conformal_lower", 0),
                    conformal_upper=result.get("conformal_upper", 0),
                    conformal_coverage=self.settings.conformal_coverage,
                    overall_significant=result.get("overall_significant", False),
                    summary=f"{len(comparisons)} comparisons.",
                ))
            except Exception as exc:
                analyses.append(StatisticalAnalysis(hypothesis_id=h.id, summary=f"Failed: {exc}"))
        state.statistical_analyses = analyses
        try:
            _write_analysis_report(run_dir, state)
        except Exception as exc:
            logger.warning("Report writing failed (non-fatal): %s", exc)
        self._save(gs, "statistical_analysis")
        return {"research_state": state}

    def verdict_tribunal_node(self, gs: PipelineState) -> dict:
        """Adversarial verdict tribunal."""
        if self._should_skip(gs, "verdict_tribunal"):
            logger.info("[node] verdict_tribunal -- SKIPPED (resuming)")
            return {"research_state": self._get_state(gs)}
        logger.info("[node] verdict_tribunal -- Deliberating verdicts...")
        state = self._get_state(gs)
        top = sorted(state.hypotheses, key=lambda h: h.elo_score, reverse=True)[:gs["top_k"]]
        deliberations = self.verdict_tribunal.deliberate_batch(top, state.runs, state.statistical_analyses)
        state.verdict_deliberations = deliberations
        state.verdicts = [
            HypothesisVerdict(
                hypothesis_id=d.hypothesis_id, verdict=d.final_verdict, confidence=d.confidence,
                raw_model_confidence=d.confidence,
                reasoning=f"Tribunal: {len(d.judge_votes)} judges, {len(d.dissenting_opinions)} dissenting.",
            ) for d in deliberations
        ]
        self._save(gs, "verdict_tribunal")
        return {"research_state": state}

    def visualization(self, gs: PipelineState) -> dict:
        """Generate figures."""
        if self._should_skip(gs, "visualization"):
            logger.info("[node] visualization -- SKIPPED (resuming)")
            return {"research_state": self._get_state(gs)}
        logger.info("[node] visualization -- Generating figures...")
        state = self._get_state(gs)
        run_dir = Path(gs["run_dir"])
        top = sorted(state.hypotheses, key=lambda h: h.elo_score, reverse=True)[:gs["top_k"]]
        try:
            state.figure_paths = self.viz_agent.generate_figures(
                top, state.runs, state.statistical_analyses,
                state.verdict_deliberations, run_dir / "paper" / "figures",
            )
        except Exception as exc:
            logger.warning("Visualization failed: %s", exc)
            state.figure_paths = []
        self._save(gs, "visualization")
        return {"research_state": state}

    def multi_pass_paper(self, gs: PipelineState) -> dict:
        """Multi-pass paper writing."""
        if self._should_skip(gs, "multi_pass_paper"):
            logger.info("[node] multi_pass_paper -- SKIPPED (resuming)")
            return {"research_state": self._get_state(gs)}
        logger.info("[node] multi_pass_paper -- Generating paper...")
        state = self._get_state(gs)
        run_dir = Path(gs["run_dir"])
        top = sorted(state.hypotheses, key=lambda h: h.elo_score, reverse=True)[:gs["top_k"]]
        bib = BibManager()
        try:
            self.paper_writer.write(
                goal=gs["goal"], papers=state.papers, hypotheses=top,
                verdicts=state.verdicts, run_dir=run_dir, constraints=state.constraints,
                analyses=state.statistical_analyses, deliberations=state.verdict_deliberations,
                figure_paths=state.figure_paths, bib_manager=bib, runs=state.runs,
            )
        except Exception as exc:
            logger.error("Paper writing failed: %s", exc)
        self._save(gs, "multi_pass_paper")
        return {"research_state": state}

    def reproducibility_package(self, gs: PipelineState) -> dict:
        """Generate reproducibility package."""
        if self._should_skip(gs, "reproducibility_package"):
            logger.info("[node] reproducibility_package -- SKIPPED (resuming)")
            return {"research_state": self._get_state(gs)}
        logger.info("[node] reproducibility_package -- Generating...")
        state = self._get_state(gs)
        run_dir = Path(gs["run_dir"])
        try:
            self.reproducibility.generate(
                sorted(state.hypotheses, key=lambda h: h.elo_score, reverse=True)[:gs["top_k"]],
                state.experiment_plans, state.runs, state.statistical_analyses, run_dir,
            )
        except Exception as exc:
            logger.warning("Reproducibility failed: %s", exc)
        self._save(gs, "reproducibility_package")
        return {"research_state": state}

    def compile_pdf_remote(self, gs: PipelineState) -> dict:
        """Compile LaTeX to PDF on the Lambda instance."""
        if not gs.get("execute_remote", True):
            logger.info("[node] compile_pdf_remote — skipped (no remote execution)")
            return {}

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
# Report helpers (moved from pipeline.py so both paths can use them)
# ---------------------------------------------------------------------------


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
    """Construct and return the (uncompiled) LangGraph StateGraph.

    The iterative generate/reflect/rank/evolve/meta_review loop is now
    managed by the ``SupervisorAgent`` inside the ``supervisor_loop`` node,
    replacing the previous fixed conditional routing.
    """
    nodes = PipelineNodes(settings)

    graph = StateGraph(PipelineState)

    # Pre-supervisor nodes
    graph.add_node("ingest", nodes.ingest)
    graph.add_node("mine_gaps", nodes.mine_gaps)
    graph.add_node("supervisor_loop", nodes.supervisor_loop)

    # Post-supervisor 8-stage pipeline
    graph.add_node("experiment_design", nodes.experiment_design)
    graph.add_node("adaptive_execute", nodes.adaptive_execute)
    graph.add_node("statistical_analysis", nodes.statistical_analysis)
    graph.add_node("verdict_tribunal", nodes.verdict_tribunal_node)
    graph.add_node("visualization", nodes.visualization)
    graph.add_node("multi_pass_paper", nodes.multi_pass_paper)
    graph.add_node("reproducibility_package", nodes.reproducibility_package)
    graph.add_node("compile_pdf_remote", nodes.compile_pdf_remote)

    graph.add_edge(START, "ingest")
    graph.add_edge("ingest", "mine_gaps")
    graph.add_edge("mine_gaps", "supervisor_loop")
    graph.add_edge("supervisor_loop", "experiment_design")
    graph.add_edge("experiment_design", "adaptive_execute")
    graph.add_edge("adaptive_execute", "statistical_analysis")
    graph.add_edge("statistical_analysis", "verdict_tribunal")
    graph.add_edge("verdict_tribunal", "visualization")
    graph.add_edge("visualization", "multi_pass_paper")
    graph.add_edge("multi_pass_paper", "reproducibility_package")
    graph.add_edge("reproducibility_package", "compile_pdf_remote")
    graph.add_edge("compile_pdf_remote", END)

    return graph
