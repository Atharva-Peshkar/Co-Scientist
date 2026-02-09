"""Supervisor Agent — manages the worker task queue and allocates resources.

From the paper: "The Supervisor agent manages the worker task queue, assigns
specialized agents to these processes, and allocates computational resources."

The supervisor runs the main research loop.  Each iteration it:
1. Calculates statistics about the current research state.
2. Asks the LLM to decide what tasks to run next.
3. Dispatches each task to the appropriate agent.
4. Writes updated stats to Context Memory.
5. Checks the terminal condition (max iterations / LLM stop signal / Elo
   convergence).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from co_scientist.config import Settings
from co_scientist.llm.providers import LLMProvider
from co_scientist.memory import ContextMemory
from co_scientist.models import Hypothesis, HypothesisStatus, ResearchState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Supervisor Agent
# ---------------------------------------------------------------------------

class SupervisorAgent:
    """Orchestrates the research loop by delegating work to specialised agents."""

    def __init__(
        self,
        llm: LLMProvider,
        memory: ContextMemory,
        settings: Settings,
    ) -> None:
        self.llm = llm
        self.memory = memory
        self.settings = settings

    # ------------------------------------------------------------------
    # Research plan parsing (Paper Section 3.2)
    # ------------------------------------------------------------------

    def _parse_research_plan(self, state: ResearchState) -> None:
        """Parse the research goal into structured evaluation criteria (Paper Section 3.2)."""
        result = self.llm.json(
            system=(
                "You are the **Chief Research Architect** of an elite scientific discovery engine.\n"
                "Your goal is to translate a scientist's high-level research intent into a structured, "
                "machine-readable Research Plan.\n\n"
                "You must infer the **implicit constraints** of the scientist's domain:\n"
                "- If they study drug repurposing, implicit constraints include: low toxicity, synthesizability, oral bioavailability\n"
                "- If they study transformer architectures, implicit constraints include: computational efficiency, scalability, reproducibility\n"
                "- If they study materials science, implicit constraints include: fabrication feasibility, cost, stability under operating conditions\n"
                "- If they study social science, implicit constraints include: ethical approval, sample representativeness, cultural generalizability\n"
                "- If they study aerospace engineering, implicit constraints include: safety margins, weight limits, regulatory compliance\n\n"
                "TASK:\n"
                "1. Analyze the research goal carefully\n"
                "2. Identify the specific scientific domain and sub-domain\n"
                "3. Infer standard success metrics for that domain (e.g., p-values for biology, accuracy/F1 for ML, yield % for chemistry)\n"
                "4. Define anti-goals: what the system should explicitly AVOID\n\n"
                "ANTI-HALLUCINATION: Only include constraints and criteria that are logically entailed by the "
                "research goal and domain. Do NOT invent requirements the scientist did not imply."
            ),
            prompt=(
                f"Research goal: {state.goal}\n\n"
                f"Constraints provided by the scientist: {json.dumps(state.constraints, default=str)}\n\n"
                "Return ONLY valid JSON with these fields:\n"
                "- domain: Primary research domain (e.g., 'molecular_biology', 'computer_vision', 'materials_science', 'clinical_medicine', 'aerospace')\n"
                "- evaluation_criteria: List of criteria for evaluating hypotheses, SPECIFIC to this domain (not generic)\n"
                "- constraints: List of hard constraints (budget, equipment, ethical, regulatory) — include both explicit and inferred\n"
                "- preferences: List of soft preferences (methodology style, risk tolerance, preferred experimental paradigms)\n"
                "- key_terms: 5-10 important technical terms for search queries in this specific sub-field\n"
                "- success_criteria: What would constitute a successful research outcome, with domain-appropriate metrics\n"
                "- anti_goals: What to explicitly AVOID (common pitfalls in this domain, e.g., 'overfitting to benchmark quirks' for ML, 'ignoring off-target effects' for drug discovery)"
            ),
            schema_hint={
                "domain": "string",
                "evaluation_criteria": ["string"],
                "constraints": ["string"],
                "preferences": ["string"],
                "key_terms": ["string"],
                "success_criteria": "string",
                "anti_goals": ["string"],
            },
        )
        # Store in context memory so all agents can access it
        self.memory.write("research_plan", result)
        logger.info("Research plan parsed: domain=%s, criteria=%s",
                     result.get("domain", "unknown"), result.get("evaluation_criteria", []))

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(
        self,
        state: ResearchState,
        agents: Dict[str, Any],
    ) -> ResearchState:
        """Main supervisor loop.  Runs until a terminal condition is reached.

        Args:
            state: Current :class:`ResearchState`.
            agents: Dict of agent instances keyed by role name::

                {
                    "generation": GenerationAgent,
                    "reflection": ReflectionAgent,
                    "ranking":    RankingAgent,
                    "proximity":  ProximityAgent,
                    "evolution":  EvolutionAgent,
                    "meta_review": MetaReviewAgent,
                }

        Returns:
            The updated :class:`ResearchState` after all iterations complete.
        """
        # Parse research plan from goal (Section 3.2)
        self._parse_research_plan(state)

        max_iter = self.settings.max_iterations
        logger.info(
            "Supervisor: starting research loop (max_iterations=%d, goal=%s)",
            max_iter, state.goal[:80],
        )

        for iteration in range(max_iter):
            state.iteration = iteration
            logger.info("=== Supervisor iteration %d / %d ===", iteration + 1, max_iter)

            # 0. Check for expert-in-the-loop input (Paper Section 3.4)
            self._process_expert_input(state)

            # 1. Calculate statistics
            stats = self._calculate_statistics(state)
            stats["iteration"] = iteration
            logger.info("Stats: %s", json.dumps(stats, default=str))

            # 2. Ask LLM what to do next
            tasks = self._decide_next_tasks(stats, state)
            logger.info("Planned tasks: %s", json.dumps(tasks, default=str))

            # 3. Execute each task (stop early if LLM signalled stop)
            stop_signalled = False
            for task in tasks:
                agent_name = task.get("agent", "")
                if agent_name == "__stop__":
                    if iteration < 2:
                        logger.info("Supervisor: ignoring early stop signal (min 2 iterations required)")
                        continue
                    stop_signalled = True
                    continue
                if agent_name not in agents:
                    logger.warning("Supervisor: unknown agent '%s', skipping", agent_name)
                    continue
                self._execute_task(task, state, agents)

            # 3b. Compute novelty scores (Devil's Advocate)
            if state.hypotheses and state.papers:
                try:
                    from co_scientist.agents.novelty import (
                        compute_novelty_distances,
                        compute_composite_scores,
                    )
                    compute_novelty_distances(state.hypotheses, state.papers)
                    compute_composite_scores(
                        state.hypotheses,
                        alpha=self.settings.novelty_quality_alpha,
                        iteration=iteration,
                        max_iterations=max_iter,
                        alpha_floor=self.settings.novelty_alpha_floor,
                    )
                except Exception as exc:
                    logger.warning("Supervisor: novelty scoring failed: %s", exc)

            # 3c. Cross-pollination — structural abstraction + adjacent field search
            if (
                self.settings.cross_pollination_enabled
                and iteration > 0
                and "generation" in agents
                and state.hypotheses
            ):
                try:
                    self._run_cross_pollination(state, agents["generation"])
                except Exception as exc:
                    logger.warning("Supervisor: cross-pollination failed: %s", exc)

            # 4. Write stats to Context Memory
            updated_stats = self._calculate_statistics(state)
            updated_stats["iteration"] = iteration
            self.memory.write("supervisor_stats", updated_stats)
            state.supervisor_stats = updated_stats

            # 5. Check terminal condition (includes LLM stop signal)
            if stop_signalled or self._check_terminal(updated_stats, iteration):
                logger.info("Supervisor: terminal condition reached at iteration %d", iteration)
                break

        logger.info(
            "Supervisor: loop finished after %d iterations, %d hypotheses total",
            state.iteration + 1, len(state.hypotheses),
        )
        return state

    # ------------------------------------------------------------------
    # Expert-in-the-loop (Paper Section 3.4)
    # ------------------------------------------------------------------

    def _process_expert_input(self, state: ResearchState) -> None:
        """Check for and process any expert-in-the-loop input.

        The API server writes pending feedback, hypotheses, and goal
        refinements to module-level dicts.  This method reads the run_id
        from context memory, retrieves pending items via the API helper,
        and applies them to the current research state so subsequent
        agent calls can incorporate them.
        """
        run_id = self.memory.read("run_id", default=None)
        if not run_id:
            return

        try:
            from co_scientist.api.server import get_pending_expert_input
            expert_input = get_pending_expert_input(run_id)
        except Exception as exc:
            logger.debug("Could not retrieve expert input: %s", exc)
            return

        # -- Process feedback ------------------------------------------------
        feedback_list = expert_input.get("feedback", [])
        if feedback_list:
            combined = "\n".join(f"- {f}" for f in feedback_list)
            logger.info("Expert feedback received:\n%s", combined[:300])
            # Append to meta-review feedback so ALL agents see it
            existing = self.memory.read("meta_review_feedback", default="") or ""
            self.memory.write(
                "meta_review_feedback",
                existing + f"\n\n## Expert Feedback (iteration {state.iteration})\n{combined}",
            )

        # -- Process injected hypotheses -------------------------------------
        hyp_list = expert_input.get("hypotheses", [])
        for hyp_data in hyp_list:
            new_hyp = Hypothesis(
                title=hyp_data.get("title", "Expert hypothesis"),
                description=hyp_data.get("description", ""),
                rationale=hyp_data.get("rationale", "Expert-provided"),
                proposal=hyp_data.get("proposal", ""),
                generation_mode="expert_injected",
                created_iteration=state.iteration,
            )
            state.hypotheses.append(new_hyp)
            logger.info("Expert hypothesis injected: %s", new_hyp.title[:60])

        # -- Process goal refinement -----------------------------------------
        new_goal = expert_input.get("goal_refinement")
        if new_goal:
            logger.info(
                "Goal refined by expert: %s -> %s",
                state.goal[:60], new_goal[:60],
            )
            state.goal = new_goal
            self.memory.write("goal_refined", True)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def _calculate_statistics(self, state: ResearchState) -> Dict[str, Any]:
        """Compute a snapshot of the current research state.

        Returns:
            Dict with keys: hypotheses_generated, hypotheses_reviewed,
            hypotheses_unreviewed, tournament_matches, top_elo, avg_elo,
            top_trueskill_mu, avg_trueskill_sigma, iteration.
        """
        from co_scientist.agents.ranking import conservative_score

        reviewed_ids = {r.hypothesis_id for r in state.reviews}
        all_hyps = state.hypotheses
        elo_scores = [h.elo_score for h in all_hyps] if all_hyps else [1200.0]
        ts_mus = [h.trueskill_mu for h in all_hyps] if all_hyps else [25.0]
        ts_sigmas = [h.trueskill_sigma for h in all_hyps] if all_hyps else [8.333]

        return {
            "hypotheses_generated": len(all_hyps),
            "hypotheses_reviewed": len(reviewed_ids),
            "hypotheses_unreviewed": len(all_hyps) - len(reviewed_ids),
            "tournament_matches": len(state.matches),
            "top_elo": max(elo_scores),
            "avg_elo": sum(elo_scores) / len(elo_scores),
            "top_trueskill_mu": max(ts_mus),
            "avg_trueskill_sigma": sum(ts_sigmas) / len(ts_sigmas),
            "iteration": state.iteration,
        }

    # ------------------------------------------------------------------
    # Task planning (LLM-driven)
    # ------------------------------------------------------------------

    def _decide_next_tasks(
        self,
        stats: Dict[str, Any],
        state: ResearchState,
    ) -> List[Dict[str, Any]]:
        """Ask the LLM to decide what tasks to run next.

        Returns:
            A list of task dicts, e.g.::

                [
                    {"agent": "generation", "mode": "literature_exploration", "count": 3},
                    {"agent": "reflection", "count": 5},
                    {"agent": "ranking"},
                    {"agent": "evolution"},
                    {"agent": "meta_review"},
                ]
        """
        # Prepend memory context
        memory_context = ""
        ctx = self.memory.get_agent_context("supervisor")
        if ctx:
            memory_context = f"{ctx}\n\n"

        system = (
            "You are the **Supervisor Agent** orchestrating an AI co-scientist system.\n"
            "You manage a team of specialized agents: Generation (creates hypotheses), "
            "Reflection (reviews them), Ranking (compares pairs via TrueSkill tournament), "
            "Proximity (computes similarity), Evolution (improves top hypotheses), and "
            "Meta-review (synthesizes feedback).\n\n"
            "Your task: Given the current research state and statistics, decide the OPTIMAL "
            "sequence of agent tasks for this iteration. Think strategically:\n\n"
            "STRATEGIC PRINCIPLES:\n"
            "- Early iterations (few hypotheses): prioritize GENERATION to build hypothesis diversity\n"
            "- After generation: prioritize REFLECTION so hypotheses get quality assessment before ranking\n"
            "- After reflection: run PROXIMITY then RANKING (proximity MUST precede ranking for informed match pairing)\n"
            "- After ranking: EVOLUTION to improve winners, META_REVIEW to capture learnings and guide next iteration\n"
            "- If all hypotheses are similar (low diversity), trigger research_expansion or simulated_debate generation modes\n"
            "- If TrueSkill sigma is still high (>5.0 average), more ranking matches are needed to resolve uncertainty\n"
            "- If the research plan specifies particular evaluation criteria, ensure agents focus on those\n\n"
            "DIMINISHING RETURNS AWARENESS:\n"
            "- Do NOT keep generating if you already have 15+ unreviewed hypotheses — review first\n"
            "- Do NOT keep ranking if sigma is already low (<3.0) — the ordering is stable\n"
            "- Signal STOP when: (a) top hypotheses have converged in quality, (b) multiple evolution rounds "
            "have not improved scores, or (c) the research landscape has been thoroughly explored\n\n"
            "You must return a JSON list of tasks."
        )
        prompt = (
            f"{memory_context}"
            f"Research goal: {state.goal}\n\n"
            f"Current statistics:\n{json.dumps(stats, indent=2, default=str)}\n\n"
            "Available agents and their capabilities:\n"
            "- generation: Generate new hypotheses. Params: mode (literature_exploration|simulated_debate|assumption_identification|research_expansion), count (int)\n"
            "- reflection: Review hypotheses. Params: count (int, number of unreviewed hypotheses to review)\n"
            "- ranking: Run TrueSkill tournament matches to rank hypotheses. No extra params.\n"
            "- proximity: Compute hypothesis similarity matrix. No extra params. MUST run before ranking.\n"
            "- evolution: Evolve top hypotheses into improved children. Params: max_children (int)\n"
            "- meta_review: Synthesize reviews, generate feedback, map research landscape. No extra params.\n\n"
            "ORDERING CONSTRAINTS:\n"
            "- proximity MUST come before ranking (ranking uses similarity for match pairing)\n"
            "- reflection SHOULD come before ranking (need reviewed hypotheses to rank meaningfully)\n"
            "- evolution SHOULD come after ranking (evolve the winners, not random hypotheses)\n"
            "- meta_review is best at the END of an iteration (summarizes everything that happened)\n\n"
            "You may also return {\"stop\": true} as one of the tasks to signal that "
            "the research is complete and the loop should terminate.\n\n"
            "Decide what to do next. Return a JSON list of task objects."
        )

        data = self.llm.json(
            system=system,
            prompt=prompt,
            schema_hint={
                "tasks": [
                    {"agent": "string", "mode": "string", "count": 0},
                ]
            },
        )

        # Handle different response formats
        if isinstance(data, dict):
            tasks = data.get("tasks", [])
            if not tasks and "agent" in data:
                # Single task returned as a dict
                tasks = [data]
        elif isinstance(data, list):
            tasks = data
        else:
            tasks = []

        # Validate tasks
        valid_tasks: List[Dict[str, Any]] = []
        for t in tasks:
            if not isinstance(t, dict):
                continue
            if t.get("stop"):
                logger.info("Supervisor: LLM signalled stop")
                valid_tasks.append({"agent": "__stop__"})
                continue
            agent_name = t.get("agent", "")
            if agent_name:
                valid_tasks.append(t)

        # Fallback: if LLM returned nothing useful, provide a sensible default
        if not valid_tasks:
            logger.warning("Supervisor: LLM returned no valid tasks, using defaults")
            valid_tasks = self._default_tasks(stats)

        return valid_tasks

    def _default_tasks(self, stats: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Provide a sensible default task list when the LLM gives no useful output."""
        tasks: List[Dict[str, Any]] = []
        if stats["hypotheses_generated"] < 5:
            tasks.append({"agent": "generation", "mode": "literature_exploration", "count": 5})
        if stats["hypotheses_unreviewed"] > 0:
            tasks.append({"agent": "reflection", "count": min(5, stats["hypotheses_unreviewed"])})
        if stats["hypotheses_reviewed"] >= 2:
            tasks.append({"agent": "proximity"})
            tasks.append({"agent": "ranking"})
        if stats["hypotheses_reviewed"] >= 4:
            tasks.append({"agent": "evolution", "max_children": 3})
        if stats["iteration"] > 0 and stats["iteration"] % 2 == 0:
            tasks.append({"agent": "meta_review"})
        return tasks or [{"agent": "generation", "mode": "literature_exploration", "count": 5}]

    # ------------------------------------------------------------------
    # Task execution
    # ------------------------------------------------------------------

    def _execute_task(
        self,
        task: Dict[str, Any],
        state: ResearchState,
        agents: Dict[str, Any],
    ) -> None:
        """Dispatch a single task to the appropriate agent.

        Modifies *state* in place.
        """
        agent_name = task.get("agent", "")

        if agent_name == "__stop__":
            return

        logger.info("Supervisor: executing task agent=%s params=%s", agent_name, task)

        try:
            if agent_name == "generation":
                self._run_generation(task, state, agents["generation"])

            elif agent_name == "reflection":
                self._run_reflection(task, state, agents["reflection"])

            elif agent_name == "proximity":
                self._run_proximity(state, agents["proximity"])

            elif agent_name == "ranking":
                self._run_ranking(state, agents)

            elif agent_name == "evolution":
                self._run_evolution(task, state, agents["evolution"])

            elif agent_name == "meta_review":
                self._run_meta_review(state, agents["meta_review"])

            else:
                logger.warning("Supervisor: unhandled agent '%s'", agent_name)

        except Exception:
            logger.exception("Supervisor: task failed (agent=%s)", agent_name)

    def _run_generation(
        self,
        task: Dict[str, Any],
        state: ResearchState,
        agent: Any,
    ) -> None:
        """Execute a generation task."""
        count = int(task.get("count", 5))
        mode = str(task.get("mode", "literature_exploration"))
        existing_titles = [h.title for h in state.hypotheses]

        meta_feedback = ""
        if state.meta_review:
            meta_feedback = state.meta_review.prompt_feedback

        new_hyps = agent.run(
            goal=state.goal,
            gaps=state.gaps,
            papers=state.papers,
            count=count,
            iteration=state.iteration,
            meta_feedback=meta_feedback,
            existing_titles=existing_titles,
            constraints=state.constraints,
            mode=mode,
        )
        state.hypotheses.extend(new_hyps)
        logger.info("Generation: produced %d new hypotheses", len(new_hyps))

    def _run_reflection(
        self,
        task: Dict[str, Any],
        state: ResearchState,
        agent: Any,
    ) -> None:
        """Execute a reflection task on unreviewed hypotheses."""
        reviewed_ids = {r.hypothesis_id for r in state.reviews}
        unreviewed = [h for h in state.hypotheses if h.id not in reviewed_ids]
        count = int(task.get("count", len(unreviewed)))
        targets = unreviewed[:count]

        for hyp in targets:
            review = agent.run(
                hypothesis=hyp,
                papers=state.papers,
                constraints=state.constraints,
                state=state,
            )
            state.reviews.append(review)
            hyp.status = HypothesisStatus.REVIEWED

        logger.info("Reflection: reviewed %d hypotheses", len(targets))

    def _run_proximity(self, state: ResearchState, agent: Any) -> None:
        """Execute a proximity (similarity) computation."""
        if len(state.hypotheses) < 2:
            logger.info("Proximity: skipped (fewer than 2 hypotheses)")
            return
        # Store on state for ranking to use
        state._proximity_result = agent.run(state.hypotheses)  # type: ignore[attr-defined]
        logger.info("Proximity: computed similarity for %d hypotheses", len(state.hypotheses))

    def _run_ranking(self, state: ResearchState, agents: Dict[str, Any]) -> None:
        """Execute a ranking tournament."""
        if len(state.hypotheses) < 2:
            logger.info("Ranking: skipped (fewer than 2 hypotheses)")
            return

        # Ensure proximity is available
        proximity_result = getattr(state, "_proximity_result", None)
        if proximity_result is None:
            if "proximity" in agents:
                proximity_result = agents["proximity"].run(state.hypotheses)
            else:
                logger.warning("Ranking: no proximity result available, skipping")
                return

        matches = agents["ranking"].run_tournament(
            hypotheses=state.hypotheses,
            proximity=proximity_result,
            num_matches=self.settings.tournament_matches,
        )
        state.matches.extend(matches)
        logger.info("Ranking: completed %d tournament matches", len(matches))

    def _run_evolution(
        self,
        task: Dict[str, Any],
        state: ResearchState,
        agent: Any,
    ) -> None:
        """Execute an evolution task."""
        max_children = int(task.get("max_children", 4))
        children = agent.run(
            hypotheses=state.hypotheses,
            reviews=state.reviews,
            max_children=max_children,
            iteration=state.iteration,
            constraints=state.constraints,
        )
        state.hypotheses.extend(children)
        logger.info("Evolution: produced %d children", len(children))

    def _run_meta_review(self, state: ResearchState, agent: Any) -> None:
        """Execute a meta-review task."""
        meta = agent.run(
            hypotheses=state.hypotheses,
            reviews=state.reviews,
            matches=state.matches,
            constraints=state.constraints,
        )
        state.meta_review = meta
        logger.info("Meta-review: completed (issues=%d)", len(meta.recurring_issues))

    # ------------------------------------------------------------------
    # Terminal condition
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Cross-pollination (The Stranger)
    # ------------------------------------------------------------------

    def _run_cross_pollination(self, state: ResearchState, generation_agent: Any) -> None:
        """Force lateral discovery by abstracting the problem structure and
        searching in adjacent fields.

        The Supervisor LLM abstracts the research goal into a domain-agnostic
        form, then generates hypotheses that bridge the original field with
        insights from unrelated domains.
        """
        logger.info("Supervisor: running cross-pollination (The Stranger)")

        # Step 1: LLM abstracts the problem structure
        abstraction = self.llm.text(
            system=(
                "You are an interdisciplinary research strategist. Your job is to "
                "identify the ABSTRACT STRUCTURE of a research problem, then find "
                "analogous problems in completely different scientific fields."
            ),
            prompt=(
                f"Research goal: {state.goal}\n\n"
                f"Current top hypotheses:\n"
                + "\n".join(f"- {h.title}" for h in sorted(
                    state.hypotheses, key=lambda h: h.composite_score if h.composite_score != 0.0 else h.trueskill_mu, reverse=True
                )[:5])
                + "\n\n"
                "Step 1: What is the ABSTRACT STRUCTURE of this problem? "
                "(e.g., 'optimizing 3D reconstruction from sparse 2D observations' "
                "→ abstract: 'inferring high-dimensional structure from low-dimensional projections')\n\n"
                "Step 2: Name 3 completely DIFFERENT scientific fields that solve "
                "analogous structural problems. For each, suggest a specific search "
                "query that could find papers with transferable insights.\n\n"
                "Format your response as:\n"
                "ABSTRACT STRUCTURE: ...\n"
                "FIELD 1: [field name] — Query: [search query]\n"
                "FIELD 2: [field name] — Query: [search query]\n"
                "FIELD 3: [field name] — Query: [search query]"
            ),
        )

        logger.info("Cross-pollination abstraction:\n%s", abstraction[:500])

        # Step 2: Store the abstraction in context memory for the generation agent
        self.memory.write("cross_pollination_abstraction", abstraction)

        # Step 3: Run generation in research_expansion mode with the abstraction
        # The generation agent reads this from memory and searches adjacent fields
        try:
            existing_titles = [h.title for h in state.hypotheses]
            meta_feedback = ""
            if state.meta_review:
                meta_feedback = state.meta_review.prompt_feedback

            cross_hyps = generation_agent.run(
                goal=state.goal,
                gaps=state.gaps,
                papers=state.papers,
                count=2,  # Just 2 cross-pollination hypotheses per iteration
                iteration=state.iteration,
                meta_feedback=meta_feedback + f"\n\nCROSS-POLLINATION CONTEXT:\n{abstraction}",
                existing_titles=existing_titles,
                constraints=state.constraints,
                mode="research_expansion",
            )
            state.hypotheses.extend(cross_hyps)
            logger.info(
                "Cross-pollination generated %d hypotheses from adjacent fields",
                len(cross_hyps),
            )
        except Exception as exc:
            logger.warning("Cross-pollination generation failed: %s", exc)

    def _check_terminal(self, stats: Dict[str, Any], iteration: int) -> bool:
        """Determine whether the supervisor loop should stop.

        Conditions (any one triggers termination):
            1. ``iteration >= max_iterations - 1``
            2. Elo scores have stabilised (top Elo very close to average).
            3. TrueSkill uncertainty has converged (average sigma below threshold).
            4. The LLM signalled stop (handled in ``_decide_next_tasks``).
        """
        max_iter = self.settings.max_iterations
        min_iter = max(2, max_iter // 2)  # Require at least 2 iterations (or half of max)

        # Condition 1: iteration limit
        if iteration >= max_iter - 1:
            logger.info("Terminal: reached max iterations (%d)", max_iter)
            return True

        # Guard: prevent premature stop before minimum iterations
        if iteration < min_iter - 1:
            return False

        n_hyps = stats.get("hypotheses_generated", 0)

        # Condition 2: Elo convergence (top within 20 points of average
        #              and at least 10 hypotheses generated)
        top_elo = stats.get("top_elo", 1200.0)
        avg_elo = stats.get("avg_elo", 1200.0)
        if n_hyps >= 10 and abs(top_elo - avg_elo) < 20.0:
            logger.info(
                "Terminal: Elo converged (top=%.1f, avg=%.1f, n=%d)",
                top_elo, avg_elo, n_hyps,
            )
            return True

        # Condition 3: TrueSkill convergence (average sigma below 2.0
        #              means high confidence in all rankings)
        avg_sigma = stats.get("avg_trueskill_sigma", 8.333)
        if n_hyps >= 10 and avg_sigma < 2.0:
            logger.info(
                "Terminal: TrueSkill converged (avg_sigma=%.2f, n=%d)",
                avg_sigma, n_hyps,
            )
            return True

        return False
