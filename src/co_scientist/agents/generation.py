from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

from co_scientist.llm.providers import LLMProvider, ToolDef
from co_scientist.memory import ContextMemory
from co_scientist.models import EvidenceItem, GapItem, Hypothesis, PaperRecord

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Valid generation modes
# ---------------------------------------------------------------------------

GENERATION_MODES = frozenset({
    "literature_exploration",
    "simulated_debate",
    "assumption_identification",
    "research_expansion",
})

# ---------------------------------------------------------------------------
# Schema used by every mode when returning hypotheses via json()
# ---------------------------------------------------------------------------

_HYPOTHESIS_SCHEMA: Dict[str, Any] = {
    "hypotheses": [
        {
            "title": "string",
            "description": "string",
            "rationale": "string",
            "proposal": "string",
            "citations": ["string"],
            "evidence": [
                {
                    "claim": "string",
                    "source_id": "string",
                    "source_url": "string",
                    "source_date": "string",
                    "confidence": 0.0,
                }
            ],
            "novelty_score": 0.0,
            "testability_score": 0.0,
            "feasibility_score": 0.0,
        }
    ]
}


def _format_constraints(constraints: Dict[str, Any]) -> str:
    """Format user-provided constraints into a readable string."""
    if not constraints:
        return "None"
    if "text" in constraints and len(constraints) == 1:
        return str(constraints["text"])
    parts: List[str] = []
    for k, v in constraints.items():
        parts.append(f"- {k}: {v}")
    return "\n".join(parts) if parts else "None"


class GenerationAgent:
    """Generation agent implementing the four modes from the paper.

    Modes
    -----
    1. literature_exploration  -- LLM searches the web/academic DBs and
       generates hypotheses grounded in the literature it finds.
    2. simulated_debate        -- Multi-turn self-play debate between a
       Proponent and Critic; debate is synthesized into hypotheses.
    3. assumption_identification -- Chain-of-thought reasoning that
       identifies assumptions, decomposes them, and builds hypotheses.
    4. research_expansion      -- Explores adjacent, under-explored research
       areas by reading existing context memory and bridging gaps.
    """

    def __init__(
        self,
        llm: LLMProvider,
        tools: Optional[List[ToolDef]] = None,
        memory: Optional[ContextMemory] = None,
    ) -> None:
        self.llm = llm
        self.tools: List[ToolDef] = tools or []
        self.memory: Optional[ContextMemory] = memory

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(
        self,
        goal: str,
        gaps: List[GapItem],
        papers: List[PaperRecord],
        count: int = 5,
        iteration: int = 0,
        meta_feedback: str = "",
        existing_titles: Optional[List[str]] = None,
        constraints: Optional[Dict[str, Any]] = None,
        mode: str = "literature_exploration",
    ) -> List[Hypothesis]:
        """Generate hypotheses using the specified *mode*.

        When ``self.tools`` is empty the agent falls back to the original
        single-call behaviour regardless of the requested mode.
        """
        existing_titles = existing_titles or []
        constraints = constraints or {}

        # Backwards compatibility: no tools => original single-call path
        if not self.tools:
            logger.info("No tools available; falling back to single-call generation")
            return self._single_call_fallback(
                goal, gaps, papers, count, iteration, meta_feedback,
                existing_titles, constraints,
            )

        if mode not in GENERATION_MODES:
            logger.warning(
                "Unknown generation mode %r; defaulting to literature_exploration",
                mode,
            )
            mode = "literature_exploration"

        logger.info(
            "Generation agent running in %s mode (count=%d, iteration=%d)",
            mode, count, iteration,
        )

        dispatch = {
            "literature_exploration": self._literature_exploration,
            "simulated_debate": self._simulated_debate,
            "assumption_identification": self._assumption_identification,
            "research_expansion": self._research_expansion,
        }

        hypotheses = dispatch[mode](
            goal=goal,
            gaps=gaps,
            papers=papers,
            count=count,
            iteration=iteration,
            meta_feedback=meta_feedback,
            existing_titles=existing_titles,
            constraints=constraints,
        )

        # Tag every hypothesis with the mode that produced it
        for h in hypotheses:
            h.generation_mode = mode

        return hypotheses

    # ------------------------------------------------------------------
    # Mode 1: Literature Exploration
    # ------------------------------------------------------------------

    def _literature_exploration(
        self, *, goal: str, gaps: List[GapItem], papers: List[PaperRecord],
        count: int, iteration: int, meta_feedback: str,
        existing_titles: List[str], constraints: Dict[str, Any],
    ) -> List[Hypothesis]:
        """LLM autonomously searches for papers and generates grounded hypotheses."""
        gap_text = self._format_gaps(gaps)
        paper_text = self._format_papers(papers)
        existing_text = self._format_existing_titles(existing_titles)
        constraints_text = _format_constraints(constraints)
        memory_ctx = self._get_memory_context()

        system = (
            "You are an **Elite Theoretical Scientist** with deep expertise across scientific domains.\n"
            "Your task is to generate NOVEL, TESTABLE hypotheses grounded in the scientific literature.\n\n"
            "THINKING PROCESS (follow this before generating output):\n"
            "1. ANALYZE GAPS: What specific limitations exist in the provided literature?\n"
            "2. CONNECT DOTS: Can you combine two disparate findings to form a new connection?\n"
            "3. SANITY CHECK: Is the proposed mechanism physically/chemically/biologically possible?\n"
            "4. SPECIFICITY: Instead of 'X affects Y', say 'X modulates Y through mechanism Z under conditions W'\n\n"
            "QUALITY CRITERIA:\n"
            "- Each hypothesis MUST include a causal mechanism (A -> B -> C), not just a correlation\n"
            "- Each hypothesis MUST have at least 2 evidence items from papers you found or were given\n"
            "- Each hypothesis MUST include testable predictions (if true, we should observe X)\n"
            "- Do NOT invent citations. If you speculate, explicitly state 'We hypothesize that...'\n\n"
            "You have access to tools: academic_search, web_search, read_paper_pdf.\n"
            "USE THEM to find additional papers and verify claims BEFORE generating hypotheses.\n"
            "Search proactively — do not rely solely on the provided paper corpus."
        )

        prompt = (
            f"Research goal:\n{goal}\n\n"
            f"Constraints:\n{constraints_text}\n\n"
            f"Known research gaps:\n{gap_text}\n\n"
            f"Paper corpus (already collected):\n{paper_text}\n\n"
            f"Existing hypotheses to AVOID duplicating:\n{existing_text}\n\n"
            f"Meta-review feedback from previous iteration:\n{meta_feedback or 'None'}\n\n"
            f"{memory_ctx}"
            "INSTRUCTIONS:\n"
            "1. First, use your search tools to find additional relevant papers "
            "and evidence related to the research gaps listed above.\n"
            "2. Then, generate hypotheses that synthesize findings from both "
            "the provided paper corpus and any new papers you discover.\n"
            f"3. Generate {count * 2} candidate hypotheses, internally rank them, "
            f"and return the best {count}.\n"
            "4. Each hypothesis must have at least 2 evidence items with real "
            "source references and measurable benchmark outcomes.\n"
            "5. Respect all constraints listed above."
        )

        data = self.llm.json(
            system, prompt,
            schema_hint=_HYPOTHESIS_SCHEMA,
            tools=self.tools,
        )

        return self._parse_hypotheses(data, existing_titles, iteration, count)

    # ------------------------------------------------------------------
    # Mode 2: Simulated Scientific Debates
    # ------------------------------------------------------------------

    def _simulated_debate(
        self, *, goal: str, gaps: List[GapItem], papers: List[PaperRecord],
        count: int, iteration: int, meta_feedback: str,
        existing_titles: List[str], constraints: Dict[str, Any],
        debate_rounds: int = 3,
    ) -> List[Hypothesis]:
        """Multi-turn self-play debate: propose, critique, defend, synthesize."""
        gap_text = self._format_gaps(gaps)
        paper_text = self._format_papers(papers)
        existing_text = self._format_existing_titles(existing_titles)
        constraints_text = _format_constraints(constraints)
        memory_ctx = self._get_memory_context()

        context_block = (
            f"Research goal:\n{goal}\n\n"
            f"Constraints:\n{constraints_text}\n\n"
            f"Known research gaps:\n{gap_text}\n\n"
            f"Paper corpus:\n{paper_text}\n\n"
            f"Existing hypotheses to avoid:\n{existing_text}\n\n"
            f"Meta-review feedback:\n{meta_feedback or 'None'}\n\n"
            f"{memory_ctx}"
        )

        # --- Step 1: Initial proposal ---
        proposer_system = (
            "You are the **Proponent** in a rigorous scientific debate.\n"
            "Your role: propose bold, novel research hypotheses and defend them with evidence.\n\n"
            "RULES OF ENGAGEMENT:\n"
            "- Every claim must be grounded in searchable evidence\n"
            "- Use your search tools to find supporting papers\n"
            "- If the Critic raises a valid point, CONCEDE and MODIFY your hypothesis\n"
            "- If the Critic's objection is unfounded, REBUT with specific evidence\n"
            "- Track which hypotheses SURVIVED vs which were DROPPED across rounds\n\n"
            "Be creative but scientifically rigorous. Bold ideas with evidence beat safe ideas without."
        )
        proposer_prompt = (
            f"{context_block}"
            f"Propose {count} initial research hypotheses addressing the gaps above. "
            "For each hypothesis, state: title, core claim, supporting evidence, "
            "and a concrete experimental approach. Search for supporting literature."
        )
        initial_proposal = self.llm.text(
            proposer_system, proposer_prompt, tools=self.tools,
        )
        logger.debug("Debate: initial proposal generated (%d chars)", len(initial_proposal))

        debate_transcript = f"=== INITIAL PROPOSAL ===\n{initial_proposal}\n\n"

        # --- Steps 2-3: Alternating Critic / Proponent rounds ---
        for round_num in range(1, debate_rounds + 1):
            # Critic turn
            critic_system = (
                "You are the **Devil's Advocate Critic** in a scientific debate.\n"
                "Your job is to BREAK the proposed hypotheses — find every flaw, gap, and weakness.\n\n"
                "ATTACK VECTORS:\n"
                "1. EVIDENCE AUDIT: Which claims lack citations? Search for counter-evidence.\n"
                "2. MECHANISM CHECK: Does the proposed causal chain violate known science?\n"
                "3. CONFOUND DETECTION: What alternative explanations could produce the same predictions?\n"
                "4. FEASIBILITY: Is the proposed experiment actually executable with current technology?\n"
                "5. NOVELTY CHECK: Has this exact approach been tried and failed before?\n\n"
                "For EACH hypothesis, respond with one of:\n"
                "- FATAL FLAW: [reason] — hypothesis must be dropped\n"
                "- WEAKNESS: [reason] — hypothesis needs modification\n"
                "- CONCEDE: [reason] — this aspect is solid\n\n"
                "Search for counter-evidence using your tools. Be thorough but constructive."
            )
            critic_prompt = (
                f"{context_block}"
                f"Below is the debate so far:\n\n{debate_transcript}\n\n"
                f"ROUND {round_num} -- CRITIC:\n"
                "Critically examine each hypothesis. For each one:\n"
                "- Identify unsupported assumptions\n"
                "- Search for counter-evidence or contradictory findings\n"
                "- Point out methodological weaknesses\n"
                "- Suggest what would need to be true for the hypothesis to hold"
            )
            critic_response = self.llm.text(
                critic_system, critic_prompt, tools=self.tools,
            )
            debate_transcript += f"=== CRITIC (Round {round_num}) ===\n{critic_response}\n\n"
            logger.debug("Debate round %d: critic done (%d chars)", round_num, len(critic_response))

            # Proponent turn
            proponent_system = (
                "You are the Proponent in a scientific debate. The Critic has "
                "raised objections to your hypotheses. Defend and strengthen your "
                "proposals by:\n"
                "- Addressing each criticism with evidence\n"
                "- Refining hypotheses to account for valid objections\n"
                "- Searching for additional supporting evidence\n"
                "- Dropping or merging weak hypotheses and proposing stronger ones"
            )
            proponent_prompt = (
                f"{context_block}"
                f"Below is the debate so far:\n\n{debate_transcript}\n\n"
                f"ROUND {round_num} -- PROPONENT:\n"
                "Respond to the Critic's objections. Strengthen, refine, or "
                "replace your hypotheses as needed. Search for supporting evidence."
            )
            proponent_response = self.llm.text(
                proponent_system, proponent_prompt, tools=self.tools,
            )
            debate_transcript += f"=== PROPONENT (Round {round_num}) ===\n{proponent_response}\n\n"
            logger.debug("Debate round %d: proponent done (%d chars)", round_num, len(proponent_response))

        # --- Step 4: Synthesis ---
        synthesis_system = (
            "You are a scientific synthesis engine. You have observed a "
            "multi-round debate between a Proponent and Critic about research "
            "hypotheses. Synthesize the strongest surviving ideas into polished, "
            "well-evidenced hypotheses.\n\n"
            "Every hypothesis must include at least 2 evidence items with "
            "concrete source references and measurable outcomes."
        )
        synthesis_prompt = (
            f"{context_block}"
            f"FULL DEBATE TRANSCRIPT:\n\n{debate_transcript}\n\n"
            f"Synthesize the debate into exactly {count} refined hypotheses. "
            "Incorporate the strongest arguments from both sides. Drop ideas that "
            "the Critic successfully refuted and strengthen ideas that survived scrutiny."
        )

        data = self.llm.json(
            synthesis_system, synthesis_prompt,
            schema_hint=_HYPOTHESIS_SCHEMA,
            tools=self.tools,
        )

        return self._parse_hypotheses(data, existing_titles, iteration, count)

    # ------------------------------------------------------------------
    # Mode 3: Iterative Assumption Identification
    # ------------------------------------------------------------------

    def _assumption_identification(
        self, *, goal: str, gaps: List[GapItem], papers: List[PaperRecord],
        count: int, iteration: int, meta_feedback: str,
        existing_titles: List[str], constraints: Dict[str, Any],
    ) -> List[Hypothesis]:
        """Chain-of-thought reasoning: identify assumptions, decompose, and build hypotheses."""
        gap_text = self._format_gaps(gaps)
        paper_text = self._format_papers(papers)
        existing_text = self._format_existing_titles(existing_titles)
        constraints_text = _format_constraints(constraints)
        memory_ctx = self._get_memory_context()

        system = (
            "You are the Generation Agent in an AI co-scientist system, operating "
            "in Assumption Identification mode.\n\n"
            "Your approach:\n"
            "1. IDENTIFY ASSUMPTIONS: Start by identifying plausible intermediate "
            "assumptions about the research goal. These are statements that, if "
            "true, would make progress toward the goal.\n"
            "2. DECOMPOSE: For each assumption, identify sub-assumptions through "
            "conditional reasoning (\"If A is true, then B might hold because...\"). "
            "Build chains of reasoning.\n"
            "3. VALIDATE: Use your search tools to check whether each assumption "
            "and sub-assumption is supported, contradicted, or untested in the "
            "literature.\n"
            "4. SYNTHESIZE: Aggregate the strongest assumption chains into "
            "complete, testable hypotheses with concrete experimental proposals.\n\n"
            "You have access to tools (academic_search, web_search, read_paper_pdf). "
            "Use them to validate assumptions against existing literature.\n\n"
            "Think step by step. Show your reasoning chain explicitly."
        )

        prompt = (
            f"Research goal:\n{goal}\n\n"
            f"Constraints:\n{constraints_text}\n\n"
            f"Known research gaps:\n{gap_text}\n\n"
            f"Paper corpus:\n{paper_text}\n\n"
            f"Existing hypotheses to avoid:\n{existing_text}\n\n"
            f"Meta-review feedback:\n{meta_feedback or 'None'}\n\n"
            f"{memory_ctx}"
            "INSTRUCTIONS:\n"
            "Perform assumption identification as described in your system prompt.\n\n"
            "Step 1 -- List 5-8 key assumptions about the research goal. For each, "
            "state why it is plausible.\n\n"
            "Step 2 -- For each key assumption, identify 2-3 sub-assumptions using "
            "conditional reasoning. Search for evidence supporting or refuting each.\n\n"
            "Step 3 -- Aggregate the strongest assumption chains into hypotheses.\n\n"
            f"Return exactly {count} final hypotheses, each built from a clear "
            "chain of validated assumptions. Every hypothesis must include at least "
            "2 evidence items and measurable benchmark outcomes."
        )

        data = self.llm.json(
            system, prompt,
            schema_hint=_HYPOTHESIS_SCHEMA,
            tools=self.tools,
        )

        return self._parse_hypotheses(data, existing_titles, iteration, count)

    # ------------------------------------------------------------------
    # Mode 4: Research Expansion
    # ------------------------------------------------------------------

    def _research_expansion(
        self, *, goal: str, gaps: List[GapItem], papers: List[PaperRecord],
        count: int, iteration: int, meta_feedback: str,
        existing_titles: List[str], constraints: Dict[str, Any],
    ) -> List[Hypothesis]:
        """Explore adjacent, under-explored research areas and bridge gaps."""
        gap_text = self._format_gaps(gaps)
        paper_text = self._format_papers(papers)
        existing_text = self._format_existing_titles(existing_titles)
        constraints_text = _format_constraints(constraints)

        # Pull research overview and existing hypotheses from context memory
        research_overview = ""
        if self.memory is not None:
            memory_ctx = self.memory.get_agent_context("generation")
            research_overview = self.memory.read("research_overview", default="")
        else:
            memory_ctx = ""

        # Build a summary of existing hypotheses' topics for coverage analysis
        covered_areas = ""
        if existing_titles:
            covered_areas = (
                "Areas already covered by existing hypotheses:\n"
                + "\n".join(f"- {t}" for t in existing_titles[:60])
            )

        system = (
            "You are the Generation Agent in an AI co-scientist system, operating "
            "in Research Expansion mode.\n\n"
            "Your goal is to explore ADJACENT and UNDER-EXPLORED research areas "
            "that the system has NOT yet investigated. You should:\n"
            "1. Analyze the research overview and existing hypotheses to understand "
            "what has already been explored.\n"
            "2. Identify neighboring fields, cross-disciplinary connections, and "
            "under-explored sub-problems.\n"
            "3. Use your search tools to investigate these adjacent areas -- search "
            "for papers in related but different fields.\n"
            "4. Generate hypotheses that BRIDGE unexplored territory with the "
            "current research goal.\n\n"
            "You have access to tools (academic_search, web_search, read_paper_pdf). "
            "Use them to discover papers in adjacent fields.\n\n"
            "Prioritize novelty and cross-disciplinary insight. Avoid duplicating "
            "any existing hypothesis topics."
        )

        prompt = (
            f"Research goal:\n{goal}\n\n"
            f"Constraints:\n{constraints_text}\n\n"
            f"Known research gaps:\n{gap_text}\n\n"
            f"Paper corpus (current focus area):\n{paper_text}\n\n"
            f"Meta-review feedback:\n{meta_feedback or 'None'}\n\n"
        )

        if research_overview:
            prompt += f"Research overview from context memory:\n{research_overview}\n\n"

        if covered_areas:
            prompt += f"{covered_areas}\n\n"

        if memory_ctx:
            prompt += f"{memory_ctx}\n"

        prompt += (
            "INSTRUCTIONS:\n"
            "1. Based on the research overview and existing hypotheses, identify "
            "3-5 adjacent research areas or cross-disciplinary connections that "
            "have NOT been explored.\n"
            "2. Search for papers in these adjacent areas using your tools.\n"
            "3. Generate hypotheses that bridge these unexplored areas with the "
            "research goal.\n"
            f"4. Return exactly {count} hypotheses. Each must be substantially "
            "different from existing hypotheses and include at least 2 evidence "
            "items from the adjacent literature you discovered.\n"
            "5. Respect all constraints listed above."
        )

        data = self.llm.json(
            system, prompt,
            schema_hint=_HYPOTHESIS_SCHEMA,
            tools=self.tools,
        )

        return self._parse_hypotheses(data, existing_titles, iteration, count)

    # ------------------------------------------------------------------
    # Backwards-compatible single-call fallback (no tools)
    # ------------------------------------------------------------------

    def _single_call_fallback(
        self, goal: str, gaps: List[GapItem], papers: List[PaperRecord],
        count: int, iteration: int, meta_feedback: str,
        existing_titles: List[str], constraints: Dict[str, Any],
    ) -> List[Hypothesis]:
        """Original single-call generation path (no tool use)."""
        constraints_text = _format_constraints(constraints)
        gap_text = self._format_gaps(gaps)
        paper_text = self._format_papers(papers)
        existing_text = self._format_existing_titles(existing_titles)

        data = self.llm.json(
            system=(
                "You are the Generation Agent in an AI co-scientist system. "
                "Generate novel, testable hypotheses and experiment proposals "
                "with concrete evidence grounding."
            ),
            prompt=(
                f"Research goal:\n{goal}\n\n"
                f"Constraints:\n{constraints_text}\n\n"
                f"Known gaps:\n{gap_text}\n\n"
                f"Paper context:\n{paper_text}\n\n"
                f"Existing hypotheses to avoid duplicating:\n{existing_text}\n\n"
                f"Meta-review feedback from previous iteration:\n{meta_feedback or 'None'}\n\n"
                f"Generate {count * 2} high-quality hypotheses first, then internally "
                f"prioritize the best {count}. "
                "Every hypothesis must include at least 2 evidence items and "
                "measurable benchmark outcomes. "
                "Respect all constraints listed above when designing proposals."
            ),
            schema_hint=_HYPOTHESIS_SCHEMA,
        )

        hypotheses = self._parse_hypotheses(data, existing_titles, iteration, count)
        for h in hypotheses:
            h.generation_mode = "standard"
        return hypotheses

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _parse_hypotheses(
        self,
        data: Any,
        existing_titles: List[str],
        iteration: int,
        count: int,
    ) -> List[Hypothesis]:
        """Parse the LLM JSON response into deduplicated Hypothesis objects."""
        output: List[Hypothesis] = []
        seen_titles = {self._normalize_title(t) for t in existing_titles}

        raw_hypotheses: list = []
        if isinstance(data, dict):
            raw_hypotheses = data.get("hypotheses", [])
        elif isinstance(data, list):
            raw_hypotheses = data

        for item in raw_hypotheses:
            if not isinstance(item, dict):
                logger.warning("Skipping non-dict hypothesis item: %s", type(item))
                continue

            title = str(item.get("title", "Untitled hypothesis")).strip()
            if not title:
                continue

            normalized = self._normalize_title(title)
            if normalized in seen_titles:
                logger.debug("Skipping duplicate hypothesis: %s", title)
                continue

            evidence = [
                EvidenceItem(
                    claim=str(e.get("claim", "")),
                    source_id=str(e.get("source_id", "")),
                    source_url=str(e.get("source_url", "")),
                    source_date=(
                        str(e.get("source_date", ""))
                        if e.get("source_date") is not None
                        else None
                    ),
                    confidence=float(e.get("confidence", 0.0)),
                )
                for e in item.get("evidence", [])
                if isinstance(e, dict) and str(e.get("claim", "")).strip()
            ]

            output.append(
                Hypothesis(
                    title=title,
                    description=str(item.get("description", "")),
                    rationale=str(item.get("rationale", "")),
                    proposal=str(item.get("proposal", "")),
                    citations=[str(c) for c in item.get("citations", [])],
                    created_iteration=iteration,
                    evidence=evidence,
                    novelty_score=float(item.get("novelty_score", 0.0)),
                    testability_score=float(item.get("testability_score", 0.0)),
                    feasibility_score=float(item.get("feasibility_score", 0.0)),
                )
            )
            seen_titles.add(normalized)

            if len(output) >= count:
                break

        logger.info("Parsed %d hypotheses from LLM response", len(output))
        return output

    def _get_memory_context(self) -> str:
        """Retrieve formatted context from ContextMemory, if available."""
        if self.memory is None:
            return ""
        ctx = self.memory.get_agent_context("generation")
        if ctx:
            return f"{ctx}\n\n"
        return ""

    @staticmethod
    def _format_gaps(gaps: List[GapItem], limit: int = 10) -> str:
        if not gaps:
            return "None identified yet."
        return "\n".join(
            f"- {g.title}: {g.description}" for g in gaps[:limit]
        )

    @staticmethod
    def _format_papers(papers: List[PaperRecord], limit: int = 40) -> str:
        if not papers:
            return "No papers collected yet."
        return "\n".join(
            f"- [{p.source.value}] {p.title} ({p.published_date or 'n/a'}) "
            f":: {p.abstract[:280]}"
            for p in papers[:limit]
        )

    @staticmethod
    def _format_existing_titles(titles: List[str], limit: int = 40) -> str:
        if not titles:
            return "None yet."
        return "\n".join(f"- {t}" for t in titles[:limit])

    @staticmethod
    def _normalize_title(title: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
