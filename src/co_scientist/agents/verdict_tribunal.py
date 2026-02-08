"""Verdict Tribunal Agent — adversarial deliberation for hypothesis verdicts.

Implements a prosecution/defense/judge-panel structure:
1. Prosecution argues REFUTED with tool-backed counter-evidence
2. Defense argues SUPPORTED with tool-backed supporting evidence
3. Three independent judges (methodology, domain, statistics) vote
4. Majority vote determines final verdict
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from co_scientist.llm.providers import LLMProvider, ToolDef
from co_scientist.memory import ContextMemory
from co_scientist.models import (
    ExperimentRun,
    Hypothesis,
    JudgeVote,
    StatisticalAnalysis,
    TribunalArgument,
    VerdictDeliberation,
)

logger = logging.getLogger(__name__)


class VerdictTribunalAgent:
    """Adversarial tribunal for determining hypothesis verdicts."""

    def __init__(
        self,
        llm: LLMProvider,
        tools: Optional[List[ToolDef]] = None,
        memory: Optional[ContextMemory] = None,
    ) -> None:
        self.llm = llm
        self.tools = tools or []
        self.memory = memory

    def deliberate(
        self,
        hypothesis: Hypothesis,
        run: Optional[ExperimentRun],
        analysis: Optional[StatisticalAnalysis] = None,
    ) -> VerdictDeliberation:
        """Full tribunal deliberation for a single hypothesis."""
        context = self._build_context(hypothesis, run, analysis)

        prosecution = self._prosecution(context)
        defense = self._defense(context)
        votes = self._judge_panel(context, prosecution, defense)

        # Majority vote
        vote_counts: Dict[str, int] = {}
        for v in votes:
            vote_counts[v.verdict] = vote_counts.get(v.verdict, 0) + 1
        final = max(vote_counts, key=lambda k: vote_counts[k]) if vote_counts else "INCONCLUSIVE"

        # Dissenting opinions
        dissent = [
            f"Judge ({v.judge_role}): {v.reasoning[:200]}"
            for v in votes
            if v.verdict != final
        ]

        avg_confidence = sum(v.confidence for v in votes) / len(votes) if votes else 0.0

        return VerdictDeliberation(
            hypothesis_id=hypothesis.id,
            prosecution=prosecution,
            defense=defense,
            judge_votes=votes,
            final_verdict=final,
            dissenting_opinions=dissent,
            confidence=avg_confidence,
        )

    def deliberate_batch(
        self,
        hypotheses: List[Hypothesis],
        runs: List[ExperimentRun],
        analyses: Optional[List[StatisticalAnalysis]] = None,
    ) -> List[VerdictDeliberation]:
        """Deliberate on all hypotheses."""
        runs_by_h = {r.hypothesis_id: r for r in runs}
        analyses_by_h = {a.hypothesis_id: a for a in (analyses or [])}

        deliberations = []
        for h in hypotheses:
            run = runs_by_h.get(h.id)
            analysis = analyses_by_h.get(h.id)
            delib = self.deliberate(h, run, analysis)
            deliberations.append(delib)
            logger.info(
                "Tribunal verdict for '%s': %s (confidence=%.2f)",
                h.title[:40], delib.final_verdict, delib.confidence,
            )

        return deliberations

    def _build_context(
        self,
        hypothesis: Hypothesis,
        run: Optional[ExperimentRun],
        analysis: Optional[StatisticalAnalysis],
    ) -> str:
        """Build the evidence context string for the tribunal."""
        parts = [
            f"HYPOTHESIS: {hypothesis.title}",
            f"Description: {hypothesis.description}",
            f"Proposal: {hypothesis.proposal}",
        ]
        if run:
            parts.append(f"\nEXPERIMENT STATUS: {run.status}")
            if run.metrics:
                parts.append(f"Metrics: {run.metrics}")
            if run.stdout:
                parts.append(f"Stdout (last 1500 chars): {run.stdout[-1500:]}")
            if run.stderr:
                parts.append(f"Stderr (last 500 chars): {run.stderr[-500:]}")
        else:
            parts.append("\nNo experiment run available.")

        if analysis:
            parts.append(f"\nSTATISTICAL ANALYSIS:")
            parts.append(f"Overall significant: {analysis.overall_significant}")
            parts.append(f"Conformal interval: [{analysis.conformal_lower:.4f}, {analysis.conformal_upper:.4f}]")
            for comp in analysis.comparisons:
                parts.append(
                    f"  vs {comp.baseline}: p={comp.p_value:.4f}, d={comp.effect_size:.3f}, "
                    f"sig={comp.significant}"
                )

        return "\n".join(parts)

    def _prosecution(self, context: str) -> TribunalArgument:
        """Prosecution argues the hypothesis is REFUTED."""
        prompt = (
            f"You are the PROSECUTION in a scientific tribunal. Your role is to argue that "
            f"the hypothesis should be REFUTED.\n\n"
            f"Evidence:\n{context}\n\n"
            f"Present your strongest argument for why this hypothesis should be REFUTED. "
            f"Cite specific evidence from the experiment results. "
            f"Identify methodological flaws, insufficient evidence, or contradictory results.\n\n"
            f"Return JSON with: argument (string), evidence (list of strings), confidence (0-1)."
        )
        try:
            data = self.llm.json(
                system="You are a rigorous scientific prosecutor. Find flaws and counter-evidence.",
                prompt=prompt,
                tools=self.tools if self.tools else None,
                schema_hint={"argument": "string", "evidence": ["string"], "confidence": 0.5},
            )
            return TribunalArgument(
                role="prosecution",
                argument=str(data.get("argument", "")),
                evidence=[str(e) for e in data.get("evidence", [])],
                confidence=max(0.0, min(1.0, float(data.get("confidence", 0.5)))),
            )
        except Exception as exc:
            logger.warning("Prosecution failed: %s", exc)
            return TribunalArgument(
                role="prosecution",
                argument="Prosecution argument could not be generated.",
                evidence=[],
                confidence=0.0,
            )

    def _defense(self, context: str) -> TribunalArgument:
        """Defense argues the hypothesis is SUPPORTED."""
        prompt = (
            f"You are the DEFENSE in a scientific tribunal. Your role is to argue that "
            f"the hypothesis should be SUPPORTED.\n\n"
            f"Evidence:\n{context}\n\n"
            f"Present your strongest argument for why this hypothesis is SUPPORTED by the evidence. "
            f"Highlight positive results, statistical significance, and alignment with predictions.\n\n"
            f"Return JSON with: argument (string), evidence (list of strings), confidence (0-1)."
        )
        try:
            data = self.llm.json(
                system="You are a scientific defense advocate. Find supporting evidence.",
                prompt=prompt,
                tools=self.tools if self.tools else None,
                schema_hint={"argument": "string", "evidence": ["string"], "confidence": 0.5},
            )
            return TribunalArgument(
                role="defense",
                argument=str(data.get("argument", "")),
                evidence=[str(e) for e in data.get("evidence", [])],
                confidence=max(0.0, min(1.0, float(data.get("confidence", 0.5)))),
            )
        except Exception as exc:
            logger.warning("Defense failed: %s", exc)
            return TribunalArgument(
                role="defense",
                argument="Defense argument could not be generated.",
                evidence=[],
                confidence=0.0,
            )

    def _judge_panel(
        self,
        context: str,
        prosecution: TribunalArgument,
        defense: TribunalArgument,
    ) -> List[JudgeVote]:
        """Three independent judges evaluate the arguments."""
        judges = [
            ("methodology", "You are a methodology expert. Evaluate experimental design, controls, and rigor."),
            ("domain", "You are a domain expert in ML/AI. Evaluate the scientific merit and novelty of results."),
            ("statistics", "You are a statistics expert. Evaluate statistical significance, effect sizes, and validity."),
        ]

        votes = []
        for judge_role, judge_system in judges:
            prompt = (
                f"As the {judge_role} judge, evaluate the following tribunal.\n\n"
                f"Evidence:\n{context}\n\n"
                f"PROSECUTION ARGUMENT:\n{prosecution.argument}\n"
                f"Prosecution evidence: {prosecution.evidence}\n\n"
                f"DEFENSE ARGUMENT:\n{defense.argument}\n"
                f"Defense evidence: {defense.evidence}\n\n"
                f"Cast your vote. Return JSON with:\n"
                f"- verdict: SUPPORTED, REFUTED, or INCONCLUSIVE\n"
                f"- reasoning: your detailed reasoning\n"
                f"- confidence: 0-1 how confident you are"
            )
            try:
                data = self.llm.json(
                    system=judge_system,
                    prompt=prompt,
                    schema_hint={"verdict": "SUPPORTED|REFUTED|INCONCLUSIVE", "reasoning": "string", "confidence": 0.5},
                )
                verdict = str(data.get("verdict", "INCONCLUSIVE")).upper()
                if verdict not in ("SUPPORTED", "REFUTED", "INCONCLUSIVE"):
                    verdict = "INCONCLUSIVE"
                votes.append(JudgeVote(
                    judge_role=judge_role,
                    verdict=verdict,
                    reasoning=str(data.get("reasoning", "")),
                    confidence=max(0.0, min(1.0, float(data.get("confidence", 0.5)))),
                ))
            except Exception as exc:
                logger.warning("Judge %s failed: %s", judge_role, exc)
                votes.append(JudgeVote(
                    judge_role=judge_role,
                    verdict="INCONCLUSIVE",
                    reasoning=f"Judge could not render verdict: {exc}",
                    confidence=0.0,
                ))

        return votes
