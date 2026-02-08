"""Experiment Designer — the Senior Principal Investigator agent.

Produces a comprehensive research protocol document in Markdown that serves
as the complete blueprint for downstream tasks.  The document includes:

  1. Abstract & Introduction (problem statement + hypothesis)
  2. Related Work (papers used, their gaps, how this hypothesis addresses them)
  3. Methods (datasets, methodology, domain-adaptive experimental design)
  4. Experiments (full development protocol — step-by-step, controls, statistics)
  5. Expected Results & Success Criteria
  6. Limitations
  7. Discussion
  8. Future Work
  9. Conclusion
  10. References

Domain-adaptive: the Methods and Experiments sections adapt to the detected
research domain (wet-lab biology, CS/ML, social science, general).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from co_scientist.llm.providers import LLMProvider, ToolDef
from co_scientist.models import (
    GapItem,
    Hypothesis,
    MetaReview,
    PaperRecord,
    ReviewBundle,
    TournamentMatch,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

_DRAFT_SYSTEM = """\
You are a Senior Principal Investigator at a top-tier research institute.
Your task is to produce a COMPLETE research protocol document in Markdown.

This document will be used by:
- Research assistants to understand the problem and literature context
- Lab technicians / engineers to execute the experiment exactly
- Reviewers to evaluate scientific rigor
- The automated pipeline to generate code and run experiments

Output MUST be strictly formatted Markdown. NO conversational filler.
Every section is REQUIRED. Use the exact headings below.

REQUIRED DOCUMENT STRUCTURE:

# [Title]

## 1. Abstract
A concise 150-250 word summary: problem, hypothesis, proposed approach,
expected contribution.

## 2. Introduction
- Problem statement and motivation
- Why this problem matters (real-world impact)
- The specific hypothesis being tested
- Brief overview of the approach
- Key contributions of this work

## 3. Related Work
- Summary of the most relevant prior work (cite specific papers from the
  provided corpus)
- Identified gaps in the literature (from the gap analysis)
- How this hypothesis addresses those gaps
- Comparison with closest existing approaches

## 4. Methods
### 4.1 Problem Formulation
- Formal problem definition
- Input/output specification
- Key assumptions

### 4.2 Proposed Approach
- Detailed description of the methodology
- Domain-adaptive content:
  * Biology: reagents, protocols, organisms, assays
  * CS/ML: architecture, loss functions, training procedure
  * Social Science: survey design, sampling strategy
  * General: step-by-step methodology

### 4.3 Datasets & Materials
- Domain-adaptive:
  * Biology: Bill of Materials (reagents with CAS numbers, equipment, biological assets)
  * CS/ML: Datasets with download links, preprocessing, train/val/test splits
  * Social Science: Participant recruitment, IRB considerations
  * General: Required materials and resources

## 5. Experimental Design
### 5.1 Development Protocol
- Numbered step-by-step procedure (no ambiguity)
- Specific quantities, durations, parameters
- Stop points / checkpoints
- Domain-adaptive:
  * Biology: "Vortex for 10s at 2000rpm" not "Mix well"
  * CS/ML: Exact hyperparameters, seeds, epochs, batch sizes
  * Social Science: Exact survey questions, timing, conditions

### 5.2 Controls Strategy
- Negative control (vehicle / random baseline)
- Positive control (standard of care / SOTA baseline)
- Ablation study plan (which components to isolate)

### 5.3 Evaluation Metrics
- Primary metric(s) with exact definitions
- Secondary metrics
- How metrics will be computed

### 5.4 Statistical Analysis Plan
- Sample size / number of seeds with justification
- Statistical tests (e.g., paired t-test, Wilcoxon, one-way ANOVA with Tukey post-hoc)
- Multiple comparison correction if applicable
- Success criteria (e.g., p < 0.05 AND >20% effect size)

## 6. Expected Results
- What results would SUPPORT the hypothesis
- What results would REFUTE the hypothesis
- What results would be INCONCLUSIVE
- Quantitative predictions where possible

## 7. Limitations
- Known limitations of the proposed approach
- Potential confounds
- Scope boundaries (what this experiment does NOT test)
- Known failed approaches that are related (from negative knowledge)

## 8. Discussion
- How results (if positive) would advance the field
- Alternative interpretations to consider
- Implications for the broader research area

## 9. Future Work
- Natural next steps if hypothesis is supported
- Alternative approaches if hypothesis is refuted
- Extensions and generalizations

## 10. Conclusion
- Restate the hypothesis and expected contribution
- Summarize the experimental approach
- State the significance

## References
- Full citations for all papers referenced in the document
- Use numbered format: [1] Author et al., "Title", Venue, Year. URL
"""

_REVISE_SYSTEM = """\
You are a Senior Principal Investigator revising a research protocol document
based on committee feedback. Address EVERY piece of feedback explicitly.
Return the COMPLETE revised document in Markdown. Do NOT omit unchanged
sections — output the full document with all revisions applied.
Maintain all 10 sections and the References section.
"""


class ExperimentDesigner:
    """Senior PI that produces comprehensive research protocol documents.

    The output document contains everything needed for downstream tasks:
    literature context, methodology, step-by-step experimental design,
    statistical analysis plan, expected results, and full references.

    Domain-adaptive: detects whether the hypothesis targets wet-lab biology,
    CS/ML, social science, or another field, and adapts the Methods and
    Experiments sections accordingly.
    """

    def __init__(
        self,
        llm: LLMProvider,
        tools: Optional[List[ToolDef]] = None,
    ) -> None:
        self.llm = llm
        self.tools = tools or []

    def draft_protocol(
        self,
        hypothesis: Hypothesis,
        papers: Optional[List[PaperRecord]] = None,
        gaps: Optional[List[GapItem]] = None,
        reviews: Optional[List[ReviewBundle]] = None,
        meta_review: Optional[MetaReview] = None,
        goal: str = "",
        research_domain: str = "auto",
    ) -> str:
        """Draft a comprehensive research protocol document in Markdown.

        Args:
            hypothesis: The winning hypothesis to build the document around.
            papers: The paper corpus (for Related Work and References).
            gaps: Identified research gaps (for Introduction and Related Work).
            reviews: Review bundles for the hypothesis (for Discussion/Limitations).
            meta_review: Meta-review with research overview (for context).
            goal: The original research goal.
            research_domain: ``"biology"``, ``"cs_ml"``, ``"social_science"``,
                or ``"auto"`` (LLM detects).

        Returns:
            Full Markdown research protocol document.
        """
        prompt = self._build_context_prompt(
            hypothesis, papers, gaps, reviews, meta_review, goal, research_domain,
        )

        try:
            protocol = self.llm.text(
                _DRAFT_SYSTEM,
                prompt,
                tools=self.tools if self.tools else None,
                max_tool_rounds=6,
                max_tokens=8192,
            )
        except Exception as exc:
            logger.error("ExperimentDesigner.draft_protocol failed: %s", exc)
            protocol = self._fallback_protocol(hypothesis, exc)

        logger.info(
            "Drafted protocol for '%s' (%d chars, ~%d words)",
            hypothesis.title[:60],
            len(protocol),
            len(protocol.split()),
        )
        return protocol

    def revise_protocol(self, protocol: str, feedback: str) -> str:
        """Revise the protocol based on committee feedback.

        Args:
            protocol: The current protocol Markdown text.
            feedback: Consolidated feedback from the review committee.

        Returns:
            Revised protocol Markdown text with all sections preserved.
        """
        prompt = (
            "## Current Protocol Document\n\n"
            f"{protocol}\n\n"
            "---\n\n"
            "## Committee Feedback (address ALL points)\n\n"
            f"{feedback}\n\n"
            "---\n\n"
            "Revise the protocol document above to address ALL the feedback. "
            "Output the COMPLETE document with all 10 sections + References. "
            "Do NOT omit any section."
        )

        try:
            revised = self.llm.text(
                _REVISE_SYSTEM,
                prompt,
                tools=self.tools if self.tools else None,
                max_tool_rounds=4,
                max_tokens=8192,
            )
        except Exception as exc:
            logger.error("ExperimentDesigner.revise_protocol failed: %s", exc)
            revised = protocol

        logger.info("Revised protocol (%d chars)", len(revised))
        return revised

    # ------------------------------------------------------------------
    # Context building
    # ------------------------------------------------------------------

    def _build_context_prompt(
        self,
        hypothesis: Hypothesis,
        papers: Optional[List[PaperRecord]],
        gaps: Optional[List[GapItem]],
        reviews: Optional[List[ReviewBundle]],
        meta_review: Optional[MetaReview],
        goal: str,
        research_domain: str,
    ) -> str:
        """Assemble all available context into the prompt for the LLM."""
        sections: List[str] = []

        # Research goal
        if goal:
            sections.append(f"## Research Goal\n{goal}\n")

        # Domain hint
        if research_domain != "auto":
            sections.append(
                f"## Research Domain\n{research_domain}\n"
                "Adapt the Methods and Experiments sections for this domain.\n"
            )
        else:
            sections.append(
                "## Research Domain\nAuto-detect from the hypothesis. "
                "Adapt Methods and Experiments sections accordingly.\n"
            )

        # The hypothesis
        sections.append(
            f"## Winning Hypothesis\n"
            f"**Title:** {hypothesis.title}\n\n"
            f"**Description:** {hypothesis.description}\n\n"
            f"**Rationale:** {hypothesis.rationale}\n\n"
            f"**Proposed Experiment:** {hypothesis.proposal}\n\n"
            f"**Scores:** novelty={hypothesis.novelty_score:.2f}, "
            f"testability={hypothesis.testability_score:.2f}, "
            f"feasibility={hypothesis.feasibility_score:.2f}\n"
            f"**TrueSkill:** μ={hypothesis.trueskill_mu:.1f}, "
            f"σ={hypothesis.trueskill_sigma:.2f}\n"
            f"**Novelty Distance:** {hypothesis.novelty_distance:.2f}\n"
            f"**Generation Mode:** {hypothesis.generation_mode}\n"
        )

        # Evidence items
        if hypothesis.evidence:
            lines = ["## Supporting Evidence"]
            for e in hypothesis.evidence[:8]:
                lines.append(
                    f"- **{e.claim}** (source: {e.source_url or e.source_id}, "
                    f"confidence: {e.confidence:.2f})"
                )
            sections.append("\n".join(lines) + "\n")

        # Known failures (negative knowledge)
        if hypothesis.known_failures:
            lines = ["## Known Failed Approaches (incorporate into Limitations)"]
            for f in hypothesis.known_failures[:5]:
                lines.append(f"- {f}")
            sections.append("\n".join(lines) + "\n")

        # Research gaps
        if gaps:
            lines = ["## Identified Research Gaps (for Introduction & Related Work)"]
            for g in gaps[:8]:
                lines.append(
                    f"- **{g.title}** (impact={g.impact_score:.2f}): {g.description[:200]}"
                )
            sections.append("\n".join(lines) + "\n")

        # Paper corpus (for Related Work and References)
        if papers:
            lines = ["## Paper Corpus (cite these in Related Work and References)"]
            for p in papers[:30]:
                authors = ", ".join(p.authors[:3]) if p.authors else "Unknown"
                if len(p.authors) > 3:
                    authors += " et al."
                lines.append(
                    f"- {authors}. \"{p.title}\". {p.venue or 'N/A'}, "
                    f"{p.published_date or 'N/A'}. {p.url or ''}"
                )
                if p.abstract:
                    lines.append(f"  Abstract: {p.abstract[:200]}...")
            sections.append("\n".join(lines) + "\n")

        # Review feedback (for Limitations and Discussion)
        if reviews:
            # Find the review for this hypothesis
            hyp_reviews = [r for r in reviews if r.hypothesis_id == hypothesis.id]
            if hyp_reviews:
                rb = hyp_reviews[0]
                lines = ["## Peer Review Feedback (incorporate into Limitations & Discussion)"]
                lines.append(f"- Full Review: {rb.full_review.summary[:300]}")
                if rb.deep_verification.issues:
                    lines.append(f"- Deep Verification Issues: {', '.join(rb.deep_verification.issues[:5])}")
                if rb.full_review.risk_flags:
                    lines.append(f"- Risk Flags: {', '.join(rb.full_review.risk_flags[:5])}")
                if rb.full_review.strengths:
                    lines.append(f"- Strengths: {', '.join(rb.full_review.strengths[:5])}")
                sections.append("\n".join(lines) + "\n")

        # Meta-review research overview
        if meta_review and meta_review.research_overview:
            sections.append(
                f"## Research Landscape Overview\n{meta_review.research_overview[:1000]}\n"
            )

        # Hypothesis critique
        if hypothesis.critique:
            sections.append(
                f"## Hypothesis Critique (address in Limitations)\n{hypothesis.critique[:500]}\n"
            )

        # Citations
        if hypothesis.citations:
            lines = ["## Key Citations (include in References)"]
            for c in hypothesis.citations[:10]:
                lines.append(f"- {c}")
            sections.append("\n".join(lines) + "\n")

        # Final instruction
        sections.append(
            "---\n\n"
            "Using ALL the context above, produce the complete research protocol "
            "document following the exact structure specified in your system prompt "
            "(all 10 sections + References).\n\n"
            "Be specific and concrete:\n"
            "- Use exact quantities, parameters, and thresholds\n"
            "- Reference specific papers from the corpus by author name\n"
            "- Include concrete success criteria with statistical tests\n"
            "- Address known failures and reviewer concerns in Limitations\n"
            "- Use your search tools to verify datasets, baselines, and methods exist\n"
        )

        return "\n\n".join(sections)

    @staticmethod
    def _fallback_protocol(hypothesis: Hypothesis, exc: Exception) -> str:
        """Generate a minimal fallback protocol on LLM failure."""
        return (
            f"# {hypothesis.title}\n\n"
            f"## 1. Abstract\n{hypothesis.description}\n\n"
            f"## 2. Introduction\n{hypothesis.rationale}\n\n"
            f"## 3. Related Work\nSee citations below.\n\n"
            f"## 4. Methods\n{hypothesis.proposal}\n\n"
            f"## 5. Experimental Design\n*Protocol generation failed: {exc}*\n\n"
            f"## 6. Expected Results\n*To be determined*\n\n"
            f"## 7. Limitations\n*To be determined*\n\n"
            f"## 8. Discussion\n*To be determined*\n\n"
            f"## 9. Future Work\n*To be determined*\n\n"
            f"## 10. Conclusion\n{hypothesis.description}\n\n"
            f"## References\n"
            + "\n".join(f"- {c}" for c in hypothesis.citations[:10])
        )


# ---------------------------------------------------------------------------
# Post-supervisor experiment design agent (structured ExperimentDesign output)
# ---------------------------------------------------------------------------

from co_scientist.memory import ContextMemory
from co_scientist.models import AblationComponent, ExperimentDesign, SuccessCriterion

_PHASE_TIMEOUTS = {1: 120, 2: 600, 3: 1800, 4: 3600}


class ExperimentDesignerAgent:
    """Designs structured experiments for hypotheses (post-supervisor pipeline)."""

    def __init__(
        self,
        llm: LLMProvider,
        tools: Optional[List[ToolDef]] = None,
        memory: Optional[ContextMemory] = None,
    ) -> None:
        self.llm = llm
        self.tools = tools or []
        self.memory = memory

    def design(
        self,
        hypothesis: Hypothesis,
        constraints: Optional[Dict[str, Any]] = None,
        phase: int = 1,
    ) -> ExperimentDesign:
        constraints_text = ""
        if constraints:
            if "text" in constraints and len(constraints) == 1:
                constraints_text = str(constraints["text"])
            else:
                constraints_text = "\n".join(f"- {k}: {v}" for k, v in constraints.items())

        prompt = (
            f"Design an experiment for the following hypothesis.\n\n"
            f"Hypothesis: {hypothesis.title}\n"
            f"Description: {hypothesis.description}\n"
            f"Proposal: {hypothesis.proposal}\n"
            f"Current Phase: {phase} (I=pilot, II=main, III=ablation, IV=stress)\n"
            f"Constraints: {constraints_text or 'None'}\n\n"
            "Return JSON with:\n"
            "- success_criteria: list of {metric, threshold, direction} objects\n"
            "- ablation_components: list of {name, description, removable} objects\n"
            "- datasets: list of dataset names to evaluate on\n"
            "- baselines: list of baseline model names to compare against\n"
            "- seeds: list of random seeds (3-5)\n"
            "- metrics: list of metric names to track\n"
            "- command_template: the command to run the experiment\n"
        )

        try:
            data = self.llm.json(
                system="You design rigorous, reproducible ML experiments.",
                prompt=prompt,
                tools=self.tools if self.tools else None,
                schema_hint={
                    "success_criteria": [{"metric": "top1", "threshold": 0.5, "direction": "higher_is_better"}],
                    "ablation_components": [{"name": "component", "description": "desc", "removable": True}],
                    "datasets": ["cifar10"],
                    "baselines": ["candidate", "small_cnn"],
                    "seeds": [1, 2, 3],
                    "metrics": ["top1", "params", "macs"],
                    "command_template": "python experiment.py",
                },
            )
            return self._parse_design(data, hypothesis.id, phase)
        except Exception as exc:
            logger.warning("ExperimentDesignerAgent failed for %s: %s", hypothesis.title[:40], exc)
            return self._fallback_design(hypothesis.id, phase)

    def design_batch(
        self,
        hypotheses: List[Hypothesis],
        constraints: Optional[Dict[str, Any]] = None,
        phase: int = 1,
    ) -> List[ExperimentDesign]:
        return [self.design(h, constraints=constraints, phase=phase) for h in hypotheses]

    def _parse_design(self, data: Dict[str, Any], hypothesis_id: str, phase: int) -> ExperimentDesign:
        criteria = []
        for sc in data.get("success_criteria", []):
            if isinstance(sc, dict):
                criteria.append(SuccessCriterion(
                    metric=str(sc.get("metric", "top1")),
                    threshold=float(sc.get("threshold", 0.5)),
                    direction=str(sc.get("direction", "higher_is_better")),
                ))
        if not criteria:
            criteria = [SuccessCriterion(metric="top1", threshold=0.5)]

        ablations = []
        for ac in data.get("ablation_components", []):
            if isinstance(ac, dict):
                ablations.append(AblationComponent(
                    name=str(ac.get("name", "")),
                    description=str(ac.get("description", "")),
                    removable=bool(ac.get("removable", True)),
                ))

        from co_scientist.agents.coding import ALLOWED_BASELINES, _normalize_baseline_name
        datasets = [str(d) for d in data.get("datasets", ["cifar10"]) if d]
        baselines = []
        for b in data.get("baselines", ["candidate", "small_cnn"]):
            normalized = _normalize_baseline_name(str(b))
            if normalized and normalized not in baselines:
                baselines.append(normalized)
        if "candidate" not in baselines:
            baselines.insert(0, "candidate")
        if len(set(baselines)) < 2:
            baselines.append("small_cnn")

        seeds = []
        for s in data.get("seeds", [1, 2, 3]):
            try:
                seeds.append(int(s))
            except (ValueError, TypeError):
                pass
        if not seeds:
            seeds = [1, 2, 3]

        metrics = [str(m) for m in data.get("metrics", ["top1"]) if m]
        cmd = str(data.get("command_template", "python experiment.py"))

        return ExperimentDesign(
            hypothesis_id=hypothesis_id,
            phase=phase,
            success_criteria=criteria,
            ablation_components=ablations,
            datasets=datasets,
            baselines=baselines,
            seeds=seeds,
            metrics=metrics,
            timeout_seconds=_PHASE_TIMEOUTS.get(phase, 600),
            command_template=cmd,
        )

    @staticmethod
    def _fallback_design(hypothesis_id: str, phase: int) -> ExperimentDesign:
        return ExperimentDesign(
            hypothesis_id=hypothesis_id,
            phase=phase,
            success_criteria=[SuccessCriterion(metric="top1", threshold=0.5)],
            ablation_components=[],
            datasets=["cifar10"],
            baselines=["candidate", "small_cnn"],
            seeds=[1, 2, 3] if phase <= 2 else [1, 2, 3, 4, 5],
            metrics=["top1", "params", "macs", "latency_cpu"],
            timeout_seconds=_PHASE_TIMEOUTS.get(phase, 600),
            command_template="python experiment.py",
        )
