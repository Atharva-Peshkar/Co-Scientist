"""Multi-pass paper writer with TrueSkill tournament for section drafting.

5 passes: outline → draft (TrueSkill tournament between candidates per section)
→ simulated peer review → revision → polish.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from co_scientist.llm.providers import LLMProvider, ToolDef
from co_scientist.memory import ContextMemory
from co_scientist.models import (
    Hypothesis,
    HypothesisVerdict,
    PaperDraft,
    PaperRecord,
    PeerReview,
    SectionDraft,
    StatisticalAnalysis,
    VerdictDeliberation,
)

logger = logging.getLogger(__name__)

PAPER_SECTIONS = [
    "abstract",
    "introduction",
    "related_work",
    "methodology",
    "experimental_setup",
    "results",
    "ablation_study",
    "discussion",
    "conclusion",
]


class PaperWriterAgent:
    """Multi-pass paper writer with TrueSkill quality selection."""

    def __init__(
        self,
        builder: Any = None,  # LatexBuilder (kept for compat)
        llm: Optional[LLMProvider] = None,
        tools: Optional[List[ToolDef]] = None,
        memory: Optional[ContextMemory] = None,
        num_candidates: int = 3,
        num_reviewers: int = 3,
    ) -> None:
        self.builder = builder
        self.llm = llm
        self.tools = tools or []
        self.memory = memory
        self.num_candidates = num_candidates
        self.num_reviewers = num_reviewers

    def write(
        self,
        goal: str,
        papers: List[PaperRecord],
        hypotheses: List[Hypothesis],
        verdicts: List[HypothesisVerdict],
        run_dir: Path,
        constraints: Optional[Dict[str, Any]] = None,
        analyses: Optional[List[StatisticalAnalysis]] = None,
        deliberations: Optional[List[VerdictDeliberation]] = None,
        figure_paths: Optional[List[str]] = None,
        bib_manager: Any = None,
        runs: Optional[list] = None,
    ) -> Path:
        """Full multi-pass paper writing pipeline."""
        paper_dir = run_dir / "paper"
        paper_dir.mkdir(parents=True, exist_ok=True)

        run_results = {}
        run_results_path = run_dir / "run_results.json"
        if run_results_path.exists():
            try:
                loaded = json.loads(run_results_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    run_results = loaded
            except Exception:
                run_results = {}

        context = self._build_paper_context(
            goal, papers, hypotheses, verdicts, constraints,
            analyses, deliberations, figure_paths,
        )

        if self.llm is not None:
            # Multi-pass pipeline
            draft = self._multi_pass_write(context, paper_dir)
        else:
            # Fallback: use LatexBuilder directly
            draft = PaperDraft()

        # Write BibTeX if manager provided
        if bib_manager is not None:
            for p in papers[:50]:
                bib_manager.add_paper(
                    title=p.title,
                    authors=p.authors,
                    year=(p.published_date or "")[:4],
                    venue=p.venue,
                    url=p.url,
                )
            bib_manager.write_bib(paper_dir / "references.bib")

        # Build final LaTeX
        abstract_text = self._get_section_content(draft, "abstract")
        if not abstract_text:
            abstract_text = self._generate_abstract(
                goal, hypotheses, verdicts,
                analyses=analyses,
                runs=runs,
            )
        abstract_text = self._strip_markdown(abstract_text)

        constraints_text = ""
        if constraints:
            if "text" in constraints and len(constraints) == 1:
                constraints_text = str(constraints["text"])
            else:
                constraints_text = "; ".join(f"{k}: {v}" for k, v in constraints.items())

        if self.builder is not None:
            tex_path = self.builder.build(
                goal, papers, hypotheses, verdicts, run_results, paper_dir,
                abstract_text=abstract_text, constraints_text=constraints_text,
                figure_paths=figure_paths,
                statistical_analyses=analyses,
            )
        else:
            # Write draft sections to a simple tex file
            tex_path = paper_dir / "main.tex"
            self._write_draft_tex(draft, tex_path, goal, abstract_text)

        # Save draft metadata
        if draft.sections:
            draft_path = paper_dir / "paper_draft.json"
            draft_path.write_text(draft.model_dump_json(indent=2), encoding="utf-8")

        compile_report = self._compile_pdf(paper_dir, tex_path.name)
        compile_report_path = paper_dir / "compile_report.json"
        compile_report_path.write_text(json.dumps(compile_report, indent=2), encoding="utf-8")

        paper_metrics = self._paper_metrics(papers, hypotheses, verdicts)
        metrics_path = paper_dir / "paper_metrics.json"
        metrics_path.write_text(json.dumps(paper_metrics, indent=2), encoding="utf-8")

        self._export_bundle(paper_dir, tex_path, compile_report_path, metrics_path)
        return tex_path

    def _multi_pass_write(self, context: str, paper_dir: Path) -> PaperDraft:
        """Run the 5-pass writing pipeline."""
        # Pass 1: Outline
        logger.info("Paper Pass 1/5: Generating outline")
        outline = self._generate_outline(context)

        # Pass 2: Draft with TrueSkill tournament
        logger.info("Paper Pass 2/5: Drafting sections (TrueSkill tournament)")
        sections = self._draft_sections(context, outline)

        # Pass 3: Simulated peer review
        logger.info("Paper Pass 3/5: Simulated peer review")
        reviews = self._peer_review(sections, context)

        # Pass 4: Revision based on reviews
        logger.info("Paper Pass 4/5: Revision")
        revised = self._revise_sections(sections, reviews, context)

        # Pass 5: Polish
        logger.info("Paper Pass 5/5: Polish")
        polished = self._polish_sections(revised)

        return PaperDraft(
            sections=polished,
            reviews=reviews,
            revision_count=1,
        )

    def _generate_outline(self, context: str) -> str:
        """Pass 1: Generate a structured outline."""
        return self.llm.text(
            system="You write research paper outlines. Be specific about what each section should cover.",
            prompt=(
                f"Generate a detailed outline for a research paper based on this context:\n\n"
                f"{context[:6000]}\n\n"
                f"Sections to cover: {', '.join(PAPER_SECTIONS)}\n"
                f"For each section, list 3-5 bullet points of key content."
            ),
        )

    def _draft_sections(self, context: str, outline: str) -> List[SectionDraft]:
        """Pass 2: Draft each section with TrueSkill tournament between candidates."""
        sections = []
        for section_name in PAPER_SECTIONS:
            best = self._trueskill_tournament(section_name, context, outline)
            sections.append(best)
        return sections

    def _trueskill_tournament(self, section_name: str, context: str, outline: str) -> SectionDraft:
        """Generate N candidates for a section and pick the best via TrueSkill pairwise comparison."""
        candidates = []
        for i in range(self.num_candidates):
            prompt = (
                f"Write the '{section_name}' section of a research paper.\n\n"
                f"Context:\n{context[:4000]}\n\n"
                f"Outline:\n{outline[:2000]}\n\n"
                f"Write only the section content. No section headers. No LaTeX commands. "
                f"Use clear scientific prose. Candidate {i+1} of {self.num_candidates}."
            )
            try:
                content = self.llm.text(
                    system="You write polished scientific paper sections. Academic tone, precise language.",
                    prompt=prompt,
                )
                candidates.append(SectionDraft(section_name=section_name, content=content))
            except Exception as exc:
                logger.warning("Candidate %d for %s failed: %s", i+1, section_name, exc)

        if not candidates:
            return SectionDraft(section_name=section_name, content=f"[Section {section_name} could not be generated.]")
        if len(candidates) == 1:
            return candidates[0]

        # TrueSkill pairwise tournament
        import trueskill
        env = trueskill.TrueSkill()
        ratings = [env.create_rating() for _ in candidates]

        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                try:
                    result = self.llm.json(
                        system="You are a scientific writing judge. Compare two text passages.",
                        prompt=(
                            f"Which passage is better written for a research paper's '{section_name}' section?\n\n"
                            f"Passage A:\n{candidates[i].content[:2000]}\n\n"
                            f"Passage B:\n{candidates[j].content[:2000]}\n\n"
                            f"Return JSON: {{\"winner\": \"A\" or \"B\", \"reasoning\": \"...\"}}"
                        ),
                        schema_hint={"winner": "A|B", "reasoning": "string"},
                    )
                    winner = str(result.get("winner", "A")).upper()
                    if winner == "A":
                        ratings[i], ratings[j] = env.rate_1vs1(ratings[i], ratings[j])
                    else:
                        ratings[j], ratings[i] = env.rate_1vs1(ratings[j], ratings[i])
                except Exception:
                    pass

        # Pick highest-rated candidate
        best_idx = max(range(len(ratings)), key=lambda k: ratings[k].mu)
        best = candidates[best_idx]
        best.trueskill_mu = ratings[best_idx].mu
        best.trueskill_sigma = ratings[best_idx].sigma
        return best

    def _peer_review(self, sections: List[SectionDraft], context: str) -> List[PeerReview]:
        """Pass 3: Simulated peer review by N AI reviewers."""
        reviews = []
        for reviewer_id in range(self.num_reviewers):
            for section in sections:
                try:
                    data = self.llm.json(
                        system=f"You are Reviewer {reviewer_id + 1}, a rigorous scientific peer reviewer.",
                        prompt=(
                            f"Review this '{section.section_name}' section:\n\n"
                            f"{section.content[:3000]}\n\n"
                            f"Return JSON with: score (1-10), strengths (list), weaknesses (list), suggestions (list)."
                        ),
                        schema_hint={
                            "score": 7.0,
                            "strengths": ["string"],
                            "weaknesses": ["string"],
                            "suggestions": ["string"],
                        },
                    )
                    reviews.append(PeerReview(
                        reviewer_id=f"reviewer_{reviewer_id + 1}",
                        section_name=section.section_name,
                        score=max(1.0, min(10.0, float(data.get("score", 5.0)))),
                        strengths=[str(s) for s in data.get("strengths", [])],
                        weaknesses=[str(w) for w in data.get("weaknesses", [])],
                        suggestions=[str(s) for s in data.get("suggestions", [])],
                    ))
                except Exception as exc:
                    logger.warning("Review for %s by reviewer %d failed: %s", section.section_name, reviewer_id+1, exc)
        return reviews

    def _revise_sections(
        self, sections: List[SectionDraft], reviews: List[PeerReview], context: str,
    ) -> List[SectionDraft]:
        """Pass 4: Revise sections based on peer review feedback."""
        revised = []
        for section in sections:
            section_reviews = [r for r in reviews if r.section_name == section.section_name]
            if not section_reviews:
                revised.append(section)
                continue

            feedback_parts = []
            for r in section_reviews:
                feedback_parts.append(f"Reviewer {r.reviewer_id} (score {r.score}/10):")
                if r.weaknesses:
                    feedback_parts.append(f"  Weaknesses: {'; '.join(r.weaknesses[:3])}")
                if r.suggestions:
                    feedback_parts.append(f"  Suggestions: {'; '.join(r.suggestions[:3])}")
            feedback = "\n".join(feedback_parts)

            try:
                revised_content = self.llm.text(
                    system="You revise scientific paper sections based on peer review feedback.",
                    prompt=(
                        f"Revise this '{section.section_name}' section based on reviewer feedback.\n\n"
                        f"Original:\n{section.content[:3000]}\n\n"
                        f"Reviewer Feedback:\n{feedback}\n\n"
                        f"Return only the revised section text."
                    ),
                )
                revised.append(SectionDraft(
                    section_name=section.section_name,
                    content=revised_content,
                    trueskill_mu=section.trueskill_mu,
                    trueskill_sigma=section.trueskill_sigma,
                ))
            except Exception:
                revised.append(section)

        return revised

    def _polish_sections(self, sections: List[SectionDraft]) -> List[SectionDraft]:
        """Pass 5: Final polish for consistency and flow."""
        polished = []
        for section in sections:
            try:
                content = self.llm.text(
                    system="You polish scientific writing for clarity, consistency, and academic tone.",
                    prompt=(
                        f"Polish this '{section.section_name}' section. Fix grammar, improve flow, "
                        f"ensure consistent terminology. Return only the polished text.\n\n"
                        f"{section.content[:4000]}"
                    ),
                )
                polished.append(SectionDraft(
                    section_name=section.section_name,
                    content=content,
                    trueskill_mu=section.trueskill_mu,
                    trueskill_sigma=section.trueskill_sigma,
                ))
            except Exception:
                polished.append(section)
        return polished

    def _build_paper_context(
        self,
        goal: str,
        papers: List[PaperRecord],
        hypotheses: List[Hypothesis],
        verdicts: List[HypothesisVerdict],
        constraints: Optional[Dict[str, Any]],
        analyses: Optional[List[StatisticalAnalysis]],
        deliberations: Optional[List[VerdictDeliberation]],
        figure_paths: Optional[List[str]],
    ) -> str:
        """Build context string for the paper writer."""
        parts = [f"RESEARCH GOAL: {goal}"]
        if constraints:
            parts.append(f"CONSTRAINTS: {constraints}")
        parts.append(f"\nLITERATURE: {len(papers)} papers surveyed")
        for p in papers[:10]:
            parts.append(f"  - {p.title} ({p.venue or 'N/A'})")

        parts.append(f"\nHYPOTHESES ({len(hypotheses)}):")
        for h in hypotheses[:5]:
            parts.append(f"  - {h.title} (Elo={h.elo_score:.0f}, mu={h.trueskill_mu:.1f})")
            parts.append(f"    {h.description[:200]}")

        parts.append(f"\nVERDICTS ({len(verdicts)}):")
        for v in verdicts:
            parts.append(f"  - {v.hypothesis_id[:8]}: {v.verdict} (conf={v.confidence:.2f})")

        if analyses:
            parts.append(f"\nSTATISTICAL ANALYSES ({len(analyses)}):")
            for a in analyses:
                parts.append(f"  - {a.hypothesis_id[:8]}: sig={a.overall_significant}, "
                           f"conformal=[{a.conformal_lower:.3f}, {a.conformal_upper:.3f}]")

        if deliberations:
            parts.append(f"\nTRIBUNAL DELIBERATIONS ({len(deliberations)}):")
            for d in deliberations:
                parts.append(f"  - {d.hypothesis_id[:8]}: {d.final_verdict} "
                           f"(conf={d.confidence:.2f}, dissent={len(d.dissenting_opinions)})")

        if figure_paths:
            parts.append(f"\nFIGURES ({len(figure_paths)}):")
            for fp in figure_paths:
                parts.append(f"  - {fp}")

        return "\n".join(parts)

    @staticmethod
    def _get_section_content(draft: PaperDraft, section_name: str) -> str:
        """Get content of a specific section from the draft."""
        for s in draft.sections:
            if s.section_name == section_name:
                return s.content
        return ""

    @staticmethod
    def _strip_markdown(text: str) -> str:
        """Remove markdown formatting that would break LaTeX rendering."""
        import re
        lines = text.splitlines()
        cleaned = []
        for line in lines:
            # Remove markdown headers (# Title, ## Subtitle, etc.)
            stripped = re.sub(r"^#{1,6}\s+", "", line)
            # Remove bold **text** -> text
            stripped = re.sub(r"\*\*([^*]+)\*\*", r"\1", stripped)
            # Remove italic *text* -> text
            stripped = re.sub(r"\*([^*]+)\*", r"\1", stripped)
            # Remove inline code `text` -> text
            stripped = re.sub(r"`([^`]+)`", r"\1", stripped)
            cleaned.append(stripped)
        return "\n".join(cleaned).strip()

    @staticmethod
    def _write_draft_tex(draft: PaperDraft, path: Path, goal: str, abstract: str) -> None:
        """Write a simple LaTeX file from draft sections (fallback when no LatexBuilder)."""
        lines = [
            r"\documentclass[11pt,a4paper]{article}",
            r"\usepackage[margin=1in]{geometry}",
            r"\usepackage{times}",
            r"\usepackage{graphicx}",
            r"\usepackage{amsmath}",
            r"\usepackage{booktabs}",
            r"\usepackage{hyperref}",
            r"\title{Co-Scientist Research Report}",
            r"\author{Automated Co-Scientist System}",
            r"\date{\today}",
            r"\begin{document}",
            r"\maketitle",
        ]
        if abstract:
            lines.append(r"\begin{abstract}")
            lines.append(abstract)
            lines.append(r"\end{abstract}")

        section_titles = {
            "introduction": "Introduction",
            "related_work": "Related Work",
            "methodology": "Methodology",
            "experimental_setup": "Experimental Setup",
            "results": "Results",
            "ablation_study": "Ablation Study",
            "discussion": "Discussion",
            "conclusion": "Conclusion",
        }
        for s in draft.sections:
            if s.section_name == "abstract":
                continue
            title = section_titles.get(s.section_name, s.section_name.replace("_", " ").title())
            lines.append(f"\\section{{{title}}}")
            lines.append(s.content)
            lines.append("")

        lines.append(r"\end{document}")
        path.write_text("\n".join(lines), encoding="utf-8")

    @staticmethod
    def _compile_pdf(workdir: Path, tex_name: str) -> Dict[str, Any]:
        log_path = workdir / "compile.log"
        report: Dict[str, Any] = {
            "attempted": False,
            "success": False,
            "tool": "pdflatex",
            "tex_file": tex_name,
            "log_file": str(log_path),
            "error": "",
        }
        pdflatex = shutil.which("pdflatex")
        if pdflatex is None:
            report["error"] = "pdflatex is not installed; skipped compilation"
            log_path.write_text(report["error"] + "\n", encoding="utf-8")
            return report

        report["attempted"] = True
        logs: list[str] = []
        return_code = 0
        for pass_idx in (1, 2):
            proc = subprocess.run(
                [pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex_name],
                cwd=str(workdir),
                check=False,
                capture_output=True,
                text=True,
            )
            logs.append(f"=== pdflatex pass {pass_idx} (exit {proc.returncode}) ===\n{proc.stdout}\n{proc.stderr}\n")
            return_code = proc.returncode
            if proc.returncode != 0:
                report["error"] = f"pdflatex failed on pass {pass_idx} with exit code {proc.returncode}"
                break

        log_path.write_text("\n".join(logs), encoding="utf-8")
        pdf_path = workdir / Path(tex_name).with_suffix(".pdf").name
        report["return_code"] = return_code
        report["pdf_file"] = str(pdf_path) if pdf_path.exists() else None
        report["success"] = return_code == 0 and pdf_path.exists()
        if report["attempted"] and not report["success"] and not report["error"]:
            report["error"] = "Compilation completed without a generated PDF"
        return report

    @staticmethod
    def _paper_metrics(
        papers: List[PaperRecord], hypotheses: List[Hypothesis], verdicts: List[HypothesisVerdict],
    ) -> Dict[str, Any]:
        verdict_counts: Dict[str, int] = {}
        for verdict in verdicts:
            key = verdict.verdict or "UNKNOWN"
            verdict_counts[key] = verdict_counts.get(key, 0) + 1
        return {
            "related_work_count": len(papers),
            "hypothesis_count": len(hypotheses),
            "verdict_count": len(verdicts),
            "verdict_breakdown": verdict_counts,
        }

    def _generate_abstract(
        self,
        goal: str,
        hypotheses: List[Hypothesis],
        verdicts: List[HypothesisVerdict],
        analyses: Optional[List[StatisticalAnalysis]] = None,
        runs: Optional[list] = None,
    ) -> str:
        if not self.llm:
            return f"This report presents an autonomous co-scientist pipeline run for the goal: {goal or 'N/A'}."
        hyp_text = "; ".join(h.title for h in hypotheses[:5]) if hypotheses else "none"
        verdict_text = "; ".join(f"{v.verdict}({v.confidence:.2f})" for v in verdicts[:5]) if verdicts else "none"

        # Build factual metrics summary so the LLM doesn't hallucinate numbers
        metrics_text = ""
        if runs:
            for run in runs:
                if hasattr(run, "metrics") and isinstance(run.metrics, dict):
                    agg = run.metrics.get("aggregate_metrics", {})
                    if agg:
                        h_id = getattr(run, "hypothesis_id", "?")[:8]
                        metrics_text += f"  {h_id}: {agg}\n"

        analysis_text = ""
        if analyses:
            for a in analyses:
                if a.comparisons:
                    for c in a.comparisons:
                        analysis_text += (
                            f"  {a.hypothesis_id[:8]} vs {c.baseline}: "
                            f"p={c.p_value:.4f}, d={c.effect_size:.3f}, sig={c.significant}\n"
                        )

        try:
            result = self.llm.text(
                system=(
                    "You write concise scientific abstracts for research papers. 150-250 words. "
                    "Do NOT use markdown formatting (no #, **, `, etc.). "
                    "Write plain text only. Do NOT invent or fabricate any numbers. "
                    "Only report statistics that appear in the provided metrics."
                ),
                prompt=(
                    f"Research goal: {goal}\n"
                    f"Top hypotheses: {hyp_text}\n"
                    f"Experiment verdicts: {verdict_text}\n"
                    f"Actual experiment metrics:\n{metrics_text or '  No metrics available'}\n"
                    f"Statistical analysis:\n{analysis_text or '  No statistical comparisons'}\n\n"
                    "Write a formal abstract. Only use numbers from the metrics above. "
                    "Do not invent p-values, confidence intervals, or accuracy numbers."
                ),
            )
            return self._strip_markdown(result)
        except Exception:
            return f"This report presents an autonomous co-scientist pipeline run for the goal: {goal or 'N/A'}."

    @staticmethod
    def _export_bundle(paper_dir: Path, tex_path: Path, compile_report_path: Path, metrics_path: Path) -> None:
        bundle_dir = paper_dir / "export_bundle"
        bundle_dir.mkdir(parents=True, exist_ok=True)

        exported: List[str] = []
        for path in [
            tex_path,
            paper_dir / "main.pdf",
            paper_dir / "compile.log",
            paper_dir / "references.bib",
            paper_dir / "paper_draft.json",
            compile_report_path,
            metrics_path,
        ]:
            if path.exists():
                target = bundle_dir / path.name
                shutil.copy2(path, target)
                exported.append(target.name)

        # Copy figures
        figures_dir = paper_dir / "figures"
        if figures_dir.exists():
            bundle_figures = bundle_dir / "figures"
            bundle_figures.mkdir(exist_ok=True)
            for fig in figures_dir.glob("*.pdf"):
                target = bundle_figures / fig.name
                shutil.copy2(fig, target)
                exported.append(f"figures/{fig.name}")

        manifest = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "bundle_dir": str(bundle_dir),
            "files": exported,
        }
        (bundle_dir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
