from __future__ import annotations

import re
from pathlib import Path
from typing import Any, List, Optional

from jinja2 import Environment

from co_scientist.models import Hypothesis, HypothesisVerdict, PaperRecord


class LatexBuilder:
    def __init__(self, template_path: Path) -> None:
        self.template_path = template_path

    def build(
        self,
        goal: str,
        papers: List[PaperRecord],
        hypotheses: List[Hypothesis],
        verdicts: List[HypothesisVerdict],
        run_results: Optional[dict[str, Any]],
        out_dir: Path,
        abstract_text: str = "",
        constraints_text: str = "",
        figure_paths: Optional[List[str]] = None,
        ablation_results: Optional[List[dict]] = None,
        statistical_analyses: Optional[list] = None,
    ) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        env = Environment(autoescape=False, trim_blocks=True, lstrip_blocks=True)
        env.filters["latex"] = self._latex_escape
        template = env.from_string(self.template_path.read_text(encoding="utf-8"))

        top_h = sorted(hypotheses or [], key=lambda h: getattr(h, "elo_score", 0.0), reverse=True)[:5]
        verdict_map = {v.hypothesis_id: v for v in verdicts or [] if getattr(v, "hypothesis_id", None)}
        benchmark_rows = self._benchmark_rows(run_results)

        # Convert figure paths to relative paths (just filename) for LaTeX
        relative_figures = []
        if figure_paths:
            for fp in figure_paths:
                p = Path(fp)
                # Use figures/filename.pdf (relative to paper dir)
                relative_figures.append(f"figures/{p.name}")

        # Build ablation results from statistical analyses if not provided
        if not ablation_results and statistical_analyses:
            ablation_results = self._build_ablation_from_analyses(statistical_analyses)

        # Check if references.bib exists
        bib_exists = (out_dir / "references.bib").exists()

        tex = template.render(
            title="Co-Scientist Research Report",
            goal=goal or "N/A",
            abstract_text=abstract_text or f"This report presents an autonomous co-scientist pipeline run for the goal: {goal or 'N/A'}.",
            constraints_text=constraints_text,
            related_work=(papers or [])[:20],
            hypotheses=top_h,
            all_hypotheses=hypotheses or [],
            verdict_map=verdict_map,
            benchmark_rows=benchmark_rows,
            num_papers=len(papers or []),
            num_hypotheses=len(hypotheses or []),
            num_verdicts=len(verdicts or []),
            author_one="Dhenenjay",
            author_two="Atharva Peshkar",
            organization="AxionOrbital Space",
            figure_paths=relative_figures,
            ablation_results=ablation_results or [],
            bib_file_exists=bib_exists,
            statistical_analyses=statistical_analyses or [],
        )
        path = out_dir / "main.tex"
        path.write_text(tex, encoding="utf-8")
        return path

    @staticmethod
    def _build_ablation_from_analyses(analyses: list) -> list:
        """Synthesize ablation-style results from statistical comparison data."""
        ablation_results = []
        for a in analyses:
            comparisons = getattr(a, "comparisons", [])
            for comp in comparisons:
                baseline = getattr(comp, "baseline", "unknown")
                cand_mean = getattr(comp, "candidate_mean", 0.0)
                bl_mean = getattr(comp, "baseline_mean", 0.0)
                # Skip degenerate entries where both are 0
                if cand_mean == 0.0 and bl_mean == 0.0:
                    continue
                delta = cand_mean - bl_mean
                # Get hypothesis ID for labeling
                h_id = getattr(a, "hypothesis_id", "")[:8]
                ablation_results.append({
                    "component_removed": f"{h_id}: candidate vs {baseline}",
                    "full_score": cand_mean,
                    "ablated_score": bl_mean,
                    "delta": delta,
                })
        return ablation_results

    @staticmethod
    def _benchmark_rows(run_results: Optional[dict[str, Any]]) -> list[dict[str, Any]]:
        if not isinstance(run_results, dict):
            return []
        results = run_results.get("results")
        if not isinstance(results, list) or not results:
            return []

        rows: list[dict[str, Any]] = []
        # Iterate ALL results (not just first), collecting by_config from each
        for result_entry in results:
            if not isinstance(result_entry, dict):
                continue
            metrics = result_entry.get("metrics")
            if not isinstance(metrics, dict):
                continue
            by_config = metrics.get("by_config")
            if not isinstance(by_config, dict):
                continue

            for key, value in by_config.items():
                if not isinstance(value, dict):
                    continue
                task = ""
                baseline = ""
                m_task = re.search(r"(?:^|\|)task=([^|]+)", str(key))
                if m_task:
                    task = m_task.group(1)
                m_base = re.search(r"(?:^|\|)baseline=([^|]+)", str(key))
                if m_base:
                    baseline = m_base.group(1)

                # Try multiple metric name variants (LLM-generated code uses different names)
                top1 = None
                for k in ("top1", "accuracy", "test_accuracy", "val_accuracy", "acc"):
                    v = value.get(k)
                    if isinstance(v, (int, float)) and v > 0:
                        top1 = float(v)
                        break

                params = None
                for k in ("params", "parameter_count", "num_params", "total_params"):
                    v = value.get(k)
                    if isinstance(v, (int, float)) and v > 0:
                        params = float(v)
                        break

                macs = value.get("macs") if isinstance(value.get("macs"), (int, float)) else None
                latency = value.get("latency_cpu") if isinstance(value.get("latency_cpu"), (int, float)) else None

                rows.append(
                    {
                        "task": task or "unknown",
                        "baseline": baseline or str(key),
                        "top1": float(top1) if top1 is not None else None,
                        "params_m": float(params) / 1e6 if params is not None else None,
                        "macs_m": float(macs) / 1e6 if macs is not None else None,
                        "latency_ms": float(latency) * 1000.0 if latency is not None else None,
                    }
                )

        rows.sort(key=lambda r: (str(r.get("task")), str(r.get("baseline"))))
        return rows

    @staticmethod
    def _latex_escape(value: object) -> str:
        if value is None:
            return ""
        text = str(value)
        replacements = [
            ("\\", r"\textbackslash{}"),
            ("&", r"\&"),
            ("%", r"\%"),
            ("$", r"\$"),
            ("#", r"\#"),
            ("_", r"\_"),
            ("{", r"\{"),
            ("}", r"\}"),
            ("~", r"\textasciitilde{}"),
            ("^", r"\textasciicircum{}"),
        ]
        for src, dst in replacements:
            text = text.replace(src, dst)
        return text
