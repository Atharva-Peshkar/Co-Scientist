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
    ) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        env = Environment(autoescape=False, trim_blocks=True, lstrip_blocks=True)
        env.filters["latex"] = self._latex_escape
        template = env.from_string(self.template_path.read_text(encoding="utf-8"))

        top_h = sorted(hypotheses or [], key=lambda h: getattr(h, "elo_score", 0.0), reverse=True)[:5]
        verdict_map = {v.hypothesis_id: v for v in verdicts or [] if getattr(v, "hypothesis_id", None)}
        benchmark_rows = self._benchmark_rows(run_results)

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
            author_one="Atharva Peshkar",
            author_two="Claude (Anthropic)",
        )
        path = out_dir / "main.tex"
        path.write_text(tex, encoding="utf-8")
        return path

    @staticmethod
    def _benchmark_rows(run_results: Optional[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Best-effort extraction of a compact benchmark table from run_results.json.
        Expected structure: results[*].metrics.by_config["task=...|baseline=..."] => dict of numeric metrics.
        """
        if not isinstance(run_results, dict):
            return []
        results = run_results.get("results")
        if not isinstance(results, list) or not results:
            return []
        first = results[0] if isinstance(results[0], dict) else None
        if not first:
            return []
        metrics = first.get("metrics")
        if not isinstance(metrics, dict):
            return []
        by_config = metrics.get("by_config")
        if not isinstance(by_config, dict):
            return []

        rows: list[dict[str, Any]] = []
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

            top1 = value.get("top1") if isinstance(value.get("top1"), (int, float)) else None
            if top1 is None:
                top1 = value.get("accuracy") if isinstance(value.get("accuracy"), (int, float)) else None

            params = value.get("params") if isinstance(value.get("params"), (int, float)) else None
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
