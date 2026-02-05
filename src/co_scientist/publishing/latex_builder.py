from __future__ import annotations

from pathlib import Path
from typing import List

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
        out_dir: Path,
    ) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        env = Environment(autoescape=False, trim_blocks=True, lstrip_blocks=True)
        env.filters["latex"] = self._latex_escape
        template = env.from_string(self.template_path.read_text(encoding="utf-8"))

        top_h = sorted(hypotheses or [], key=lambda h: getattr(h, "elo_score", 0.0), reverse=True)[:5]
        verdict_map = {v.hypothesis_id: v for v in verdicts or [] if getattr(v, "hypothesis_id", None)}

        tex = template.render(
            title="Codex 5.3 Co-Scientist Report",
            goal=goal or "N/A",
            related_work=(papers or [])[:20],
            hypotheses=top_h,
            verdict_map=verdict_map,
            author_one="Atharva Peshkar",
            author_two="Codex 5.3",
        )
        path = out_dir / "main.tex"
        path.write_text(tex, encoding="utf-8")
        return path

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
