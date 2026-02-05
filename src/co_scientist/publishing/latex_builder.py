from __future__ import annotations

from pathlib import Path
from typing import List

from jinja2 import Template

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
        template = Template(self.template_path.read_text(encoding="utf-8"))
        top_h = sorted(hypotheses, key=lambda h: h.elo_score, reverse=True)[:5]
        verdict_map = {v.hypothesis_id: v for v in verdicts}

        tex = template.render(
            title="Codex 5.3 Co-Scientist Report",
            goal=goal,
            related_work=papers[:20],
            hypotheses=top_h,
            verdict_map=verdict_map,
            author_one="Atharva Peshkar",
            author_two="Codex 5.3",
        )
        path = out_dir / "main.tex"
        path.write_text(tex, encoding="utf-8")
        return path
