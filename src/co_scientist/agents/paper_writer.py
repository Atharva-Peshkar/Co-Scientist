from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from co_scientist.models import Hypothesis, HypothesisVerdict, PaperRecord
from co_scientist.publishing.latex_builder import LatexBuilder


class PaperWriterAgent:
    def __init__(self, builder: LatexBuilder) -> None:
        self.builder = builder

    def write(self, goal: str, papers: list[PaperRecord], hypotheses: list[Hypothesis], verdicts: list[HypothesisVerdict], run_dir: Path) -> Path:
        paper_dir = run_dir / "paper"
        tex_path = self.builder.build(goal, papers, hypotheses, verdicts, paper_dir)
        self._compile_pdf(paper_dir, tex_path.name)
        return tex_path

    @staticmethod
    def _compile_pdf(workdir: Path, tex_name: str) -> None:
        if shutil.which("pdflatex") is None:
            return
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", tex_name],
            cwd=str(workdir),
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
