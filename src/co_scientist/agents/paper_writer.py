from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from co_scientist.models import Hypothesis, HypothesisVerdict, PaperRecord
from co_scientist.publishing.latex_builder import LatexBuilder


class PaperWriterAgent:
    def __init__(self, builder: LatexBuilder, llm=None) -> None:
        self.builder = builder
        self.llm = llm

    def write(self, goal: str, papers: list[PaperRecord], hypotheses: list[Hypothesis], verdicts: list[HypothesisVerdict], run_dir: Path, constraints: dict | None = None) -> Path:
        paper_dir = run_dir / "paper"
        run_results = {}
        run_results_path = run_dir / "run_results.json"
        if run_results_path.exists():
            try:
                loaded = json.loads(run_results_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    run_results = loaded
            except Exception:
                run_results = {}

        abstract_text = self._generate_abstract(goal, hypotheses, verdicts)
        constraints_text = ""
        if constraints:
            if "text" in constraints and len(constraints) == 1:
                constraints_text = str(constraints["text"])
            else:
                constraints_text = "; ".join(f"{k}: {v}" for k, v in constraints.items())

        tex_path = self.builder.build(
            goal, papers, hypotheses, verdicts, run_results, paper_dir,
            abstract_text=abstract_text, constraints_text=constraints_text,
        )
        compile_report = self._compile_pdf(paper_dir, tex_path.name)
        compile_report_path = paper_dir / "compile_report.json"
        compile_report_path.write_text(json.dumps(compile_report, indent=2), encoding="utf-8")

        paper_metrics = self._paper_metrics(papers, hypotheses, verdicts)
        metrics_path = paper_dir / "paper_metrics.json"
        metrics_path.write_text(json.dumps(paper_metrics, indent=2), encoding="utf-8")

        self._export_bundle(paper_dir, tex_path, compile_report_path, metrics_path)
        return tex_path

    @staticmethod
    def _compile_pdf(workdir: Path, tex_name: str) -> dict[str, Any]:
        log_path = workdir / "compile.log"
        report: dict[str, Any] = {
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
        papers: list[PaperRecord], hypotheses: list[Hypothesis], verdicts: list[HypothesisVerdict]
    ) -> dict[str, Any]:
        verdict_counts: dict[str, int] = {}
        for verdict in verdicts:
            key = verdict.verdict or "UNKNOWN"
            verdict_counts[key] = verdict_counts.get(key, 0) + 1
        return {
            "related_work_count": len(papers),
            "hypothesis_count": len(hypotheses),
            "verdict_count": len(verdicts),
            "verdict_breakdown": verdict_counts,
        }

    def _generate_abstract(self, goal: str, hypotheses: list[Hypothesis], verdicts: list[HypothesisVerdict]) -> str:
        if not self.llm:
            return f"This report presents an autonomous co-scientist pipeline run for the goal: {goal or 'N/A'}."
        hyp_text = "; ".join(h.title for h in hypotheses[:5]) if hypotheses else "none"
        verdict_text = "; ".join(f"{v.verdict}({v.confidence:.2f})" for v in verdicts[:5]) if verdicts else "none"
        try:
            return self.llm.text(
                system="You write concise scientific abstracts for CVPR-style papers. 150-250 words. No markdown.",
                prompt=(
                    f"Research goal: {goal}\n"
                    f"Top hypotheses: {hyp_text}\n"
                    f"Experiment verdicts: {verdict_text}\n\n"
                    "Write a formal abstract summarizing the research goal, methodology (multi-agent co-scientist with "
                    "Elo tournament ranking and automated benchmarking), key findings from the experiments, and conclusions. "
                    "Do not use markdown or LaTeX commands."
                ),
            )
        except Exception:
            return f"This report presents an autonomous co-scientist pipeline run for the goal: {goal or 'N/A'}."

    @staticmethod
    def _export_bundle(paper_dir: Path, tex_path: Path, compile_report_path: Path, metrics_path: Path) -> None:
        bundle_dir = paper_dir / "export_bundle"
        bundle_dir.mkdir(parents=True, exist_ok=True)

        exported: list[str] = []
        for path in [
            tex_path,
            paper_dir / "main.pdf",
            paper_dir / "compile.log",
            compile_report_path,
            metrics_path,
        ]:
            if path.exists():
                target = bundle_dir / path.name
                shutil.copy2(path, target)
                exported.append(target.name)

        manifest = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "bundle_dir": str(bundle_dir),
            "files": exported,
        }
        (bundle_dir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
