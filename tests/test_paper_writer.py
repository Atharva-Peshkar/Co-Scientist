import json
from pathlib import Path

from co_scientist.agents.paper_writer import PaperWriterAgent
from co_scientist.models import Hypothesis, HypothesisVerdict, PaperRecord


class DummyBuilder:
    def build(self, goal, papers, hypotheses, verdicts, run_results, out_dir: Path, **kwargs):
        _ = (goal, papers, hypotheses, verdicts, run_results)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "main.tex"
        path.write_text("\\documentclass{article}\\begin{document}ok\\end{document}", encoding="utf-8")
        return path


def test_write_creates_export_bundle_with_logs_and_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr("co_scientist.agents.paper_writer.shutil.which", lambda _: None)

    writer = PaperWriterAgent(builder=DummyBuilder())
    papers = [PaperRecord(id="p1", title="Paper 1", abstract="A")]
    h = Hypothesis(id="h1", title="H", description="D", rationale="R", proposal="P")
    verdicts = [HypothesisVerdict(hypothesis_id="h1", verdict="SUPPORTED", confidence=0.9, reasoning="good")]

    tex_path = writer.write(goal="test goal", papers=papers, hypotheses=[h], verdicts=verdicts, run_dir=tmp_path)
    assert tex_path.exists()

    paper_dir = tmp_path / "paper"
    compile_report = json.loads((paper_dir / "compile_report.json").read_text(encoding="utf-8"))
    assert compile_report["attempted"] is False
    assert "pdflatex is not installed" in compile_report["error"]

    bundle_dir = paper_dir / "export_bundle"
    assert (bundle_dir / "main.tex").exists()
    assert (bundle_dir / "compile.log").exists()
    assert (bundle_dir / "compile_report.json").exists()
    assert (bundle_dir / "paper_metrics.json").exists()
    manifest = json.loads((bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    assert "main.tex" in manifest["files"]
