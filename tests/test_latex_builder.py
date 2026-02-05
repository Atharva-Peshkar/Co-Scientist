from co_scientist.models import Hypothesis, HypothesisVerdict, PaperRecord
from co_scientist.publishing.latex_builder import LatexBuilder


def test_latex_builder_escapes_special_characters(tmp_path):
    template = tmp_path / "main.tex.j2"
    template.write_text(
        "\\section*{ {{ goal|latex }} }\n"
        "{{ related_work[0].title|latex }}\n"
        "{{ hypotheses[0].title|latex }}\n"
        "{{ verdict_map[hypotheses[0].id].reasoning|latex }}\n",
        encoding="utf-8",
    )
    builder = LatexBuilder(template)
    paper = PaperRecord(id="p1", title="A&B_10%", abstract="x")
    hyp = Hypothesis(id="h1", title="Model_$1", description="d", rationale="r", proposal="p")
    verdict = HypothesisVerdict(hypothesis_id="h1", verdict="SUPPORTED", confidence=0.8, reasoning="Uses #tags")

    tex_path = builder.build("Goal_%", [paper], [hyp], [verdict], run_results={}, out_dir=tmp_path / "out")
    rendered = tex_path.read_text(encoding="utf-8")

    assert "Goal\\_\\%" in rendered
    assert "A\\&B\\_10\\%" in rendered
    assert "Model\\_\\$1" in rendered
    assert "Uses \\#tags" in rendered
