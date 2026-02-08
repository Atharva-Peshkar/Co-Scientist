#!/usr/bin/env python3
"""End-to-end test of the post-supervisor pipeline.

Creates realistic post-supervisor state, then runs all 8 new stages:
  1. experiment_design
  2. adaptive_execute (real GPU on Lambda)
  3. statistical_analysis
  4. verdict_tribunal
  5. visualization
  6. multi_pass_paper
  7. reproducibility_package
  8. compile_pdf_remote

Usage:
    python test_post_supervisor.py
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path
from uuid import uuid4

# Ensure src is on path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("test_post_supervisor")

from co_scientist.config.settings import Settings
from co_scientist.models import (
    EvidenceItem,
    ExperimentPlan,
    GapItem,
    Hypothesis,
    HypothesisStatus,
    PaperRecord,
    PaperSource,
    ResearchState,
    ReviewBundle,
    ReviewPass,
)


def build_fake_supervisor_output() -> ResearchState:
    """Create realistic state as if the supervisor loop just finished."""

    # A real-ish research goal
    goal = (
        "Investigate whether lightweight channel-attention mechanisms (e.g., SE blocks) "
        "can improve accuracy on small vision benchmarks while staying under 200K parameters."
    )

    # Simulated papers
    papers = [
        PaperRecord(
            id="p1", title="Squeeze-and-Excitation Networks",
            abstract="We propose SE blocks that adaptively recalibrate channel-wise feature responses.",
            authors=["Hu, Jie", "Shen, Li"], venue="CVPR", published_date="2018",
            source=PaperSource.ARXIV,
        ),
        PaperRecord(
            id="p2", title="EfficientNet: Rethinking Model Scaling",
            abstract="Systematically study model scaling and propose compound scaling method.",
            authors=["Tan, Mingxing", "Le, Quoc V."], venue="ICML", published_date="2019",
            source=PaperSource.ARXIV,
        ),
        PaperRecord(
            id="p3", title="MobileNets: Efficient CNNs for Mobile Vision",
            abstract="Depthwise separable convolutions for lightweight deep neural networks.",
            authors=["Howard, Andrew G."], venue="CVPR", published_date="2017",
            source=PaperSource.ARXIV,
        ),
    ]

    # Two hypotheses that survived the supervisor loop
    h1 = Hypothesis(
        id=str(uuid4()),
        title="SE-MicroNet: Channel Attention for Sub-200K CNNs",
        description=(
            "Adding Squeeze-and-Excitation blocks to a compact 3-layer CNN "
            "can improve CIFAR-10 accuracy by 2-5% with negligible parameter overhead."
        ),
        rationale=(
            "SE blocks are proven effective on large models (ResNet, Inception) but "
            "their benefit on very small models (<200K params) has not been studied."
        ),
        proposal=(
            "Insert SE blocks after each conv layer in a small_cnn architecture. "
            "Use reduction ratio r=4 to keep parameter count under 200K."
        ),
        evidence=[
            EvidenceItem(claim="SE blocks improve top-1 by 1-2% on ImageNet", source_id="p1", source_url="https://arxiv.org/abs/1709.01507", confidence=0.9),
        ],
        elo_score=1350.0,
        trueskill_mu=30.0,
        trueskill_sigma=5.0,
        novelty_score=0.65,
        testability_score=0.9,
        feasibility_score=0.85,
        status=HypothesisStatus.REVIEWED,
        matches_played=6,
    )

    h2 = Hypothesis(
        id=str(uuid4()),
        title="DepthSep-Tiny: Depthwise Separable Convolutions Below 150K Params",
        description=(
            "Replacing standard convolutions with depthwise separable convolutions "
            "in a tiny CNN can achieve comparable accuracy with 3x fewer parameters."
        ),
        rationale="MobileNet showed depthwise separable convolutions are efficient, but minimal models are untested.",
        proposal=(
            "Build a 4-layer depthwise separable CNN with width multiplier 0.25. "
            "Compare parameter count and accuracy vs standard small_cnn."
        ),
        evidence=[
            EvidenceItem(claim="Depthwise separable convolutions reduce params by 8-9x", source_id="p3", source_url="https://arxiv.org/abs/1704.04861", confidence=0.85),
        ],
        elo_score=1280.0,
        trueskill_mu=27.0,
        trueskill_sigma=6.0,
        novelty_score=0.5,
        testability_score=0.95,
        feasibility_score=0.9,
        status=HypothesisStatus.REVIEWED,
        matches_played=5,
    )

    # Fake review passes
    def _make_review(h_id):
        rp = ReviewPass(verdict="PROMISING", summary="Well-formulated hypothesis", confidence=0.7,
                        strengths=["Clear proposal", "Testable"], issues=["Needs ablation"])
        return ReviewBundle(hypothesis_id=h_id,
                          initial_review=rp, full_review=rp, deep_verification=rp,
                          observation_review=rp, simulation_review=rp, recurrent_review=rp)

    state = ResearchState(
        goal=goal,
        constraints={"text": "Maximum 200K parameters. Use CIFAR-10 and SVHN only. Runtime under 3 minutes per experiment."},
        papers=papers,
        gaps=[GapItem(title="Attention in micro-models", description="SE blocks untested below 200K params", impact_score=0.8, testability_score=0.9)],
        hypotheses=[h1, h2],
        reviews=[_make_review(h1.id), _make_review(h2.id)],
        iteration=1,
    )
    return state


def main():
    started = time.time()
    logger.info("=" * 60)
    logger.info("POST-SUPERVISOR PIPELINE TEST")
    logger.info("=" * 60)

    # Setup
    settings = Settings()
    run_id = f"test_post_sup_{int(time.time())}"
    run_dir = Path(settings.run_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Run directory: %s", run_dir)

    # Build state
    state = build_fake_supervisor_output()
    logger.info("Created state: %d hypotheses, %d papers, goal='%s'", len(state.hypotheses), len(state.papers), state.goal[:60])

    # Save initial state
    (run_dir / "initial_state.json").write_text(state.model_dump_json(indent=2), encoding="utf-8")

    # Build PipelineState dict for the graph nodes
    gs = {
        "goal": state.goal,
        "constraints": state.constraints,
        "run_id": run_id,
        "run_dir": str(run_dir),
        "execute_remote": True,
        "max_iterations": 1,
        "top_k": 2,
        "tournament_matches": 3,
        "research_state": state,
    }

    # Initialize PipelineNodes (creates all agents)
    logger.info("Initializing PipelineNodes...")
    from co_scientist.orchestration.graph import PipelineNodes
    nodes = PipelineNodes(settings)
    logger.info("PipelineNodes ready (LLM=%s)", settings.co_sci_model)

    results = {}

    # Helper: LangGraph nodes return partial dicts; merge them back
    def run_node(name, func):
        nonlocal gs
        ret = func(gs)
        gs.update(ret)
        return gs["research_state"]

    # === STAGE 1: Experiment Design ===
    logger.info("")
    logger.info("=" * 50)
    logger.info("STAGE 1: EXPERIMENT DESIGN")
    logger.info("=" * 50)
    t0 = time.time()
    state = run_node("experiment_design", nodes.experiment_design)
    results["experiment_design"] = {
        "designs": len(state.experiment_designs),
        "duration_sec": round(time.time() - t0, 1),
    }
    for d in state.experiment_designs:
        logger.info("  Design: h=%s, datasets=%s, baselines=%s, phase=%d",
                     d.hypothesis_id[:8], d.datasets, d.baselines, d.phase)
    logger.info("Stage 1 done in %.1fs", time.time() - t0)

    # === STAGE 2: Adaptive Execute ===
    logger.info("")
    logger.info("=" * 50)
    logger.info("STAGE 2: ADAPTIVE EXECUTE (Lambda GPU)")
    logger.info("=" * 50)
    t0 = time.time()
    state = run_node("adaptive_execute", nodes.adaptive_execute)
    results["adaptive_execute"] = {
        "runs": len(state.runs),
        "statuses": [r.status for r in state.runs],
        "duration_sec": round(time.time() - t0, 1),
    }
    for r in state.runs:
        logger.info("  Run: h=%s, status=%s, metrics=%s",
                     r.hypothesis_id[:8], r.status,
                     {k: v for k, v in (r.metrics or {}).items() if k != "by_config"})
    logger.info("Stage 2 done in %.1fs", time.time() - t0)

    # === STAGE 3: Statistical Analysis ===
    logger.info("")
    logger.info("=" * 50)
    logger.info("STAGE 3: STATISTICAL ANALYSIS")
    logger.info("=" * 50)
    t0 = time.time()
    state = run_node("statistical_analysis", nodes.statistical_analysis)
    results["statistical_analysis"] = {
        "analyses": len(state.statistical_analyses),
        "duration_sec": round(time.time() - t0, 1),
    }
    for a in state.statistical_analyses:
        logger.info("  Analysis: h=%s, sig=%s, conformal=[%.4f, %.4f], comparisons=%d",
                     a.hypothesis_id[:8], a.overall_significant,
                     a.conformal_lower, a.conformal_upper, len(a.comparisons))
    logger.info("Stage 3 done in %.1fs", time.time() - t0)

    # === STAGE 4: Verdict Tribunal ===
    logger.info("")
    logger.info("=" * 50)
    logger.info("STAGE 4: VERDICT TRIBUNAL")
    logger.info("=" * 50)
    t0 = time.time()
    state = run_node("verdict_tribunal", nodes.verdict_tribunal_node)
    results["verdict_tribunal"] = {
        "deliberations": len(state.verdict_deliberations),
        "verdicts": [(d.hypothesis_id[:8], d.final_verdict, round(d.confidence, 2)) for d in state.verdict_deliberations],
        "duration_sec": round(time.time() - t0, 1),
    }
    for d in state.verdict_deliberations:
        logger.info("  Tribunal: h=%s → %s (conf=%.2f, dissent=%d)",
                     d.hypothesis_id[:8], d.final_verdict, d.confidence, len(d.dissenting_opinions))
    logger.info("Stage 4 done in %.1fs", time.time() - t0)

    # === STAGE 5: Visualization ===
    logger.info("")
    logger.info("=" * 50)
    logger.info("STAGE 5: VISUALIZATION")
    logger.info("=" * 50)
    t0 = time.time()
    state = run_node("visualization", nodes.visualization)
    results["visualization"] = {
        "figures": len(state.figure_paths),
        "paths": state.figure_paths,
        "duration_sec": round(time.time() - t0, 1),
    }
    for fp in state.figure_paths:
        logger.info("  Figure: %s", fp)
    logger.info("Stage 5 done in %.1fs", time.time() - t0)

    # === STAGE 6: Multi-Pass Paper ===
    logger.info("")
    logger.info("=" * 50)
    logger.info("STAGE 6: MULTI-PASS PAPER")
    logger.info("=" * 50)
    t0 = time.time()
    state = run_node("multi_pass_paper", nodes.multi_pass_paper)
    paper_tex = run_dir / "paper" / "main.tex"
    results["multi_pass_paper"] = {
        "tex_exists": paper_tex.exists(),
        "tex_size": paper_tex.stat().st_size if paper_tex.exists() else 0,
        "bib_exists": (run_dir / "paper" / "references.bib").exists(),
        "duration_sec": round(time.time() - t0, 1),
    }
    logger.info("  TeX: %s (%d bytes)", paper_tex, results["multi_pass_paper"]["tex_size"])
    logger.info("  BibTeX: %s", results["multi_pass_paper"]["bib_exists"])
    logger.info("Stage 6 done in %.1fs", time.time() - t0)

    # === STAGE 7: Reproducibility Package ===
    logger.info("")
    logger.info("=" * 50)
    logger.info("STAGE 7: REPRODUCIBILITY PACKAGE")
    logger.info("=" * 50)
    t0 = time.time()
    state = run_node("reproducibility_package", nodes.reproducibility_package)
    repro_dir = run_dir / "reproducibility"
    repro_files = list(repro_dir.glob("*")) if repro_dir.exists() else []
    results["reproducibility_package"] = {
        "files": [f.name for f in repro_files],
        "duration_sec": round(time.time() - t0, 1),
    }
    for f in repro_files:
        logger.info("  %s (%d bytes)", f.name, f.stat().st_size)
    logger.info("Stage 7 done in %.1fs", time.time() - t0)

    # === STAGE 8: Compile PDF Remote ===
    logger.info("")
    logger.info("=" * 50)
    logger.info("STAGE 8: COMPILE PDF REMOTE")
    logger.info("=" * 50)
    t0 = time.time()
    run_node("compile_pdf_remote", nodes.compile_pdf_remote)
    pdf_path = run_dir / "paper" / "main.pdf"
    results["compile_pdf_remote"] = {
        "pdf_exists": pdf_path.exists(),
        "pdf_size": pdf_path.stat().st_size if pdf_path.exists() else 0,
        "duration_sec": round(time.time() - t0, 1),
    }
    logger.info("  PDF: %s (%d bytes)", pdf_path, results["compile_pdf_remote"]["pdf_size"])
    logger.info("Stage 8 done in %.1fs", time.time() - t0)

    # === SUMMARY ===
    total_time = time.time() - started
    logger.info("")
    logger.info("=" * 60)
    logger.info("PIPELINE TEST COMPLETE — %.1fs total", total_time)
    logger.info("=" * 60)
    logger.info("")

    # Save final state
    (run_dir / "final_state.json").write_text(state.model_dump_json(indent=2), encoding="utf-8")

    # Save results summary
    results["total_duration_sec"] = round(total_time, 1)
    (run_dir / "test_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Print summary table
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    for stage, data in results.items():
        if stage == "total_duration_sec":
            continue
        dur = data.get("duration_sec", "?")
        print(f"  {stage:30s}  {dur:>6}s  {json.dumps({k:v for k,v in data.items() if k != 'duration_sec' and k != 'paths'}, default=str)[:80]}")
    print(f"\n  {'TOTAL':30s}  {results['total_duration_sec']:>6}s")
    print(f"\n  Output: {run_dir}")
    print("=" * 60)

    # Check for failures
    failed = []
    if not results["adaptive_execute"]["runs"]:
        failed.append("adaptive_execute: no runs")
    if not results["verdict_tribunal"]["deliberations"]:
        failed.append("verdict_tribunal: no deliberations")
    if not results["multi_pass_paper"]["tex_exists"]:
        failed.append("multi_pass_paper: no tex file")

    if failed:
        print(f"\nWARNINGS: {', '.join(failed)}")
        return 1
    else:
        print("\nAll stages completed successfully!")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
