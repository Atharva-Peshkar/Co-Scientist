"""Visualization Agent — decides what figures to generate and delegates to FigureBuilder.

Analyzes experiment results and statistical analyses to determine
which visualizations would be most informative for the paper.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from co_scientist.llm.providers import LLMProvider, ToolDef
from co_scientist.memory import ContextMemory
from co_scientist.models import (
    ExperimentRun,
    Hypothesis,
    StatisticalAnalysis,
    VerdictDeliberation,
)

logger = logging.getLogger(__name__)


class VisualizationAgent:
    """Decides what figures to generate based on experiment results."""

    def __init__(
        self,
        llm: LLMProvider,
        tools: Optional[List[ToolDef]] = None,
        memory: Optional[ContextMemory] = None,
    ) -> None:
        self.llm = llm
        self.tools = tools or []
        self.memory = memory

    def generate_figures(
        self,
        hypotheses: List[Hypothesis],
        runs: List[ExperimentRun],
        analyses: List[StatisticalAnalysis],
        deliberations: List[VerdictDeliberation],
        output_dir: Path,
    ) -> List[str]:
        """Generate all appropriate figures and return list of paths."""
        from co_scientist.publishing.figure_builder import FigureBuilder

        output_dir.mkdir(parents=True, exist_ok=True)
        builder = FigureBuilder()
        figure_paths: List[str] = []

        # 1. Comparison bar charts for each hypothesis with multiple baselines
        runs_by_h = {r.hypothesis_id: r for r in runs}
        analyses_by_h = {a.hypothesis_id: a for a in analyses}

        for h in hypotheses:
            run = runs_by_h.get(h.id)
            analysis = analyses_by_h.get(h.id)
            if not run or not run.metrics:
                continue

            # Extract by_config metrics for bar chart
            by_config = {}
            metrics = run.metrics
            if isinstance(metrics, dict):
                by_config = metrics.get("by_config", {})

            if by_config:
                try:
                    path = builder.comparison_bar_chart(
                        by_config=by_config,
                        hypothesis_title=h.title[:40],
                        analysis=analysis,
                        output_path=output_dir / f"comparison_{h.id[:8]}.pdf",
                    )
                    figure_paths.append(str(path))
                except Exception as exc:
                    logger.warning("Bar chart for %s failed: %s", h.id[:8], exc)

            # Conformal bands if analysis available
            if analysis and analysis.conformal_lower != analysis.conformal_upper:
                try:
                    path = builder.conformal_bands(
                        analysis=analysis,
                        hypothesis_title=h.title[:40],
                        output_path=output_dir / f"conformal_{h.id[:8]}.pdf",
                    )
                    figure_paths.append(str(path))
                except Exception as exc:
                    logger.warning("Conformal plot for %s failed: %s", h.id[:8], exc)

        # 2. Parameter efficiency scatter (all configs combined)
        all_by_config = {}
        for h in hypotheses:
            run = runs_by_h.get(h.id)
            if run and isinstance(run.metrics, dict):
                for k, v in run.metrics.get("by_config", {}).items():
                    all_by_config[k] = v
        if all_by_config:
            try:
                path = builder.parameter_efficiency_scatter(
                    by_config=all_by_config,
                    output_path=output_dir / "param_efficiency.pdf",
                )
                figure_paths.append(str(path))
            except Exception as exc:
                logger.warning("Param efficiency plot failed: %s", exc)

        # 3. Verdict summary chart
        if deliberations:
            try:
                path = builder.verdict_summary_chart(
                    deliberations=deliberations,
                    output_path=output_dir / "verdict_summary.pdf",
                )
                figure_paths.append(str(path))
            except Exception as exc:
                logger.warning("Verdict chart failed: %s", exc)

        # 4. Metrics heatmap (all configs)
        if all_by_config:
            try:
                path = builder.metrics_heatmap(
                    by_config=all_by_config,
                    output_path=output_dir / "metrics_heatmap.pdf",
                )
                figure_paths.append(str(path))
            except Exception as exc:
                logger.warning("Metrics heatmap failed: %s", exc)

        # 5. Pipeline architecture diagram
        try:
            path = builder.pipeline_architecture(
                output_path=output_dir / "pipeline_arch.pdf",
            )
            figure_paths.append(str(path))
        except Exception as exc:
            logger.warning("Pipeline arch failed: %s", exc)

        # 6. Radar plot comparing top hypotheses
        if len(hypotheses) >= 2:
            try:
                path = builder.radar_plot(
                    hypotheses=hypotheses[:5],
                    output_path=output_dir / "hypothesis_radar.pdf",
                )
                figure_paths.append(str(path))
            except Exception as exc:
                logger.warning("Radar plot failed: %s", exc)

        logger.info("Generated %d figures in %s", len(figure_paths), output_dir)
        return figure_paths
