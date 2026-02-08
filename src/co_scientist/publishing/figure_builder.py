"""Figure builder — pure matplotlib/seaborn, no LLM calls.

Generates publication-quality figures for the research paper:
- Comparison bar charts with error bars and significance stars
- Ablation heatmaps
- Conformal prediction bands
- Radar plots for multi-criteria hypothesis comparison

Uses Paul Tol's colorblind-safe palette. Outputs PDF for LaTeX.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Paul Tol's colorblind-safe qualitative palette
COLORBLIND_PALETTE = [
    "#332288",  # indigo
    "#88CCEE",  # cyan
    "#44AA99",  # teal
    "#117733",  # green
    "#999933",  # olive
    "#DDCC77",  # sand
    "#CC6677",  # rose
    "#882255",  # wine
    "#AA4499",  # purple
]


class FigureBuilder:
    """Generates publication-quality matplotlib figures."""

    def comparison_bar_chart(
        self,
        by_config: Dict[str, Any],
        hypothesis_title: str,
        analysis: Any = None,
        output_path: Optional[Path] = None,
        metric_key: str = "top1",
    ) -> Path:
        """Bar chart comparing candidate vs baselines with error bars and significance stars."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Parse by_config: keys like "task=cifar10|baseline=candidate"
        tasks: Dict[str, Dict[str, float]] = {}
        for config_key, metrics in by_config.items():
            if not isinstance(metrics, dict):
                continue
            task_match = re.search(r"task=([^|]+)", str(config_key))
            baseline_match = re.search(r"baseline=([^|]+)", str(config_key))
            task = task_match.group(1) if task_match else "unknown"
            baseline = baseline_match.group(1) if baseline_match else "unknown"
            val = metrics.get(metric_key)
            if val is not None and isinstance(val, (int, float)):
                tasks.setdefault(task, {})[baseline] = float(val)

        if not tasks:
            raise ValueError("No valid data for bar chart")

        # Flatten to a simple grouped bar chart
        all_baselines = sorted(set(b for t in tasks.values() for b in t))
        task_names = sorted(tasks.keys())

        fig, ax = plt.subplots(figsize=(max(6, len(task_names) * 2), 4))
        x = np.arange(len(task_names))
        width = 0.8 / max(len(all_baselines), 1)

        for i, baseline in enumerate(all_baselines):
            values = [tasks.get(t, {}).get(baseline, 0.0) for t in task_names]
            color = COLORBLIND_PALETTE[i % len(COLORBLIND_PALETTE)]
            bars = ax.bar(x + i * width, values, width, label=baseline, color=color)

            # Add significance stars from analysis
            if analysis and hasattr(analysis, "comparisons"):
                for comp in analysis.comparisons:
                    if getattr(comp, "baseline", "") == baseline and getattr(comp, "significant", False):
                        for j, v in enumerate(values):
                            if v > 0:
                                ax.text(x[j] + i * width, v + 0.01, "*", ha="center", fontsize=14, fontweight="bold")

        ax.set_xlabel("Task")
        ax.set_ylabel(metric_key.replace("_", " ").title())
        ax.set_title(hypothesis_title, fontsize=10)
        ax.set_xticks(x + width * (len(all_baselines) - 1) / 2)
        ax.set_xticklabels(task_names, rotation=30, ha="right")
        ax.legend(fontsize=8)
        ax.set_ylim(bottom=0)
        plt.tight_layout()

        output_path = output_path or Path("comparison.pdf")
        fig.savefig(str(output_path), format="pdf", dpi=150, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def ablation_heatmap(
        self,
        components: List[str],
        metrics: List[str],
        values: List[List[float]],
        output_path: Optional[Path] = None,
    ) -> Path:
        """Heatmap showing ablation study results."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        data = np.array(values)
        fig, ax = plt.subplots(figsize=(max(6, len(metrics) * 1.5), max(4, len(components) * 0.6)))
        sns.heatmap(
            data, annot=True, fmt=".3f", cmap="RdYlGn",
            xticklabels=metrics, yticklabels=components,
            ax=ax, cbar_kws={"label": "Score"},
        )
        ax.set_title("Ablation Study Results", fontsize=11)
        ax.set_xlabel("Metric")
        ax.set_ylabel("Component Removed")
        plt.tight_layout()

        output_path = output_path or Path("ablation.pdf")
        fig.savefig(str(output_path), format="pdf", dpi=150, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def conformal_bands(
        self,
        analysis: Any,
        hypothesis_title: str,
        output_path: Optional[Path] = None,
    ) -> Path:
        """Plot conformal prediction interval."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 3))

        lower = getattr(analysis, "conformal_lower", 0.0)
        upper = getattr(analysis, "conformal_upper", 0.0)
        mid = (lower + upper) / 2
        coverage = getattr(analysis, "conformal_coverage", 0.95)

        ax.barh(
            [hypothesis_title[:30]],
            [upper - lower],
            left=[lower],
            color=COLORBLIND_PALETTE[1],
            alpha=0.6,
            edgecolor=COLORBLIND_PALETTE[0],
            linewidth=1.5,
        )
        ax.plot([mid], [0], "D", color=COLORBLIND_PALETTE[0], markersize=10, zorder=5)
        ax.set_xlabel("Score")
        ax.set_title(f"Conformal Prediction Interval ({coverage*100:.0f}% coverage)", fontsize=10)
        plt.tight_layout()

        output_path = output_path or Path("conformal.pdf")
        fig.savefig(str(output_path), format="pdf", dpi=150, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def radar_plot(
        self,
        hypotheses: list,
        output_path: Optional[Path] = None,
    ) -> Path:
        """Radar/spider plot comparing hypotheses across multiple criteria."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        criteria = ["Novelty", "Testability", "Feasibility", "TrueSkill"]
        n_criteria = len(criteria)
        angles = np.linspace(0, 2 * np.pi, n_criteria, endpoint=False).tolist()
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))

        for i, h in enumerate(hypotheses[:5]):
            # Normalize TrueSkill to 0-1 range (mu typically 0-50)
            ts_norm = min(1.0, max(0.0, getattr(h, "trueskill_mu", 25.0) / 50.0))
            values = [
                getattr(h, "novelty_score", 0.0),
                getattr(h, "testability_score", 0.0),
                getattr(h, "feasibility_score", 0.0),
                ts_norm,
            ]
            values += values[:1]

            color = COLORBLIND_PALETTE[i % len(COLORBLIND_PALETTE)]
            label = getattr(h, "title", f"H{i+1}")[:25]
            ax.plot(angles, values, "o-", color=color, linewidth=1.5, label=label, markersize=4)
            ax.fill(angles, values, color=color, alpha=0.1)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(criteria, fontsize=9)
        ax.set_ylim(0, 1)
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=7)
        ax.set_title("Hypothesis Comparison", fontsize=11, pad=20)
        plt.tight_layout()

        output_path = output_path or Path("radar.pdf")
        fig.savefig(str(output_path), format="pdf", dpi=150, bbox_inches="tight")
        plt.close(fig)
        return output_path
