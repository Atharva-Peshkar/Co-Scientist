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

    def parameter_efficiency_scatter(
        self,
        by_config: Dict[str, Any],
        output_path: Optional[Path] = None,
    ) -> Path:
        """Scatter plot: accuracy vs parameter count for all baselines."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        points = []
        for config_key, metrics in by_config.items():
            if not isinstance(metrics, dict):
                continue
            bl_match = re.search(r"baseline=([^|]+)", str(config_key))
            baseline = bl_match.group(1) if bl_match else "unknown"
            top1 = metrics.get("top1")
            params = metrics.get("params")
            if isinstance(top1, (int, float)) and isinstance(params, (int, float)):
                points.append((baseline, float(params) / 1e3, float(top1)))

        if not points:
            raise ValueError("No valid data for scatter plot")

        fig, ax = plt.subplots(figsize=(5, 3.5))
        for i, (bl, p, acc) in enumerate(points):
            color = COLORBLIND_PALETTE[i % len(COLORBLIND_PALETTE)]
            ax.scatter(p, acc, c=color, s=120, zorder=5, edgecolors="white", linewidth=1)
            ax.annotate(bl, (p, acc), textcoords="offset points", xytext=(8, 4), fontsize=7)

        ax.set_xlabel("Parameters (K)", fontsize=9)
        ax.set_ylabel("Top-1 Accuracy", fontsize=9)
        ax.set_title("Accuracy vs. Model Size", fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        output_path = output_path or Path("param_efficiency.pdf")
        fig.savefig(str(output_path), format="pdf", dpi=150, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def verdict_summary_chart(
        self,
        deliberations: list,
        output_path: Optional[Path] = None,
    ) -> Path:
        """Horizontal bar chart showing tribunal verdicts with confidence."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if not deliberations:
            raise ValueError("No deliberations for verdict chart")

        labels = []
        confidences = []
        colors = []
        verdict_colors = {"SUPPORTED": COLORBLIND_PALETTE[3], "REFUTED": COLORBLIND_PALETTE[6],
                          "INCONCLUSIVE": COLORBLIND_PALETTE[5]}

        for d in deliberations:
            h_id = getattr(d, "hypothesis_id", "?")[:8]
            verdict = getattr(d, "final_verdict", "?")
            conf = getattr(d, "confidence", 0.0)
            labels.append(f"{h_id}: {verdict}")
            confidences.append(conf)
            colors.append(verdict_colors.get(verdict, COLORBLIND_PALETTE[4]))

        fig, ax = plt.subplots(figsize=(5, max(2, len(labels) * 0.6)))
        y_pos = range(len(labels))
        bars = ax.barh(y_pos, confidences, color=colors, edgecolor="white", linewidth=0.5, height=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Confidence", fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_title("Verdict Tribunal Results", fontsize=10)
        for bar, conf in zip(bars, confidences):
            ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                    f"{conf:.0%}", va="center", fontsize=8)
        plt.tight_layout()

        output_path = output_path or Path("verdict_summary.pdf")
        fig.savefig(str(output_path), format="pdf", dpi=150, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def metrics_heatmap(
        self,
        by_config: Dict[str, Any],
        output_path: Optional[Path] = None,
    ) -> Path:
        """Heatmap of all metrics across task-baseline configs."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        rows = []
        row_labels = []
        metric_names = set()
        for config_key, metrics in by_config.items():
            if not isinstance(metrics, dict):
                continue
            bl_match = re.search(r"baseline=([^|]+)", str(config_key))
            task_match = re.search(r"task=([^|]+)", str(config_key))
            label = f"{task_match.group(1) if task_match else '?'}/{bl_match.group(1) if bl_match else '?'}"
            numeric = {}
            for k, v in metrics.items():
                if isinstance(v, (int, float)) and v != 0:
                    numeric[k] = float(v)
                    metric_names.add(k)
            if numeric:
                rows.append(numeric)
                row_labels.append(label)

        if not rows or not metric_names:
            raise ValueError("No valid data for heatmap")

        # Normalize each metric to [0, 1]
        cols = sorted(metric_names)
        data = []
        for row in rows:
            data.append([row.get(c, 0.0) for c in cols])
        arr = np.array(data)
        # Per-column min-max normalization
        for j in range(arr.shape[1]):
            col_min, col_max = arr[:, j].min(), arr[:, j].max()
            if col_max > col_min:
                arr[:, j] = (arr[:, j] - col_min) / (col_max - col_min)
            else:
                arr[:, j] = 0.5

        fig, ax = plt.subplots(figsize=(max(5, len(cols) * 0.9), max(2.5, len(row_labels) * 0.5)))
        sns.heatmap(arr, annot=True, fmt=".2f", cmap="YlOrRd",
                    xticklabels=[c.replace("_", " ") for c in cols],
                    yticklabels=row_labels, ax=ax, cbar_kws={"label": "Normalized"})
        ax.set_title("Metrics Overview (normalized)", fontsize=10)
        plt.xticks(fontsize=7, rotation=30, ha="right")
        plt.yticks(fontsize=7)
        plt.tight_layout()

        output_path = output_path or Path("metrics_heatmap.pdf")
        fig.savefig(str(output_path), format="pdf", dpi=150, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def pipeline_architecture(
        self,
        output_path: Optional[Path] = None,
    ) -> Path:
        """Pipeline architecture diagram showing all 8 stages."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyBboxPatch

        stages = [
            ("Literature\nIngestion", COLORBLIND_PALETTE[1]),
            ("Gap\nMining", COLORBLIND_PALETTE[1]),
            ("Supervisor\nLoop", COLORBLIND_PALETTE[0]),
            ("Experiment\nDesign", COLORBLIND_PALETTE[2]),
            ("Adaptive\nExecution", COLORBLIND_PALETTE[3]),
            ("Statistical\nAnalysis", COLORBLIND_PALETTE[4]),
            ("Verdict\nTribunal", COLORBLIND_PALETTE[6]),
            ("Visualization", COLORBLIND_PALETTE[5]),
            ("Paper\nWriting", COLORBLIND_PALETTE[7]),
            ("PDF\nCompile", COLORBLIND_PALETTE[8]),
        ]

        fig, ax = plt.subplots(figsize=(7, 2.2))
        ax.set_xlim(-0.5, len(stages) - 0.5)
        ax.set_ylim(-0.8, 1.2)
        ax.axis("off")

        box_w, box_h = 0.7, 0.7
        for i, (name, color) in enumerate(stages):
            x = i
            rect = FancyBboxPatch((x - box_w/2, -box_h/2), box_w, box_h,
                                   boxstyle="round,pad=0.05", facecolor=color, edgecolor="white",
                                   linewidth=1.5, alpha=0.85)
            ax.add_patch(rect)
            ax.text(x, 0, name, ha="center", va="center", fontsize=5.5,
                    fontweight="bold", color="white")
            if i < len(stages) - 1:
                ax.annotate("", xy=(i + 0.4, 0), xytext=(i + 0.6, 0),
                           arrowprops=dict(arrowstyle="->", color="#333333", lw=1.2))

        ax.set_title("Co-Scientist Pipeline Architecture", fontsize=9, fontweight="bold", pad=10)
        plt.tight_layout()

        output_path = output_path or Path("pipeline_arch.pdf")
        fig.savefig(str(output_path), format="pdf", dpi=200, bbox_inches="tight")
        plt.close(fig)
        return output_path
