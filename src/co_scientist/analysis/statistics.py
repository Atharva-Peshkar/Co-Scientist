"""Statistics engine for experiment analysis.

Pure math — no LLM calls. Uses scipy.stats for hypothesis testing,
conformal prediction for coverage intervals, and bootstrap for CIs.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class StatisticsEngine:
    """Provides statistical analysis for experiment results."""

    def __init__(self, significance_level: float = 0.05, conformal_coverage: float = 0.95) -> None:
        self.alpha = significance_level
        self.coverage = conformal_coverage

    def compare(
        self,
        candidate_scores: List[float],
        baseline_scores: List[float],
    ) -> Dict[str, float]:
        """Compare candidate vs baseline using paired t-test or Wilcoxon.

        Uses paired t-test when n >= 20, Wilcoxon signed-rank otherwise.
        Returns p_value, effect_size (Cohen's d), and bootstrap CI.
        """
        from scipy import stats

        a = np.array(candidate_scores, dtype=float)
        b = np.array(baseline_scores, dtype=float)

        if len(a) != len(b):
            raise ValueError(f"Mismatched lengths: candidate={len(a)}, baseline={len(b)}")
        if len(a) < 2:
            return {
                "p_value": 1.0,
                "effect_size": 0.0,
                "ci_lower": 0.0,
                "ci_upper": 0.0,
                "significant": False,
                "test_used": "none",
                "candidate_mean": float(np.mean(a)),
                "baseline_mean": float(np.mean(b)),
            }

        diffs = a - b
        # Choose test based on sample size
        if len(a) >= 20:
            stat, p_value = stats.ttest_rel(a, b)
            test_name = "paired_t_test"
        else:
            # Wilcoxon requires non-zero diffs
            nonzero = diffs[diffs != 0]
            if len(nonzero) < 2:
                p_value = 1.0
                test_name = "wilcoxon_degenerate"
            else:
                stat, p_value = stats.wilcoxon(nonzero)
                test_name = "wilcoxon"

        d = self.cohens_d(a, b)
        ci_lo, ci_hi = self.bootstrap_ci(diffs)

        return {
            "p_value": float(p_value),
            "effect_size": float(d),
            "ci_lower": float(ci_lo),
            "ci_upper": float(ci_hi),
            "significant": bool(p_value < self.alpha),
            "test_used": test_name,
            "candidate_mean": float(np.mean(a)),
            "baseline_mean": float(np.mean(b)),
        }

    def conformal_interval(
        self,
        calibration_scores: List[float],
        test_score: float,
    ) -> Tuple[float, float]:
        """Split conformal prediction interval.

        Given calibration residuals and a test prediction, returns
        (lower, upper) bounds at the configured coverage level.
        """
        cal = np.array(calibration_scores, dtype=float)
        n = len(cal)
        if n == 0:
            return (test_score - 1.0, test_score + 1.0)

        # Quantile level for coverage
        q_level = min(1.0, (1.0 - self.coverage) * (1.0 + 1.0 / n))
        quantile = float(np.quantile(np.abs(cal), 1.0 - q_level))

        return (test_score - quantile, test_score + quantile)

    def bootstrap_ci(
        self,
        data: np.ndarray,
        n_bootstrap: int = 5000,
        ci_level: float = 0.95,
    ) -> Tuple[float, float]:
        """Bootstrap confidence interval for the mean."""
        rng = np.random.default_rng(seed=42)
        n = len(data)
        if n == 0:
            return (0.0, 0.0)

        boot_means = np.array([
            np.mean(rng.choice(data, size=n, replace=True))
            for _ in range(n_bootstrap)
        ])

        alpha_half = (1.0 - ci_level) / 2.0
        lo = float(np.percentile(boot_means, 100 * alpha_half))
        hi = float(np.percentile(boot_means, 100 * (1.0 - alpha_half)))
        return (lo, hi)

    @staticmethod
    def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
        """Compute Cohen's d effect size for paired samples."""
        diffs = a - b
        mean_diff = float(np.mean(diffs))
        std_diff = float(np.std(diffs, ddof=1))
        if std_diff < 1e-12:
            # Zero variance means perfect consistency — effect is either infinite or zero
            return float(np.sign(mean_diff)) * 10.0 if abs(mean_diff) > 1e-12 else 0.0
        return mean_diff / std_diff

    def holm_bonferroni(self, p_values: List[float]) -> List[bool]:
        """Holm-Bonferroni correction for multiple comparisons.

        Returns list of booleans indicating which tests remain significant.
        """
        n = len(p_values)
        if n == 0:
            return []

        indexed = sorted(enumerate(p_values), key=lambda x: x[1])
        results = [False] * n

        for rank, (orig_idx, p) in enumerate(indexed):
            adjusted_alpha = self.alpha / (n - rank)
            if p < adjusted_alpha:
                results[orig_idx] = True
            else:
                # Once one fails, all subsequent (higher p-values) also fail
                break

        return results

    def analyze_hypothesis(
        self,
        candidate_results: Dict[str, List[float]],
        baseline_results: Dict[str, Dict[str, List[float]]],
        primary_metric: str = "top1",
    ) -> Dict:
        """Full statistical analysis for one hypothesis.

        Args:
            candidate_results: {metric_name: [values_per_seed]}
            baseline_results: {baseline_name: {metric_name: [values_per_seed]}}
            primary_metric: The metric to use for significance testing

        Returns:
            Dict with comparisons, conformal intervals, and overall significance.
        """
        comparisons = []
        p_values = []

        candidate_primary = candidate_results.get(primary_metric, [])

        for baseline_name, bl_metrics in baseline_results.items():
            bl_primary = bl_metrics.get(primary_metric, [])
            if not candidate_primary or not bl_primary:
                continue

            # Ensure same length by truncating to minimum
            min_len = min(len(candidate_primary), len(bl_primary))
            result = self.compare(candidate_primary[:min_len], bl_primary[:min_len])
            result["baseline"] = baseline_name
            comparisons.append(result)
            p_values.append(result["p_value"])

        # Apply Holm-Bonferroni correction
        if p_values:
            corrected = self.holm_bonferroni(p_values)
            for i, comp in enumerate(comparisons):
                comp["significant_corrected"] = corrected[i]

        # Conformal interval on candidate primary metric
        conf_lower, conf_upper = (0.0, 0.0)
        if len(candidate_primary) >= 3:
            # Use leave-one-out residuals for conformal
            mean_val = float(np.mean(candidate_primary))
            residuals = [abs(v - mean_val) for v in candidate_primary]
            conf_lower, conf_upper = self.conformal_interval(
                residuals[:-1], candidate_primary[-1]
            )

        overall_sig = any(
            c.get("significant_corrected", c.get("significant", False))
            and c.get("candidate_mean", 0) > c.get("baseline_mean", 0)
            for c in comparisons
        )

        return {
            "comparisons": comparisons,
            "conformal_lower": conf_lower,
            "conformal_upper": conf_upper,
            "overall_significant": overall_sig,
        }
