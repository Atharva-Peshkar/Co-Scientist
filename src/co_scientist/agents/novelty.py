"""Novelty scoring — the Devil's Advocate.

Computes how semantically distant each hypothesis is from the seed paper
corpus.  This fights the TrueSkill bias toward "safe" ideas by rewarding
hypotheses that explore genuinely new territory.

The composite score blends quality (TrueSkill conservative = μ - 3σ)
with novelty (semantic distance from the seed corpus):

    composite = α * normalized_trueskill + (1 - α) * novelty_distance

α is configurable:
  - 0.8 → conservative (incremental research)
  - 0.6 → balanced (default — slightly favors quality)
  - 0.3 → adventurous (breakthrough-seeking)

α decays toward a floor as iterations progress, encouraging more
exploration over time once the "safe" ideas are established.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from co_scientist.agents.ranking import conservative_score
from co_scientist.models import Hypothesis, PaperRecord

logger = logging.getLogger(__name__)


def compute_novelty_distances(
    hypotheses: List[Hypothesis],
    seed_papers: List[PaperRecord],
) -> None:
    """Compute novelty_distance for each hypothesis (in-place).

    novelty_distance = 1 - max_similarity_to_any_seed_paper
    Range: 0.0 (identical to existing work) to 1.0 (completely novel).
    """
    if not hypotheses or not seed_papers:
        return

    # Build documents: hypotheses + seed papers
    hyp_docs = [f"{h.title}\n{h.description}\n{h.proposal}" for h in hypotheses]
    paper_docs = [f"{p.title}\n{p.abstract[:500]}" for p in seed_papers]

    all_docs = hyp_docs + paper_docs
    n_hyp = len(hyp_docs)

    try:
        vect = TfidfVectorizer(stop_words="english", max_features=5000)
        matrix = vect.fit_transform(all_docs)

        # Similarity: each hypothesis vs all seed papers
        hyp_matrix = matrix[:n_hyp]
        paper_matrix = matrix[n_hyp:]

        sim = cosine_similarity(hyp_matrix, paper_matrix)  # (n_hyp, n_papers)

        for i, h in enumerate(hypotheses):
            max_sim = float(np.max(sim[i])) if sim[i].size > 0 else 0.0
            h.novelty_distance = max(0.0, min(1.0, 1.0 - max_sim))

        logger.info(
            "Novelty distances computed: min=%.2f, max=%.2f, mean=%.2f",
            min(h.novelty_distance for h in hypotheses),
            max(h.novelty_distance for h in hypotheses),
            sum(h.novelty_distance for h in hypotheses) / len(hypotheses),
        )
    except Exception as exc:
        logger.warning("Novelty distance computation failed: %s", exc)


def compute_composite_scores(
    hypotheses: List[Hypothesis],
    alpha: float = 0.6,
    iteration: int = 0,
    max_iterations: int = 3,
    alpha_floor: float = 0.4,
) -> None:
    """Compute composite_score blending TrueSkill quality + novelty (in-place).

    α decays linearly from the configured value toward alpha_floor as
    iterations progress:
        effective_α = α - (α - alpha_floor) * (iteration / max_iterations)

    This means early iterations favor quality (safe exploration) and later
    iterations favor novelty (breakthrough-seeking).
    """
    if not hypotheses:
        return

    # Decay α over iterations
    if max_iterations > 0 and iteration > 0:
        decay_fraction = min(1.0, iteration / max_iterations)
        effective_alpha = alpha - (alpha - alpha_floor) * decay_fraction
    else:
        effective_alpha = alpha

    # Normalize TrueSkill conservative scores to [0, 1]
    ts_scores = [conservative_score(h.trueskill_mu, h.trueskill_sigma) for h in hypotheses]
    ts_min = min(ts_scores) if ts_scores else 0.0
    ts_max = max(ts_scores) if ts_scores else 1.0
    ts_range = ts_max - ts_min if ts_max > ts_min else 1.0

    for i, h in enumerate(hypotheses):
        normalized_ts = (ts_scores[i] - ts_min) / ts_range
        h.composite_score = (
            effective_alpha * normalized_ts
            + (1.0 - effective_alpha) * h.novelty_distance
        )

    logger.info(
        "Composite scores: α=%.2f (effective), iteration=%d/%d, "
        "best=%s (composite=%.3f, μ=%.1f, novelty=%.2f)",
        effective_alpha, iteration, max_iterations,
        max(hypotheses, key=lambda h: h.composite_score).title[:40],
        max(h.composite_score for h in hypotheses),
        max(hypotheses, key=lambda h: h.composite_score).trueskill_mu,
        max(hypotheses, key=lambda h: h.composite_score).novelty_distance,
    )


def get_diverse_top_k(
    hypotheses: List[Hypothesis],
    k: int,
    alpha: float = 0.6,
    iteration: int = 0,
    max_iterations: int = 3,
    alpha_floor: float = 0.4,
    seed_papers: Optional[List[PaperRecord]] = None,
) -> List[Hypothesis]:
    """Select top-k hypotheses balancing quality AND novelty.

    This is the "Devil's Advocate" selection: instead of just picking the
    top-k by TrueSkill, we pick the top-k by composite_score which blends
    quality with semantic distance from the seed corpus.
    """
    if not hypotheses:
        return []

    # Compute novelty distances if seed papers provided
    if seed_papers:
        compute_novelty_distances(hypotheses, seed_papers)

    # Compute composite scores
    compute_composite_scores(
        hypotheses,
        alpha=alpha,
        iteration=iteration,
        max_iterations=max_iterations,
        alpha_floor=alpha_floor,
    )

    # Sort by composite score and return top-k
    ranked = sorted(hypotheses, key=lambda h: h.composite_score, reverse=True)
    return ranked[:k]
