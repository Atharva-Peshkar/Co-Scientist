"""TrueSkill-based ranking agent with smart matchmaking.

Replaces Elo with Microsoft TrueSkill for hypothesis ranking:
- μ (mu): estimated quality of the hypothesis (higher = better)
- σ (sigma): uncertainty of that estimate (lower = more confident)
- Draw support: scientific debates often end in "both are valid"
- Conservative ranking: μ - 3σ penalizes uncertainty
- Smart matchmaking: picks the most informative pair to debate next

The Elo fields on Hypothesis are still updated for backwards compatibility,
but TrueSkill (mu, sigma) is the primary ranking signal.
"""

from __future__ import annotations

import logging
import math
import random
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple, Union

import trueskill

from co_scientist.agents.proximity import ProximityResult
from co_scientist.models import Hypothesis, TournamentMatch

logger = logging.getLogger(__name__)


def conservative_score(mu: float, sigma: float, k: float = 3.0) -> float:
    """μ - kσ: penalizes uncertainty. Used for leaderboard sorting."""
    return mu - k * sigma


class RankingAgent:
    """TrueSkill-based hypothesis ranking with smart matchmaking.

    Keeps both TrueSkill (mu, sigma) and Elo scores updated for
    backwards compatibility. TrueSkill is the primary signal.
    """

    def __init__(
        self,
        llm: Any,  # LLMProvider or ClaudeClient — both have judge_pair()
        k_factor: int = 32,
        draw_probability: float = 0.10,
    ) -> None:
        self.llm = llm
        self.k_factor = k_factor

        # Create a TrueSkill environment with the configured draw probability
        self.env = trueskill.TrueSkill(
            mu=25.0,
            sigma=25.0 / 3,
            beta=25.0 / 6,
            tau=25.0 / 300,
            draw_probability=draw_probability,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_tournament(
        self,
        hypotheses: List[Hypothesis],
        proximity: ProximityResult,
        num_matches: int,
    ) -> List[TournamentMatch]:
        """Run a tournament: pick pairs, debate, update ratings."""
        if len(hypotheses) < 2:
            return []

        # Use smart matchmaking instead of random proximity-weighted sampling
        pairs = self._suggest_matches(hypotheses, proximity, num_matches)
        matches: List[TournamentMatch] = []
        by_id = {h.id: h for h in hypotheses}

        for a_id, b_id in pairs:
            a = by_id[a_id]
            b = by_id[b_id]
            debate_depth = self._debate_depth(hypotheses, a, b)

            winner_label, is_draw, rationale, confidence, vote_breakdown = (
                self._judge_match(a, b, debate_depth)
            )

            # Determine winner ID
            if is_draw:
                winner_id = "DRAW"
            else:
                winner_id = a.id if winner_label == "A" else b.id

            # --- TrueSkill update ---
            old_mu_a, old_sigma_a = a.trueskill_mu, a.trueskill_sigma
            old_mu_b, old_sigma_b = b.trueskill_mu, b.trueskill_sigma

            rating_a = self.env.create_rating(mu=a.trueskill_mu, sigma=a.trueskill_sigma)
            rating_b = self.env.create_rating(mu=b.trueskill_mu, sigma=b.trueskill_sigma)

            if is_draw:
                # TrueSkill draw: narrows sigma for both, keeps mu close
                (new_a,), (new_b,) = self.env.rate(
                    [(rating_a,), (rating_b,)], ranks=[0, 0]  # same rank = draw
                )
            elif winner_id == a.id:
                (new_a,), (new_b,) = self.env.rate(
                    [(rating_a,), (rating_b,)], ranks=[0, 1]  # a wins
                )
            else:
                (new_a,), (new_b,) = self.env.rate(
                    [(rating_a,), (rating_b,)], ranks=[1, 0]  # b wins
                )

            a.trueskill_mu = new_a.mu
            a.trueskill_sigma = new_a.sigma
            b.trueskill_mu = new_b.mu
            b.trueskill_sigma = new_b.sigma
            a.matches_played += 1
            b.matches_played += 1

            # --- Elo update (backwards compat) ---
            if is_draw:
                elo_score_a = 0.5
            else:
                elo_score_a = 1.0 if winner_id == a.id else 0.0
            delta_a, delta_b = self._elo_update(a.elo_score, b.elo_score, elo_score_a)
            a.elo_score += delta_a
            b.elo_score += delta_b

            matches.append(
                TournamentMatch(
                    hypothesis_a=a.id,
                    hypothesis_b=b.id,
                    debate_depth=debate_depth,
                    rationale=rationale,
                    winner=winner_id,
                    is_draw=is_draw,
                    judge_confidence=confidence,
                    vote_breakdown=vote_breakdown,
                    elo_delta_a=delta_a,
                    elo_delta_b=delta_b,
                    mu_delta_a=new_a.mu - old_mu_a,
                    mu_delta_b=new_b.mu - old_mu_b,
                    sigma_a_after=new_a.sigma,
                    sigma_b_after=new_b.sigma,
                )
            )

            logger.info(
                "Match: %s vs %s → %s (draw=%s) | "
                "A: μ=%.1f→%.1f σ=%.1f→%.1f | B: μ=%.1f→%.1f σ=%.1f→%.1f",
                a.title[:30], b.title[:30],
                "DRAW" if is_draw else winner_id[:8],
                is_draw,
                old_mu_a, new_a.mu, old_sigma_a, new_a.sigma,
                old_mu_b, new_b.mu, old_sigma_b, new_b.sigma,
            )

        return matches

    def get_leaderboard(
        self,
        hypotheses: List[Hypothesis],
        mode: str = "conservative",
    ) -> List[Hypothesis]:
        """Return hypotheses sorted by TrueSkill rating.

        Modes:
        - "conservative": μ - 3σ (penalizes uncertainty, recommended)
        - "aggressive": μ only (good for finding dark horses)
        """
        if mode == "aggressive":
            return sorted(hypotheses, key=lambda h: h.trueskill_mu, reverse=True)
        # Conservative: penalize uncertainty
        return sorted(
            hypotheses,
            key=lambda h: conservative_score(h.trueskill_mu, h.trueskill_sigma),
            reverse=True,
        )

    def suggest_next_match(
        self,
        hypotheses: List[Hypothesis],
        seen_pairs: Optional[set] = None,
    ) -> Optional[Tuple[str, str]]:
        """Pick the most informative pair to debate next.

        Strategy: match quality — pick the pair where TrueSkill predicts the
        closest match (highest draw probability). This maximizes information
        gain per debate.
        """
        if len(hypotheses) < 2:
            return None
        seen = seen_pairs or set()
        best_pair: Optional[Tuple[str, str]] = None
        best_quality = -1.0

        for i, a in enumerate(hypotheses):
            for b in hypotheses[i + 1:]:
                key = tuple(sorted((a.id, b.id)))
                if key in seen:
                    continue
                quality = self.env.quality(
                    [(self.env.create_rating(a.trueskill_mu, a.trueskill_sigma),),
                     (self.env.create_rating(b.trueskill_mu, b.trueskill_sigma),)],
                )
                if quality > best_quality:
                    best_quality = quality
                    best_pair = (a.id, b.id)

        return best_pair

    # ------------------------------------------------------------------
    # Smart matchmaking
    # ------------------------------------------------------------------

    def _suggest_matches(
        self,
        hypotheses: List[Hypothesis],
        proximity: ProximityResult,
        num_matches: int,
    ) -> List[Tuple[str, str]]:
        """Pick matches using a blend of TrueSkill quality + proximity.

        Strategy:
        - 50% of matches: TrueSkill quality (most informative — closest μ values)
        - 30% of matches: proximity-aware (similar hypotheses, from the paper)
        - 20% of matches: uncertainty reduction (highest σ hypotheses)
        """
        seen: set = set()
        chosen: List[Tuple[str, str]] = []

        n_quality = max(1, int(num_matches * 0.5))
        n_proximity = max(1, int(num_matches * 0.3))
        n_uncertainty = num_matches - n_quality - n_proximity

        # --- Quality matches (TrueSkill match quality) ---
        quality_pairs = self._quality_based_pairs(hypotheses, seen, n_quality)
        chosen.extend(quality_pairs)

        # --- Proximity matches (paper's approach) ---
        prox_pairs = self._proximity_based_pairs(hypotheses, proximity, seen, n_proximity)
        chosen.extend(prox_pairs)

        # --- Uncertainty reduction (debate the unknowns) ---
        unc_pairs = self._uncertainty_based_pairs(hypotheses, seen, n_uncertainty)
        chosen.extend(unc_pairs)

        return chosen

    def _quality_based_pairs(
        self, hypotheses: List[Hypothesis], seen: set, count: int
    ) -> List[Tuple[str, str]]:
        """Pick pairs with highest TrueSkill match quality (closest contest)."""
        pairs_with_quality: List[Tuple[float, str, str]] = []

        for i, a in enumerate(hypotheses):
            for b in hypotheses[i + 1:]:
                key = tuple(sorted((a.id, b.id)))
                if key in seen:
                    continue
                quality = self.env.quality(
                    [(self.env.create_rating(a.trueskill_mu, a.trueskill_sigma),),
                     (self.env.create_rating(b.trueskill_mu, b.trueskill_sigma),)],
                )
                pairs_with_quality.append((quality, a.id, b.id))

        pairs_with_quality.sort(reverse=True)
        result = []
        for quality, a_id, b_id in pairs_with_quality[:count]:
            key = tuple(sorted((a_id, b_id)))
            seen.add(key)
            result.append((a_id, b_id))
        return result

    def _proximity_based_pairs(
        self,
        hypotheses: List[Hypothesis],
        proximity: ProximityResult,
        seen: set,
        count: int,
    ) -> List[Tuple[str, str]]:
        """Pick pairs based on proximity (similar hypotheses should be compared)."""
        result: List[Tuple[str, str]] = []
        ids = [h.id for h in hypotheses]
        guard = 0

        while len(result) < count and guard < 5000:
            guard += 1
            h = random.choice(hypotheses)
            nn = proximity.nearest_neighbors.get(h.id, [])
            if not nn:
                continue
            candidates = [nid for nid, _ in nn if nid != h.id]
            if not candidates:
                continue
            other_id = random.choice(candidates)
            key = tuple(sorted((h.id, other_id)))
            if key in seen:
                continue
            seen.add(key)
            result.append((h.id, other_id))

        return result

    def _uncertainty_based_pairs(
        self, hypotheses: List[Hypothesis], seen: set, count: int
    ) -> List[Tuple[str, str]]:
        """Pick pairs with highest uncertainty (σ) — debate the unknowns."""
        by_sigma = sorted(hypotheses, key=lambda h: h.trueskill_sigma, reverse=True)
        result: List[Tuple[str, str]] = []

        for i, a in enumerate(by_sigma):
            if len(result) >= count:
                break
            for b in by_sigma[i + 1:]:
                if len(result) >= count:
                    break
                key = tuple(sorted((a.id, b.id)))
                if key in seen:
                    continue
                seen.add(key)
                result.append((a.id, b.id))

        return result

    # ------------------------------------------------------------------
    # Debate judging
    # ------------------------------------------------------------------

    @staticmethod
    def _debate_depth(hypotheses: List[Hypothesis], a: Hypothesis, b: Hypothesis) -> str:
        """Multi-turn for top 25% by conservative score, single-turn for rest."""
        scored = sorted(
            hypotheses,
            key=lambda h: conservative_score(h.trueskill_mu, h.trueskill_sigma),
            reverse=True,
        )
        top_cutoff = max(2, math.ceil(0.25 * len(scored)))
        top_ids = {h.id for h in scored[:top_cutoff]}
        return "multi-turn" if a.id in top_ids and b.id in top_ids else "single-turn"

    @staticmethod
    def _format_hypothesis_for_debate(h: Hypothesis, round_info: str) -> str:
        """Build rich context for tournament debates."""
        parts = [
            round_info,
            f"Title: {h.title}",
            f"Description: {h.description}",
            f"Proposal: {h.proposal}",
            f"Scores: novelty={h.novelty_score:.2f}, testability={h.testability_score:.2f}, feasibility={h.feasibility_score:.2f}",
            f"TrueSkill: \u03bc={h.trueskill_mu:.1f}, \u03c3={h.trueskill_sigma:.2f}",
            f"Novelty distance: {h.novelty_distance:.2f}",
        ]
        if h.critique:
            parts.append(f"Critique: {h.critique[:300]}")
        if h.evidence:
            evidence_lines = [f"  - {e.claim} (confidence: {e.confidence:.2f})" for e in h.evidence[:3]]
            parts.append("Evidence:\n" + "\n".join(evidence_lines))
        if h.known_failures:
            parts.append("Known failures: " + "; ".join(h.known_failures[:3]))
        return "\n".join(parts)

    def _judge_match(
        self, a: Hypothesis, b: Hypothesis, debate_depth: str
    ) -> Tuple[str, bool, str, float, dict]:
        """Judge a match. Returns (winner_label, is_draw, rationale, confidence, breakdown)."""
        rounds = 3 if debate_depth == "multi-turn" else 1
        votes: Counter = Counter()
        rationales: List[str] = []

        for round_idx in range(rounds):
            round_info = f"Round {round_idx + 1}/{rounds}"
            judgment = self.llm.judge_pair(
                hypothesis_a=self._format_hypothesis_for_debate(a, round_info),
                hypothesis_b=self._format_hypothesis_for_debate(b, round_info),
                debate_depth=debate_depth,
            )
            winner = str(judgment.get("winner", "A")).strip().upper()
            if winner == "DRAW":
                votes["DRAW"] += 1
            elif winner in {"A", "B"}:
                votes[winner] += 1
            else:
                votes["A"] += 1  # default fallback
            rationale = str(judgment.get("rationale", "")).strip()
            if rationale:
                rationales.append(rationale)

        # Determine outcome
        if votes["DRAW"] > rounds / 2:
            is_draw = True
            winner_label = "DRAW"
        elif votes["A"] > votes["B"]:
            is_draw = False
            winner_label = "A"
        elif votes["B"] > votes["A"]:
            is_draw = False
            winner_label = "B"
        elif votes["A"] == votes["B"] and votes["A"] > 0:
            # Tied votes between A and B: randomize to avoid positional bias
            is_draw = False
            winner_label = random.choice(["A", "B"])
        else:
            # All votes are DRAW or zero
            is_draw = True
            winner_label = "DRAW"

        confidence = votes[winner_label] / max(1, rounds)
        rationale = " | ".join(rationales[:3])
        total = max(1, rounds)
        breakdown = {
            "A": float(votes["A"]) / total,
            "B": float(votes["B"]) / total,
            "DRAW": float(votes["DRAW"]) / total,
        }
        return winner_label, is_draw, rationale, confidence, breakdown

    # ------------------------------------------------------------------
    # Legacy Elo (backwards compat)
    # ------------------------------------------------------------------

    def _elo_update(self, rating_a: float, rating_b: float, score_a: float) -> Tuple[float, float]:
        expect_a = 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))
        expect_b = 1.0 - expect_a
        score_b = 1.0 - score_a
        new_a = rating_a + self.k_factor * (score_a - expect_a)
        new_b = rating_b + self.k_factor * (score_b - expect_b)
        return new_a - rating_a, new_b - rating_b
