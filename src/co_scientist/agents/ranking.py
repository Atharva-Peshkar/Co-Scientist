from __future__ import annotations

import math
import random
from collections import Counter
from typing import List, Tuple

from co_scientist.agents.proximity import ProximityResult
from co_scientist.llm.client import ClaudeClient
from co_scientist.models import Hypothesis, TournamentMatch

# Type alias: RankingAgent accepts either ClaudeClient or LLMProvider.
# Both expose judge_pair(hypothesis_a, hypothesis_b, debate_depth) -> dict.
from typing import Union


class RankingAgent:
    def __init__(self, llm: Union[ClaudeClient, "LLMProvider"], k_factor: int = 32) -> None:
        self.llm = llm
        self.k_factor = k_factor

    def run_tournament(
        self,
        hypotheses: List[Hypothesis],
        proximity: ProximityResult,
        num_matches: int,
    ) -> List[TournamentMatch]:
        if len(hypotheses) < 2:
            return []

        pairs = self._sample_pairs(hypotheses, proximity, num_matches)
        matches: List[TournamentMatch] = []
        by_id = {h.id: h for h in hypotheses}

        for a_id, b_id in pairs:
            a = by_id[a_id]
            b = by_id[b_id]
            debate_depth = self._debate_depth(hypotheses, a, b)

            winner, rationale, confidence, vote_breakdown = self._judge_match(a, b, debate_depth)
            winner_id = a.id if winner == "A" else b.id

            delta_a, delta_b = self._elo_update(a.elo_score, b.elo_score, 1.0 if winner_id == a.id else 0.0)
            a.elo_score += delta_a
            b.elo_score += delta_b

            matches.append(
                TournamentMatch(
                    hypothesis_a=a.id,
                    hypothesis_b=b.id,
                    debate_depth=debate_depth,
                    rationale=rationale,
                    winner=winner_id,
                    judge_confidence=confidence,
                    vote_breakdown=vote_breakdown,
                    elo_delta_a=delta_a,
                    elo_delta_b=delta_b,
                )
            )

        return matches

    def _sample_pairs(self, hypotheses: List[Hypothesis], proximity: ProximityResult, num_matches: int) -> List[Tuple[str, str]]:
        ids = [h.id for h in hypotheses]
        chosen: List[Tuple[str, str]] = []
        seen = set()
        if len(ids) < 2:
            return chosen

        ordered = sorted(hypotheses, key=lambda h: h.elo_score, reverse=True)
        rank_weight = {h.id: (len(ordered) - idx) / max(1, len(ordered)) for idx, h in enumerate(ordered)}
        newest_iter = max((h.created_iteration for h in hypotheses), default=0)
        anchor_weights = []
        for h in hypotheses:
            recency_weight = 1.0 / (1.0 + max(0, newest_iter - h.created_iteration))
            # Prioritize top-ranked and newer ideas, aligned with paper behavior.
            anchor_weights.append(0.65 * rank_weight[h.id] + 0.35 * recency_weight + 0.05)

        guard = 0
        while len(chosen) < num_matches and guard < 10000:
            guard += 1
            h = random.choices(hypotheses, weights=anchor_weights, k=1)[0]
            nn = proximity.nearest_neighbors.get(h.id, [])
            if nn:
                candidates = [nid for nid, _ in nn if nid != h.id]
                if candidates:
                    nn_weights = []
                    for nid, sim in nn:
                        if nid == h.id:
                            continue
                        nn_weights.append(max(0.01, float(sim) + 0.25 * rank_weight.get(nid, 0.0)))
                    other_id = random.choices(candidates, weights=nn_weights[: len(candidates)], k=1)[0]
                else:
                    other_id = random.choice([x for x in ids if x != h.id])
            else:
                other_id = random.choice([x for x in ids if x != h.id])

            a, b = sorted((h.id, other_id))
            if a == b or (a, b) in seen:
                continue
            seen.add((a, b))
            chosen.append((a, b))

        return chosen

    @staticmethod
    def _debate_depth(hypotheses: List[Hypothesis], a: Hypothesis, b: Hypothesis) -> str:
        ordered = sorted(hypotheses, key=lambda h: h.elo_score, reverse=True)
        top_cutoff = max(2 if len(ordered) >= 2 else 1, math.ceil(0.25 * len(ordered)))
        top_ids = {h.id for h in ordered[:top_cutoff]}
        return "multi-turn" if a.id in top_ids and b.id in top_ids else "single-turn"

    def _judge_match(self, a: Hypothesis, b: Hypothesis, debate_depth: str) -> Tuple[str, str, float, dict]:
        rounds = 3 if debate_depth == "multi-turn" else 1
        votes = Counter()
        rationales: List[str] = []

        for round_idx in range(rounds):
            judgment = self.llm.judge_pair(
                hypothesis_a=(
                    f"Round {round_idx + 1}/{rounds}\n"
                    f"{a.title}\n{a.description}\n{a.proposal}\n"
                    f"Scores: novelty={a.novelty_score:.2f}, testability={a.testability_score:.2f}, feasibility={a.feasibility_score:.2f}"
                ),
                hypothesis_b=(
                    f"Round {round_idx + 1}/{rounds}\n"
                    f"{b.title}\n{b.description}\n{b.proposal}\n"
                    f"Scores: novelty={b.novelty_score:.2f}, testability={b.testability_score:.2f}, feasibility={b.feasibility_score:.2f}"
                ),
                debate_depth=debate_depth,
            )
            winner = str(judgment.get("winner", "A")).strip().upper()
            winner = "A" if winner not in {"A", "B"} else winner
            votes[winner] += 1
            rationale = str(judgment.get("rationale", "")).strip()
            if rationale:
                rationales.append(rationale)

        winner = "A" if votes["A"] >= votes["B"] else "B"
        confidence = votes[winner] / max(1, rounds)
        rationale = " | ".join(rationales[:3])
        breakdown = {"A": float(votes["A"]) / max(1, rounds), "B": float(votes["B"]) / max(1, rounds)}
        return winner, rationale, confidence, breakdown

    def _elo_update(self, rating_a: float, rating_b: float, score_a: float) -> Tuple[float, float]:
        expect_a = 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))
        expect_b = 1.0 - expect_a
        score_b = 1.0 - score_a

        new_a = rating_a + self.k_factor * (score_a - expect_a)
        new_b = rating_b + self.k_factor * (score_b - expect_b)
        return new_a - rating_a, new_b - rating_b
