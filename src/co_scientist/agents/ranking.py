from __future__ import annotations

import math
import random
from typing import List, Tuple

from co_scientist.agents.proximity import ProximityResult
from co_scientist.llm.client import CodexClient
from co_scientist.models import Hypothesis, TournamentMatch


class RankingAgent:
    def __init__(self, llm: CodexClient, k_factor: int = 32) -> None:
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

        for a_id, b_id in pairs:
            a = next(h for h in hypotheses if h.id == a_id)
            b = next(h for h in hypotheses if h.id == b_id)
            debate_depth = self._debate_depth(hypotheses, a, b)

            judgment = self.llm.judge_pair(
                hypothesis_a=f"{a.title}\n{a.description}\n{a.proposal}",
                hypothesis_b=f"{b.title}\n{b.description}\n{b.proposal}",
                debate_depth=debate_depth,
            )
            winner = str(judgment.get("winner", "A")).upper()
            winner_id = a.id if winner == "A" else b.id

            delta_a, delta_b = self._elo_update(a.elo_score, b.elo_score, 1.0 if winner_id == a.id else 0.0)
            a.elo_score += delta_a
            b.elo_score += delta_b

            matches.append(
                TournamentMatch(
                    hypothesis_a=a.id,
                    hypothesis_b=b.id,
                    debate_depth=debate_depth,
                    rationale=str(judgment.get("rationale", "")),
                    winner=winner_id,
                    elo_delta_a=delta_a,
                    elo_delta_b=delta_b,
                )
            )

        return matches

    def _sample_pairs(self, hypotheses: List[Hypothesis], proximity: ProximityResult, num_matches: int) -> List[Tuple[str, str]]:
        ids = [h.id for h in hypotheses]
        chosen: List[Tuple[str, str]] = []
        seen = set()

        guard = 0
        while len(chosen) < num_matches and guard < 10000:
            guard += 1
            h = random.choice(hypotheses)
            nn = proximity.nearest_neighbors.get(h.id, [])
            if nn:
                other_id = nn[random.randint(0, min(len(nn) - 1, 2))][0]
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
        top_cutoff = max(1, math.ceil(0.25 * len(ordered)))
        top_ids = {h.id for h in ordered[:top_cutoff]}
        return "multi-turn" if a.id in top_ids and b.id in top_ids else "single-turn"

    def _elo_update(self, rating_a: float, rating_b: float, score_a: float) -> Tuple[float, float]:
        expect_a = 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))
        expect_b = 1.0 - expect_a
        score_b = 1.0 - score_a

        new_a = rating_a + self.k_factor * (score_a - expect_a)
        new_b = rating_b + self.k_factor * (score_b - expect_b)
        return new_a - rating_a, new_b - rating_b
