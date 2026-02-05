from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from co_scientist.models import Hypothesis


@dataclass
class ProximityResult:
    similarity: np.ndarray
    id_to_index: Dict[str, int]
    nearest_neighbors: Dict[str, List[Tuple[str, float]]]


class ProximityAgent:
    def run(self, hypotheses: List[Hypothesis], neighbors: int = 6) -> ProximityResult:
        if not hypotheses:
            empty = np.zeros((0, 0), dtype=float)
            return ProximityResult(similarity=empty, id_to_index={}, nearest_neighbors={})

        docs = [f"{h.title}\n{h.description}\n{h.proposal}" for h in hypotheses]
        vect = TfidfVectorizer(stop_words="english")
        matrix = vect.fit_transform(docs)
        sim = cosine_similarity(matrix)

        id_to_index = {h.id: i for i, h in enumerate(hypotheses)}
        nearest: Dict[str, List[Tuple[str, float]]] = {}
        for i, h in enumerate(hypotheses):
            ranked = np.argsort(sim[i])[::-1]
            nn: List[Tuple[str, float]] = []
            for idx in ranked:
                if idx == i:
                    continue
                nn.append((hypotheses[idx].id, float(sim[i][idx])))
                if len(nn) >= neighbors:
                    break
            nearest[h.id] = nn
        return ProximityResult(similarity=sim, id_to_index=id_to_index, nearest_neighbors=nearest)
