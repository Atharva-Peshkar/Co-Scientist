from co_scientist.agents.proximity import ProximityAgent
from co_scientist.agents.ranking import RankingAgent
from co_scientist.models import Hypothesis


class DummyLLM:
    def judge_pair(self, hypothesis_a: str, hypothesis_b: str, debate_depth: str):
        _ = (hypothesis_a, hypothesis_b, debate_depth)
        return {"winner": "A", "rationale": "A is better"}


def test_elo_increases_for_winner():
    h1 = Hypothesis(title="H1", description="A", rationale="R", proposal="P")
    h2 = Hypothesis(title="H2", description="B", rationale="R", proposal="P")

    prox = ProximityAgent().run([h1, h2])
    ranker = RankingAgent(llm=DummyLLM(), k_factor=32)

    matches = ranker.run_tournament([h1, h2], prox, num_matches=1)

    assert len(matches) == 1
    assert h1.elo_score > 1200
    assert h2.elo_score < 1200
