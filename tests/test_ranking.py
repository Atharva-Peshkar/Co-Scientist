from co_scientist.agents.proximity import ProximityAgent
from co_scientist.agents.ranking import RankingAgent
from co_scientist.models import Hypothesis


class DummyLLM:
    def __init__(self) -> None:
        self.calls = 0

    def judge_pair(self, hypothesis_a: str, hypothesis_b: str, debate_depth: str):
        _ = (hypothesis_a, hypothesis_b, debate_depth)
        self.calls += 1
        return {"winner": "A", "rationale": "A is better"}


def test_elo_increases_for_winner():
    h1 = Hypothesis(title="H1", description="A", rationale="R", proposal="P", novelty_score=0.6, testability_score=0.6)
    h2 = Hypothesis(title="H2", description="B", rationale="R", proposal="P", novelty_score=0.5, testability_score=0.5)

    prox = ProximityAgent().run([h1, h2])
    llm = DummyLLM()
    ranker = RankingAgent(llm=llm, k_factor=32)

    matches = ranker.run_tournament([h1, h2], prox, num_matches=1)

    assert len(matches) == 1
    winner_id = matches[0].winner
    if winner_id == h1.id:
        assert h1.elo_score > 1200
        assert h2.elo_score < 1200
    else:
        assert h2.elo_score > 1200
        assert h1.elo_score < 1200
    assert 0.0 <= matches[0].judge_confidence <= 1.0
    assert llm.calls >= 1


def test_top_pair_uses_multi_turn_debate():
    h1 = Hypothesis(title="H1", description="A", rationale="R", proposal="P", elo_score=1320)
    h2 = Hypothesis(title="H2", description="B", rationale="R", proposal="P", elo_score=1310)
    h3 = Hypothesis(title="H3", description="C", rationale="R", proposal="P", elo_score=1100)
    h4 = Hypothesis(title="H4", description="D", rationale="R", proposal="P", elo_score=1080)

    assert RankingAgent._debate_depth([h1, h2, h3, h4], h1, h2) == "multi-turn"
    assert RankingAgent._debate_depth([h1, h2, h3, h4], h3, h4) == "single-turn"
