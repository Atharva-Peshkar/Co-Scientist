from co_scientist.agents.proximity import ProximityAgent
from co_scientist.models import Hypothesis


def test_proximity_builds_neighbors():
    hs = [
        Hypothesis(title="Vision model", description="image classification", rationale="", proposal="cnn"),
        Hypothesis(title="Vision transformer", description="image classification", rationale="", proposal="vit"),
        Hypothesis(title="Language model", description="text generation", rationale="", proposal="transformer"),
    ]
    result = ProximityAgent().run(hs)

    assert len(result.id_to_index) == 3
    for h in hs:
        assert h.id in result.nearest_neighbors
        assert len(result.nearest_neighbors[h.id]) >= 1
