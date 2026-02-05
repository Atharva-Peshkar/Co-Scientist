from pathlib import Path

from co_scientist.models import ResearchState
from co_scientist.orchestration.state_store import StateStore


def test_state_store_roundtrip(tmp_path: Path):
    store = StateStore(tmp_path)
    state = ResearchState(goal="test")
    store.save("abc", state)
    loaded = store.load("abc")
    assert loaded.goal == "test"
