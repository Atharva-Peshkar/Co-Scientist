from co_scientist.models import PaperSource
from co_scientist.research.ingestion import ResearchIngestionService


class DummyResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = payload
        self.status_code = 200

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return self._payload


def test_semantic_scholar_ingestion_parses_payload(monkeypatch):
    payload = {
        "data": [
            {
                "paperId": "p1",
                "title": "A Paper",
                "abstract": "Abstract",
                "authors": [{"name": "Alice"}, {"name": "Bob"}],
                "venue": "CVPR",
                "year": 2025,
                "url": "https://example.com/p1",
            },
            {
                "paperId": "p2",
                "title": "B Paper",
                "abstract": "",
                "authors": [],
                "venue": "",
                "year": None,
                "url": "",
            },
        ]
    }

    monkeypatch.setattr(
        "co_scientist.research.ingestion.requests.get",
        lambda *args, **kwargs: DummyResponse(payload),
    )

    svc = ResearchIngestionService(timeout_sec=1)
    papers = svc._from_semantic_scholar("resnet robustness", limit=2)

    assert len(papers) == 2
    assert papers[0].id == "p1"
    assert papers[0].source == PaperSource.SEMANTIC_SCHOLAR
    assert papers[0].venue == "CVPR"
    assert papers[0].published_date == "2025"
    assert papers[0].authors == ["Alice", "Bob"]
    assert papers[1].id == "p2"
    assert papers[1].source == PaperSource.SEMANTIC_SCHOLAR
