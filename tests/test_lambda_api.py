import requests
import pytest

from co_scientist.infra.lambda_api import LambdaAPIClient, LambdaAPIError


class DummyResponse:
    def __init__(self, status_code: int, payload: dict, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text or str(payload)

    def json(self):
        return self._payload


def test_list_instances_retries_on_transient_errors(monkeypatch):
    calls = {"count": 0}

    def fake_request(*args, **kwargs):
        _ = (args, kwargs)
        calls["count"] += 1
        if calls["count"] == 1:
            raise requests.ConnectionError("temporary network issue")
        if calls["count"] == 2:
            return DummyResponse(503, {}, "service unavailable")
        return DummyResponse(200, {"data": {"instances": [{"id": "i-1"}]}})

    monkeypatch.setattr("co_scientist.infra.lambda_api.requests.request", fake_request)

    client = LambdaAPIClient("api-key", "https://example.com", max_retries=4, retry_backoff_sec=0.0)
    data = client.list_instances()

    assert data["instances"][0]["id"] == "i-1"
    assert calls["count"] == 3


def test_launch_instance_raises_on_empty_instance_ids(monkeypatch):
    def fake_request(*args, **kwargs):
        _ = (args, kwargs)
        return DummyResponse(200, {"data": {"instance_ids": []}})

    monkeypatch.setattr("co_scientist.infra.lambda_api.requests.request", fake_request)

    client = LambdaAPIClient("api-key", "https://example.com", max_retries=1, retry_backoff_sec=0.0)

    try:
        client.launch_instance("gpu_1x", None, ["key-1"])
    except LambdaAPIError as exc:
        assert "no instance_ids" in str(exc)
    else:
        raise AssertionError("Expected LambdaAPIError")


def test_safe_terminate_returns_false_on_error(monkeypatch):
    def fake_request(*args, **kwargs):
        _ = (args, kwargs)
        return DummyResponse(500, {}, "internal error")

    monkeypatch.setattr("co_scientist.infra.lambda_api.requests.request", fake_request)
    client = LambdaAPIClient(
        "api-key",
        "https://example.com",
        max_retries=1,
        retry_backoff_sec=0.0,
        allow_termination=True,
    )

    assert client.safe_terminate_instance("i-123") is False


def test_terminate_instance_is_disabled_by_policy(monkeypatch):
    calls = {"count": 0}

    def fake_request(*args, **kwargs):
        _ = (args, kwargs)
        calls["count"] += 1
        return DummyResponse(200, {"data": {}})

    monkeypatch.setattr("co_scientist.infra.lambda_api.requests.request", fake_request)
    client = LambdaAPIClient("api-key", "https://example.com", max_retries=1, retry_backoff_sec=0.0)

    with pytest.raises(LambdaAPIError):
        client.terminate_instance("i-123")

    assert calls["count"] == 0


def test_terminate_all_instances_is_disabled_by_policy(monkeypatch):
    calls = {"count": 0}

    def fake_request(*args, **kwargs):
        _ = (args, kwargs)
        calls["count"] += 1
        return DummyResponse(200, {"data": {}})

    monkeypatch.setattr("co_scientist.infra.lambda_api.requests.request", fake_request)
    client = LambdaAPIClient("api-key", "https://example.com", max_retries=1, retry_backoff_sec=0.0)

    with pytest.raises(LambdaAPIError):
        client.terminate_all_instances()

    assert calls["count"] == 0
