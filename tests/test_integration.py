"""Integration tests for production hardening features.

Tests:
- Resilience utilities (retry, timeout, rate limiter, token tracker)
- Checkpoint / resume round-trip
- Budget enforcement
- Input validation
- Parallel reflection thread safety
- Pipeline metrics
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import pytest

from co_scientist.models import (
    Hypothesis,
    HypothesisStatus,
    ResearchState,
    ReviewBundle,
    ReviewPass,
)
from co_scientist.orchestration.state_store import StateStore
from co_scientist.utils.metrics import PipelineMetrics
from co_scientist.utils.resilience import (
    RateLimiter,
    TokenTracker,
    retry_with_backoff,
    timeout_call,
    TimeoutError_,
    get_token_tracker,
    set_token_tracker,
)
from co_scientist.utils.validation import (
    ValidationError,
    sanitize_remote_path,
    validate_constraints,
    validate_goal,
)


# ---------------------------------------------------------------------------
# Retry with backoff
# ---------------------------------------------------------------------------


class TestRetryWithBackoff:
    def test_succeeds_first_try(self):
        call_count = 0

        @retry_with_backoff(max_retries=3, base_delay=0.01)
        def always_ok():
            nonlocal call_count
            call_count += 1
            return "ok"

        assert always_ok() == "ok"
        assert call_count == 1

    def test_retries_then_succeeds(self):
        call_count = 0

        @retry_with_backoff(max_retries=3, base_delay=0.01)
        def fail_twice():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ValueError("not yet")
            return "ok"

        assert fail_twice() == "ok"
        assert call_count == 3

    def test_exhausts_retries(self):
        @retry_with_backoff(max_retries=2, base_delay=0.01)
        def always_fail():
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            always_fail()

    def test_only_retries_specified_exceptions(self):
        call_count = 0

        @retry_with_backoff(max_retries=3, base_delay=0.01, retryable_exceptions=(ValueError,))
        def wrong_error():
            nonlocal call_count
            call_count += 1
            raise TypeError("not retryable")

        with pytest.raises(TypeError):
            wrong_error()
        assert call_count == 1  # no retry


# ---------------------------------------------------------------------------
# Timeout
# ---------------------------------------------------------------------------


class TestTimeout:
    def test_completes_in_time(self):
        result = timeout_call(lambda: 42, timeout_sec=5.0)
        assert result == 42

    def test_raises_on_timeout(self):
        def slow():
            time.sleep(10)
            return "never"

        with pytest.raises(TimeoutError_):
            timeout_call(slow, timeout_sec=0.1)

    def test_propagates_exception(self):
        def boom():
            raise ValueError("kaboom")

        with pytest.raises(ValueError, match="kaboom"):
            timeout_call(boom, timeout_sec=5.0)


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------


class TestRateLimiter:
    def test_basic_acquire(self):
        limiter = RateLimiter(requests_per_second=100, burst_size=5)
        # Should acquire 5 tokens instantly (burst)
        for _ in range(5):
            limiter.acquire()

    def test_rate_enforcement(self):
        limiter = RateLimiter(requests_per_second=10, burst_size=1)
        limiter.acquire()  # consume the one burst token
        start = time.monotonic()
        limiter.acquire()  # must wait ~0.1s
        elapsed = time.monotonic() - start
        assert elapsed >= 0.05  # at least ~50ms

    def test_thread_safety(self):
        limiter = RateLimiter(requests_per_second=100, burst_size=10)
        acquired = []

        def worker():
            limiter.acquire()
            acquired.append(threading.current_thread().name)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
        assert len(acquired) == 10


# ---------------------------------------------------------------------------
# Token tracker
# ---------------------------------------------------------------------------


class TestTokenTracker:
    def test_records_usage(self):
        tracker = TokenTracker(budget_usd=100.0)
        tracker.record("claude", 1000, 500)
        tracker.record("gemini", 2000, 1000)
        summary = tracker.summary()
        assert summary["claude"]["input_tokens"] == 1000
        assert summary["claude"]["output_tokens"] == 500
        assert summary["gemini"]["input_tokens"] == 2000
        assert summary["total_cost_usd"] > 0

    def test_budget_alerts(self):
        alerts: list = []

        def on_alert(pct, cost, budget):
            alerts.append(pct)

        tracker = TokenTracker(budget_usd=0.001, budget_alert_callback=on_alert)
        # Record enough tokens to blow past 100% of a tiny budget
        tracker.record("claude", 1_000_000, 1_000_000)
        assert 50 in alerts
        assert 80 in alerts
        assert 100 in alerts

    def test_singleton_get_set(self):
        tracker = TokenTracker(budget_usd=10.0)
        set_token_tracker(tracker)
        assert get_token_tracker() is tracker
        # Cleanup
        set_token_tracker(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_validate_goal_ok(self):
        assert validate_goal("Study protein folding") == "Study protein folding"

    def test_validate_goal_empty(self):
        with pytest.raises(ValidationError, match="empty"):
            validate_goal("")

    def test_validate_goal_too_long(self):
        with pytest.raises(ValidationError, match="too long"):
            validate_goal("x" * 2001)

    def test_validate_goal_shell_metachar(self):
        with pytest.raises(ValidationError, match="metacharacter"):
            validate_goal("rm -rf /; echo pwned")

    def test_validate_constraints_ok(self):
        c = {"budget": "10k USD"}
        assert validate_constraints(c) == c

    def test_validate_constraints_too_large(self):
        with pytest.raises(ValidationError, match="too large"):
            validate_constraints({"k": "x" * 6000})

    def test_sanitize_remote_path_ok(self):
        assert sanitize_remote_path("/home/user/data") == "/home/user/data"
        assert sanitize_remote_path("~/work/exp_1") == "~/work/exp_1"

    def test_sanitize_remote_path_injection(self):
        with pytest.raises(ValidationError):
            sanitize_remote_path("/tmp/; rm -rf /")

    def test_sanitize_remote_path_traversal(self):
        with pytest.raises(ValidationError, match="\\.\\."):
            sanitize_remote_path("/tmp/../../etc/passwd")


# ---------------------------------------------------------------------------
# Checkpoint / resume
# ---------------------------------------------------------------------------


class TestCheckpointResume:
    def test_roundtrip(self, tmp_path: Path):
        store = StateStore(tmp_path)
        state = ResearchState(goal="test checkpoint", iteration=3)

        # Save checkpoint
        store.save_checkpoint("run_001", "supervisor_loop", state)

        # Load latest
        result = store.get_latest_checkpoint("run_001")
        assert result is not None
        node_name, loaded_state, extra = result
        assert node_name == "supervisor_loop"
        assert loaded_state.goal == "test checkpoint"
        assert loaded_state.iteration == 3

    def test_multiple_checkpoints(self, tmp_path: Path):
        store = StateStore(tmp_path)
        s1 = ResearchState(goal="test", iteration=1)
        s2 = ResearchState(goal="test", iteration=2)

        store.save_checkpoint("run_002", "ingest", s1)
        store.save_checkpoint("run_002", "mine_gaps", s2)

        result = store.get_latest_checkpoint("run_002")
        assert result is not None
        node_name, loaded, _ = result
        assert node_name == "mine_gaps"
        assert loaded.iteration == 2

    def test_no_checkpoint(self, tmp_path: Path):
        store = StateStore(tmp_path)
        assert store.get_latest_checkpoint("nonexistent") is None

    def test_extra_data(self, tmp_path: Path):
        store = StateStore(tmp_path)
        state = ResearchState(goal="test extra")
        store.save_checkpoint("run_003", "viz", state, extra={"fig_count": 5})

        result = store.get_latest_checkpoint("run_003")
        assert result is not None
        _, _, extra = result
        assert extra["fig_count"] == 5

    def test_node_specific_file(self, tmp_path: Path):
        store = StateStore(tmp_path)
        state = ResearchState(goal="test")
        path = store.save_checkpoint("run_004", "adaptive_execute", state)
        assert path.name == "adaptive_execute.json"
        assert path.exists()


# ---------------------------------------------------------------------------
# Pipeline metrics
# ---------------------------------------------------------------------------


class TestPipelineMetrics:
    def setup_method(self):
        PipelineMetrics.reset()

    def test_node_timing(self):
        m = PipelineMetrics.get()
        m.node_start("ingest")
        time.sleep(0.05)
        m.node_end("ingest")
        assert m._node_timings["ingest"]["duration_sec"] >= 0.04

    def test_singleton(self):
        a = PipelineMetrics.get()
        b = PipelineMetrics.get()
        assert a is b

    def test_export_json(self, tmp_path: Path):
        m = PipelineMetrics.get()
        m.node_start("test_node")
        m.node_end("test_node")
        m.record_llm_call()
        m.record_llm_call()

        path = m.export_json(tmp_path)
        assert path.exists()
        data = json.loads(path.read_text())
        assert "node_timings" in data
        assert data["llm_call_count"] == 2


# ---------------------------------------------------------------------------
# Parallel reflection thread safety (smoke test)
# ---------------------------------------------------------------------------


class TestParallelReflection:
    """Verify that concurrent reflection calls don't corrupt shared state."""

    def test_concurrent_reviews(self):
        """Simulate parallel reflection with fake agents."""
        state = ResearchState(goal="test parallel")
        hypotheses = []
        for i in range(8):
            h = Hypothesis(
                title=f"Hypothesis {i}",
                description=f"Desc {i}",
                rationale="r",
                proposal="p",
                status=HypothesisStatus.PENDING,
            )
            hypotheses.append(h)
        state.hypotheses = hypotheses

        def fake_review(h: Hypothesis) -> ReviewBundle:
            """Simulate an LLM review call with a small delay."""
            time.sleep(0.01)  # simulate LLM latency
            return ReviewBundle(
                hypothesis_id=h.id,
                initial_review=ReviewPass(verdict="accept", summary="ok"),
                full_review=ReviewPass(verdict="accept", summary="ok"),
                deep_verification=ReviewPass(verdict="accept", summary="ok"),
                observation_review=ReviewPass(verdict="accept", summary="ok"),
                simulation_review=ReviewPass(verdict="accept", summary="ok"),
                recurrent_review=ReviewPass(verdict="accept", summary="ok"),
            )

        from concurrent.futures import ThreadPoolExecutor, as_completed

        reviews: list = []
        pending = [h for h in state.hypotheses if h.status == HypothesisStatus.PENDING]

        with ThreadPoolExecutor(max_workers=4) as pool:
            future_to_h = {pool.submit(fake_review, h): h for h in pending}
            for future in as_completed(future_to_h):
                h = future_to_h[future]
                review = future.result()
                reviews.append(review)
                h.status = HypothesisStatus.REVIEWED

        assert len(reviews) == 8
        assert all(h.status == HypothesisStatus.REVIEWED for h in state.hypotheses)
        # Check no duplicates
        reviewed_ids = [r.hypothesis_id for r in reviews]
        assert len(set(reviewed_ids)) == 8
