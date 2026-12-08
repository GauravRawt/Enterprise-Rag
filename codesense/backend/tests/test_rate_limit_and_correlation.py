"""Tests for Correlation ID propagation and Sliding-Window Rate Limiter."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.api.middleware.rate_limit import SlidingWindowRateLimiter
from app.config import Settings
from app.main import create_app
from tests.conftest import auth_headers, login_as


def test_correlation_id_generated_and_propagated(client):
    # Generated automatically if omitted
    r1 = client.get("/health")
    assert r1.status_code == 200
    assert "X-Correlation-ID" in r1.headers
    assert len(r1.headers["X-Correlation-ID"]) >= 16

    # Propagated verbatim when provided by caller
    custom_cid = "req-trace-12345-xyz"
    r2 = client.get("/health", headers={"X-Correlation-ID": custom_cid})
    assert r2.status_code == 200
    assert r2.headers["X-Correlation-ID"] == custom_cid


def test_sliding_window_limiter_unit_expiry():
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=10)

    allowed1, rem1, retry1 = limiter.check("key1", now=100.0)
    assert (allowed1, rem1, retry1) == (True, 1, 0)

    allowed2, rem2, retry2 = limiter.check("key1", now=102.0)
    assert (allowed2, rem2, retry2) == (True, 0, 0)

    allowed3, rem3, retry3 = limiter.check("key1", now=105.0)
    assert allowed3 is False
    assert rem3 == 0
    assert retry3 == 5

    # Once t=110.1 passes (first request expired), next request is allowed
    allowed4, rem4, retry4 = limiter.check("key1", now=110.1)
    assert (allowed4, rem4, retry4) == (True, 0, 0)


def test_rate_limit_middleware_returns_429_with_retry_after(tmp_path: Path):
    settings = Settings(
        environment="testing",
        database_url="sqlite:///:memory:",
        rate_limit_enabled=True,
        rate_limit_requests=3,
        rate_limit_window_seconds=60,
        seed_demo_data=True,
        storage_root=str(tmp_path / "storage"),
        log_level="WARNING",
    )
    app = create_app(settings=settings)
    with TestClient(app) as tc:
        # Health is exempt from rate limits
        for _ in range(5):
            assert tc.get("/health").status_code == 200

        admin = login_as(tc, "admin@codesense.dev", "admin123")
        dev = login_as(tc, "dev@codesense.dev", "dev12345")

        # Admin gets 3 requests allowed under their own authenticated bucket
        for expected_rem in (2, 1, 0):
            resp = tc.get("/api/v1/auth/me", headers=auth_headers(admin["access_token"]))
            assert resp.status_code == 200
            assert resp.headers["X-RateLimit-Limit"] == "3"
            assert resp.headers["X-RateLimit-Remaining"] == str(expected_rem)

        # 4th request is throttled with 429 + Retry-After + X-Correlation-ID
        blocked = tc.get("/api/v1/auth/me", headers=auth_headers(admin["access_token"]))
        assert blocked.status_code == 429
        assert int(blocked.headers["Retry-After"]) >= 1
        assert blocked.headers["X-RateLimit-Remaining"] == "0"
        assert "X-Correlation-ID" in blocked.headers

        # Separate user (developer) still has an independent quota bucket
        dev_resp = tc.get("/api/v1/auth/me", headers=auth_headers(dev["access_token"]))
        assert dev_resp.status_code == 200
