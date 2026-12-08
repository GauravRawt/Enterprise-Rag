"""Pytest configuration and shared fixtures for CodeSense Enterprise v3.0."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import pytest
from fastapi.testclient import TestClient

# Ensure `codesense/backend` is importable regardless of working directory
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings
from app.main import create_app


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        environment="testing",
        database_url="sqlite:///:memory:",
        auto_sqlite_fallback=True,
        vector_backend="pgvector",
        graph_backend="networkx",
        jwt_secret_key="test-super-secret-jwt-key-minimum-32-bytes-long",
        jwt_access_token_expire_minutes=30,
        seed_demo_data=True,
        rate_limit_enabled=True,
        rate_limit_requests=100,
        rate_limit_window_seconds=60,
        storage_root=str(tmp_path / "storage"),
        log_level="WARNING",
    )


@pytest.fixture()
def client(test_settings: Settings):
    app = create_app(settings=test_settings)
    with TestClient(app) as tc:
        yield tc


def auth_headers(token: str, tenant_id: str | None = None) -> Dict[str, str]:
    headers = {"Authorization": f"Bearer {token}"}
    if tenant_id:
        headers["X-Tenant-ID"] = tenant_id
    return headers


def login_as(client: TestClient, email: str, password: str) -> Dict:
    resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    return resp.json()
