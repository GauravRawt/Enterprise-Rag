"""Tests for JWT authentication, registration, login, and RBAC enforcement."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import jwt

from tests.conftest import auth_headers, login_as


def test_demo_admin_login_and_me(client):
    data = login_as(client, "admin@codesense.dev", "admin123")
    assert data["token_type"] == "bearer"
    assert data["user"]["role"] == "admin"
    assert data["tenant"]["slug"] == "default"

    me = client.get("/api/v1/auth/me", headers=auth_headers(data["access_token"]))
    assert me.status_code == 200
    assert me.json()["email"] == "admin@codesense.dev"


def test_register_new_workspace_and_duplicate_email(client):
    resp = client.post(
        "/api/v1/auth/register",
        json={
            "email": "founder@acme.io",
            "password": "strongpassword",
            "full_name": "Acme Founder",
            "tenant_slug": "acme-corp",
            "tenant_name": "Acme Corp",
        },
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["user"]["role"] == "admin"
    assert body["tenant"]["slug"] == "acme-corp"

    # Duplicate email must return 409 Conflict
    dup = client.post(
        "/api/v1/auth/register",
        json={
            "email": "founder@acme.io",
            "password": "strongpassword",
            "full_name": "Duplicate User",
            "tenant_slug": "acme-corp",
        },
    )
    assert dup.status_code == 409


def test_invalid_login_and_audit_log_entry(client):
    resp = client.post(
        "/api/v1/auth/login",
        json={"email": "admin@codesense.dev", "password": "wrong-password"},
    )
    assert resp.status_code == 401

    admin = login_as(client, "admin@codesense.dev", "admin123")
    logs = client.get(
        "/api/v1/admin/audit-logs?action=auth.login_failed",
        headers=auth_headers(admin["access_token"]),
    )
    assert logs.status_code == 200
    assert logs.json()["total"] >= 1
    assert logs.json()["logs"][0]["status"] == "failure"


def test_missing_tampered_and_expired_jwt_rejected(client):
    # Missing token
    assert client.get("/api/v1/auth/me").status_code == 401

    # Tampered token
    assert (
        client.get("/api/v1/auth/me", headers=auth_headers("invalid.jwt.token")).status_code
        == 401
    )

    # Expired token
    settings = client.app.state.container.settings
    expired_token = jwt.encode(
        {
            "sub": "usr_fake",
            "tenant_id": "ten_default",
            "email": "admin@codesense.dev",
            "role": "admin",
            "exp": int((datetime.now(timezone.utc) - timedelta(minutes=5)).timestamp()),
        },
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )
    assert client.get("/api/v1/auth/me", headers=auth_headers(expired_token)).status_code == 401


def test_rbac_role_boundaries_for_viewer_developer_and_admin(client):
    viewer = login_as(client, "viewer@codesense.dev", "viewer123")
    developer = login_as(client, "dev@codesense.dev", "dev12345")
    admin = login_as(client, "admin@codesense.dev", "admin123")

    # Viewer can read /tenants/me, but is denied developer & admin routes
    assert client.get("/api/v1/tenants/me", headers=auth_headers(viewer["access_token"])).status_code == 200
    assert client.get("/api/v1/admin/developer-check", headers=auth_headers(viewer["access_token"])).status_code == 403
    assert client.get("/api/v1/admin/audit-logs", headers=auth_headers(viewer["access_token"])).status_code == 403
    assert client.get("/api/v1/tenants/users", headers=auth_headers(viewer["access_token"])).status_code == 403

    # Developer can access developer route, but is denied admin routes
    assert client.get("/api/v1/admin/developer-check", headers=auth_headers(developer["access_token"])).status_code == 200
    assert client.get("/api/v1/admin/audit-logs", headers=auth_headers(developer["access_token"])).status_code == 403
    assert client.post(
        "/api/v1/tenants",
        json={"name": "Unauthorized Tenant"},
        headers=auth_headers(developer["access_token"]),
    ).status_code == 403

    # Admin can access all routes and see rbac.denied audit logs
    assert client.get("/api/v1/admin/developer-check", headers=auth_headers(admin["access_token"])).status_code == 200
    assert client.get("/api/v1/admin/plugins", headers=auth_headers(admin["access_token"])).status_code == 200
    audit_resp = client.get(
        "/api/v1/admin/audit-logs?action=rbac.denied",
        headers=auth_headers(admin["access_token"]),
    )
    assert audit_resp.status_code == 200
    assert audit_resp.json()["total"] >= 3
