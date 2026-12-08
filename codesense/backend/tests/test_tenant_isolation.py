"""Strict multi-tenant isolation tests across API, DB repositories, audit logs, and pgvector store."""

from __future__ import annotations

import numpy as np

from app.db.models import SourceType
from app.plugins.vector_db.pgvector_store import PgVectorStore
from tests.conftest import auth_headers


def _register_tenant_admin(client, email: str, slug: str, name: str):
    resp = client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": "password123",
            "full_name": f"{name} Admin",
            "tenant_slug": slug,
            "tenant_name": name,
        },
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_cross_tenant_header_spoofing_blocked_and_audited(client):
    tenant_a = _register_tenant_admin(client, "admin@alpha.io", "alpha", "Alpha Inc")
    tenant_b = _register_tenant_admin(client, "admin@beta.io", "beta", "Beta LLC")

    # Tenant A attempting to spoof Tenant B's X-Tenant-ID must be rejected with 403
    spoof_resp = client.get(
        "/api/v1/tenants/me",
        headers=auth_headers(tenant_a["access_token"], tenant_id=tenant_b["tenant"]["id"]),
    )
    assert spoof_resp.status_code == 403
    assert "Cross-tenant access denied" in spoof_resp.json()["detail"]

    # Matching X-Tenant-ID succeeds
    ok_resp = client.get(
        "/api/v1/tenants/me",
        headers=auth_headers(tenant_a["access_token"], tenant_id=tenant_a["tenant"]["id"]),
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["id"] == tenant_a["tenant"]["id"]

    # Verify security violation was logged inside Tenant A's audit trail
    audit = client.get(
        "/api/v1/admin/audit-logs?action=tenant.isolation_violation",
        headers=auth_headers(tenant_a["access_token"]),
    )
    assert audit.status_code == 200
    assert audit.json()["total"] == 1
    assert audit.json()["logs"][0]["details"]["attempted_tenant_id"] == tenant_b["tenant"]["id"]


def test_tenant_admin_cannot_read_or_modify_other_tenant_users_or_audit_logs(client):
    tenant_a = _register_tenant_admin(client, "lead@alpha.io", "alpha-org", "Alpha Org")
    tenant_b = _register_tenant_admin(client, "lead@beta.io", "beta-org", "Beta Org")

    # Tenant A user listing must NEVER contain Tenant B users
    users_a = client.get(
        "/api/v1/tenants/users",
        headers=auth_headers(tenant_a["access_token"]),
    )
    assert users_a.status_code == 200
    emails_a = [u["email"] for u in users_a.json()["users"]]
    assert "lead@alpha.io" in emails_a
    assert "lead@beta.io" not in emails_a

    # Tenant A admin attempting to change Tenant B admin's role gets 404
    patch_resp = client.patch(
        f"/api/v1/tenants/users/{tenant_b['user']['id']}/role",
        json={"role": "viewer"},
        headers=auth_headers(tenant_a["access_token"]),
    )
    assert patch_resp.status_code == 404

    # Tenant B's audit logs must contain zero events from Tenant A
    logs_b = client.get(
        "/api/v1/admin/audit-logs",
        headers=auth_headers(tenant_b["access_token"]),
    )
    assert logs_b.status_code == 200
    for entry in logs_b.json()["logs"]:
        assert entry["tenant_id"] == tenant_b["tenant"]["id"]


def test_pgvector_store_strict_tenant_vector_isolation(client):
    container = client.app.state.container
    t_a = _register_tenant_admin(client, "vec@alpha.io", "vec-alpha", "Vec Alpha")["tenant"]
    t_b = _register_tenant_admin(client, "vec@beta.io", "vec-beta", "Vec Beta")["tenant"]

    src_a = container.source_repo.create(t_a["id"], "alpha-repo", SourceType.GITHUB_REPO, "https://github.com/a/r")
    src_b = container.source_repo.create(t_b["id"], "beta-repo", SourceType.GITHUB_REPO, "https://github.com/b/r")

    with container.db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO documents (id, tenant_id, source_id, path, content_hash, language, char_count, chunk_count, metadata, updated_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            ("doc_a", t_a["id"], src_a.id, "secret_a.py", "h1", "python", 50, 1, "{}", "2026-01-01T00:00:00+00:00"),
        )
        conn.execute(
            """
            INSERT INTO documents (id, tenant_id, source_id, path, content_hash, language, char_count, chunk_count, metadata, updated_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            ("doc_b", t_b["id"], src_b.id, "secret_b.py", "h2", "python", 50, 1, "{}", "2026-01-01T00:00:00+00:00"),
        )

    # Vectors must match the configured column width: PostgreSQL enforces vector(EMBEDDING_DIM)
    dim = container.settings.embedding_dim
    unit = np.zeros((1, dim), dtype=np.float32)
    unit[0, 0] = 1.0
    constant_embed = lambda texts: np.tile(unit, (len(texts), 1))
    store = PgVectorStore(db=container.db, embedding_dim=dim, embed_fn=constant_embed)

    store.upsert_chunks(
        t_a["id"],
        src_a.id,
        "doc_a",
        [{"id": "chk_a", "file_path": "secret_a.py", "content": "ALPHA_ONLY_SECRET"}],
    )
    store.upsert_chunks(
        t_b["id"],
        src_b.id,
        "doc_b",
        [{"id": "chk_b", "file_path": "secret_b.py", "content": "BETA_ONLY_SECRET"}],
    )

    # Identical query embedding must ONLY return each tenant's own vectors
    res_a = store.search(tenant_id=t_a["id"], query="secret", top_k=10)
    res_b = store.search(tenant_id=t_b["id"], query="secret", top_k=10)

    assert [c["id"] for c, _ in res_a] == ["chk_a"]
    assert [c["id"] for c, _ in res_b] == ["chk_b"]

    # Deleting source_a under tenant_b must delete 0 rows
    assert store.delete_by_source(tenant_id=t_b["id"], source_id=src_a.id) == 0
    assert len(store.search(tenant_id=t_a["id"], query="secret", top_k=10)) == 1
