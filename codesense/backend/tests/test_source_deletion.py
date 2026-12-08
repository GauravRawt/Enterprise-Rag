"""Cascading source deletion across PostgreSQL/pgvector, BM25, knowledge graph, semantic cache, and files."""

from __future__ import annotations

from app.db.models import SourceType
from tests.conftest import auth_headers, ingest_repo, seed_semantic_cache


def _table_count(container, table: str, source_id: str) -> int:
    with container.db.connection() as conn:
        return conn.fetchone(f"SELECT COUNT(*) AS n FROM {table} WHERE source_id = %s", (source_id,))["n"]


def test_admin_delete_cascades_everywhere(client, tokens, sample_repo, test_settings):
    container = client.app.state.container
    accepted = ingest_repo(client, tokens["developer"], sample_repo.url)
    source_id = accepted["source_id"]
    tenant_id = container.tenant_repo.get_by_slug("default").id
    seed_semantic_cache(container, tenant_id, source_id, "sc_1")
    keyword = container.plugins.get("keyword_search")
    assert keyword.search(tenant_id, source_id, "format_name")  # warms the BM25 cache
    repo_dir = test_settings.get_tenant_storage_dir(tenant_id) / "repos" / source_id
    assert repo_dir.exists()
    for table in ("documents", "document_chunks", "graph_nodes", "graph_edges"):
        assert _table_count(container, table, source_id) > 0

    # Developers cannot delete; admins can
    denied = client.delete(f"/api/v1/sources/{source_id}", headers=auth_headers(tokens["developer"]))
    assert denied.status_code == 403
    resp = client.delete(f"/api/v1/sources/{source_id}", headers=auth_headers(tokens["admin"]))
    assert resp.status_code == 200, resp.text
    deleted = resp.json()["deleted"]
    assert deleted["documents"] > 0 and deleted["chunks"] > 0 and deleted["graph_nodes"] > 0
    assert deleted["semantic_cache_entries"] == 1

    for table in ("documents", "document_chunks", "graph_nodes", "graph_edges", "semantic_cache"):
        assert _table_count(container, table, source_id) == 0, table
    assert (tenant_id, source_id) not in keyword.cached_sources()
    assert keyword.search(tenant_id, source_id, "format_name") == []
    assert container.plugins.get("vector_store").search(tenant_id, "format name", source_id=source_id) == []
    assert container.plugins.get("graph_store").get_stats(tenant_id, source_id)["nodes"] == 0
    assert not repo_dir.exists()
    assert client.get(f"/api/v1/sources/{source_id}", headers=auth_headers(tokens["admin"])).status_code == 404
    assert client.get(f"/api/v1/graph/{source_id}", headers=auth_headers(tokens["admin"])).status_code == 404

    audit = client.get("/api/v1/admin/audit-logs?action=source.deleted", headers=auth_headers(tokens["admin"])).json()
    assert audit["total"] == 1 and audit["logs"][0]["resource_id"] == source_id

    # Deleted source can be re-ingested from scratch
    again = ingest_repo(client, tokens["developer"], sample_repo.url)
    assert again["created_source"] is True and again["source_id"] != source_id


def test_delete_is_tenant_scoped_and_blocked_while_job_active(client, tokens, sample_repo):
    container = client.app.state.container
    accepted = ingest_repo(client, tokens["developer"], sample_repo.url)
    rival = client.post(
        "/api/v1/auth/register",
        json={"email": "boss@other.io", "password": "password123", "full_name": "Other Admin",
              "tenant_slug": "other-co", "tenant_name": "Other Co"},
    ).json()["access_token"]
    assert client.delete(f"/api/v1/sources/{accepted['source_id']}", headers=auth_headers(rival)).status_code == 404

    tenant_id = container.tenant_repo.get_by_slug("default").id
    active = container.job_repo.create(tenant_id, accepted["source_id"], SourceType.GITHUB_REPO, "x", {}, None)
    resp = client.delete(f"/api/v1/sources/{accepted['source_id']}", headers=auth_headers(tokens["admin"]))
    assert resp.status_code == 409
    assert resp.json()["detail"]["active_job_id"] == active.id
    assert container.source_repo.get_by_id(tenant_id, accepted["source_id"]).status != "deleting"


def test_deleting_upload_source_removes_uploaded_files(client, tokens, test_settings):
    resp = client.post(
        "/api/v1/ingest/upload",
        files=[("files", ("notes.md", b"# Notes\nhello", "text/markdown"))],
        headers=auth_headers(tokens["developer"]),
    )
    source_id = resp.json()["source_id"]
    tenant_id = client.app.state.container.tenant_repo.get_by_slug("default").id
    upload_dir = test_settings.get_tenant_storage_dir(tenant_id) / "uploads" / source_id
    assert (upload_dir / "notes.md").exists()
    assert client.delete(f"/api/v1/sources/{source_id}", headers=auth_headers(tokens["admin"])).status_code == 200
    assert not upload_dir.exists()
