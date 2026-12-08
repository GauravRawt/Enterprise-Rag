"""Tests for /health, PostgreSQL+pgvector DDL, PgVectorStore, and PluginRegistry."""

from __future__ import annotations

import numpy as np
import pytest

from app.db.models import SourceType
from app.db.schema import get_postgres_schema_statements
from app.plugins.registry import PluginNotFoundError, PluginRegistry
from app.plugins.vector_db.pgvector_store import PgVectorStore


def test_root_and_health_endpoint(client):
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    root_data = root_resp.json()
    assert root_data["version"] == "3.0.0"
    assert root_data["vector_backend"] == "pgvector"

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert health["status"] == "healthy"
    assert health["database"]["status"] == "healthy"
    assert health["vector_store"]["backend"] == "pgvector"
    assert health["plugins"]["vector_store"]["active"] == "pgvector"


def test_postgres_pgvector_schema_contains_extension_and_hnsw_indexes():
    stmts = "\n".join(get_postgres_schema_statements(embedding_dim=384))
    assert "CREATE EXTENSION IF NOT EXISTS vector;" in stmts
    assert "embedding vector(384)" in stmts
    assert "query_embedding vector(384)" in stmts
    assert "USING hnsw (embedding vector_cosine_ops)" in stmts
    assert "USING hnsw (query_embedding vector_cosine_ops)" in stmts
    for table in [
        "tenants",
        "users",
        "data_sources",
        "documents",
        "document_chunks",
        "ingestion_jobs",
        "chat_sessions",
        "chat_messages",
        "long_term_memories",
        "semantic_cache",
        "audit_logs",
        "query_metrics",
    ]:
        assert f"CREATE TABLE IF NOT EXISTS {table}" in stmts


def test_plugin_registry_swapping_and_errors():
    registry = PluginRegistry()

    class DummyA:
        def health_check(self):
            return {"name": "a"}

    class DummyB:
        def health_check(self):
            return {"name": "b"}

    registry.register("vector_store", "pgvector", DummyA(), set_active=True)
    registry.register("vector_store", "qdrant", lambda: DummyB())

    assert registry.get("vector_store").health_check() == {"name": "a"}
    registry.set_active("vector_store", "qdrant")
    assert registry.get("vector_store").health_check() == {"name": "b"}

    with pytest.raises(PluginNotFoundError):
        registry.set_active("vector_store", "unknown_store")

    with pytest.raises(ValueError):
        registry.register("invalid_category", "foo", DummyA())


def test_pgvector_store_upsert_search_and_delete(client):
    container = client.app.state.container
    tenant = container.tenant_repo.get_by_slug("default")
    source = container.source_repo.create(
        tenant_id=tenant.id,
        name="demo-repo",
        source_type=SourceType.GITHUB_REPO,
        uri="https://github.com/example/demo-repo",
    )

    # Seed document parent row (foreign key)
    with container.db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO documents (id, tenant_id, source_id, path, content_hash, language, char_count, chunk_count, metadata, updated_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            ("doc_1", tenant.id, source.id, "app/auth.py", "sha256_abc", "python", 120, 2, "{}", "2026-01-01T00:00:00+00:00"),
        )

    def deterministic_embed(texts):
        vectors = []
        for t in texts:
            if "jwt" in t.lower() or "auth" in t.lower():
                vectors.append([1.0, 0.0, 0.0, 0.0])
            else:
                vectors.append([0.0, 1.0, 0.0, 0.0])
        # Pad to the configured column width: PostgreSQL enforces vector(EMBEDDING_DIM)
        dim = container.settings.embedding_dim
        return np.pad(np.asarray(vectors, dtype=np.float32), ((0, 0), (0, dim - 4)))

    store = PgVectorStore(db=container.db, embedding_dim=container.settings.embedding_dim, embed_fn=deterministic_embed)
    inserted = store.upsert_chunks(
        tenant_id=tenant.id,
        source_id=source.id,
        document_id="doc_1",
        chunks=[
            {
                "id": "chk_auth",
                "file_path": "app/auth.py",
                "start_line": 1,
                "end_line": 20,
                "content": "def verify_jwt_token(): pass",
                "contextualized_content": "JWT authentication verification logic",
            },
            {
                "id": "chk_math",
                "file_path": "app/math.py",
                "start_line": 1,
                "end_line": 10,
                "content": "def add(a, b): return a + b",
                "contextualized_content": "Arithmetic addition helper",
            },
        ],
    )
    assert inserted == 2

    results = store.search(tenant_id=tenant.id, query="How does JWT auth work?", source_id=source.id, top_k=2)
    assert len(results) == 2
    assert results[0][0]["id"] == "chk_auth"
    assert results[0][1] > results[1][1]

    deleted = store.delete_by_document(tenant_id=tenant.id, document_id="doc_1")
    assert deleted == 2
    assert store.search(tenant_id=tenant.id, query="JWT", source_id=source.id, top_k=2) == []
