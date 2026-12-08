"""Phase 3 tests: SemanticCache hit/miss, tenant isolation, re-ingest invalidation, delete, and TTL."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from tests.conftest import FakeLLM, auth_headers, ingest_repo, parse_sse_events


def test_semantic_cache_hit_skips_llm_and_dissimilar_misses(client, tokens, sample_repo):
    ingested = ingest_repo(client, tokens["developer"], sample_repo.url)
    source_id = ingested["source_id"]
    container = client.app.state.container

    fake_llm = FakeLLM(response_text="format_name is defined in [pkg/utils.py:1-3].")
    container.plugins.register("llm_provider", "basic", fake_llm, set_active=True)

    # First query: cache miss -> calls FakeLLM once
    r1 = client.post(
        "/api/v1/query/stream",
        json={"source_id": source_id, "question": "where is format_name defined"},
        headers=auth_headers(tokens["viewer"]),
    )
    assert r1.status_code == 200
    events1 = parse_sse_events(r1.text)
    done1 = [e["data"] for e in events1 if e["event"] == "done"][-1]
    assert done1["cache_hit"] is False
    assert len(fake_llm.calls) == 1

    # Second identical query: cache hit -> FakeLLM is NOT called again!
    r2 = client.post(
        "/api/v1/query/stream",
        json={"source_id": source_id, "question": "where is format_name defined"},
        headers=auth_headers(tokens["viewer"]),
    )
    assert r2.status_code == 200
    events2 = parse_sse_events(r2.text)
    done2 = [e["data"] for e in events2 if e["event"] == "done"][-1]
    assert done2["cache_hit"] is True
    assert len(fake_llm.calls) == 1  # Still 1: LLM skipped!

    # Dissimilar query: cache miss -> calls FakeLLM a second time
    r3 = client.post(
        "/api/v1/query",
        json={"source_id": source_id, "question": "compare BaseClient and ApiClient"},
        headers=auth_headers(tokens["viewer"]),
    )
    assert r3.status_code == 200
    assert r3.json()["cache_hit"] is False
    assert len(fake_llm.calls) == 2


def test_semantic_cache_tenant_isolation_reingest_and_delete_invalidation(client, tokens, sample_repo):
    ingested_a = ingest_repo(client, tokens["developer"], sample_repo.url)
    source_a = ingested_a["source_id"]
    container = client.app.state.container

    fake_llm = FakeLLM(response_text="Answer for tenant A.")
    container.plugins.register("llm_provider", "basic", fake_llm, set_active=True)

    # Populate Tenant A's cache
    q = "explain how User.greet works"
    resp_a = client.post(
        "/api/v1/query",
        json={"source_id": source_a, "question": q},
        headers=auth_headers(tokens["developer"]),
    )
    assert resp_a.status_code == 200
    assert resp_a.json()["cache_hit"] is False
    assert container.semantic_cache_repo.count_by_source("ten_default", source_a) == 1

    # Register Tenant B and ingest the same sample_repo
    reg_b = client.post(
        "/api/v1/auth/register",
        json={
            "email": "cache@tenantb.io",
            "password": "password123",
            "full_name": "Tenant B Admin",
            "tenant_slug": "tenant-b-cache",
            "tenant_name": "Tenant B Cache",
        },
    ).json()
    token_b = reg_b["access_token"]
    tenant_b_id = reg_b["tenant"]["id"]
    source_b = ingest_repo(client, token_b, sample_repo.url)["source_id"]

    # Tenant B querying the exact same question must MISS (never hit Tenant A's cache)
    resp_b = client.post(
        "/api/v1/query",
        json={"source_id": source_b, "question": q},
        headers=auth_headers(token_b),
    )
    assert resp_b.status_code == 200
    assert resp_b.json()["cache_hit"] is False
    assert len(fake_llm.calls) == 2

    # Modify a file in sample_repo and re-ingest for Tenant A -> invalidates cache
    sample_repo.write({"pkg/utils.py": "def format_name(n):\n    return n.upper()\n"})
    sample_repo.commit("change format_name")
    ingest_repo(client, tokens["developer"], sample_repo.url)
    assert container.semantic_cache_repo.count_by_source("ten_default", source_a) == 0

    # Querying Tenant A again now misses
    resp_a2 = client.post(
        "/api/v1/query",
        json={"source_id": source_a, "question": q},
        headers=auth_headers(tokens["developer"]),
    )
    assert resp_a2.status_code == 200
    assert resp_a2.json()["cache_hit"] is False
    assert len(fake_llm.calls) == 3

    # Deleting source B removes Tenant B's cache entries
    assert container.semantic_cache_repo.count_by_source(tenant_b_id, source_b) == 1
    del_resp = client.delete(f"/api/v1/sources/{source_b}", headers=auth_headers(token_b))
    assert del_resp.status_code == 200
    assert container.semantic_cache_repo.count_by_source(tenant_b_id, source_b) == 0


def test_semantic_cache_respects_ttl(client, tokens, sample_repo):
    ingested = ingest_repo(client, tokens["developer"], sample_repo.url)
    source_id = ingested["source_id"]
    container = client.app.state.container

    entry_id = container.semantic_cache.store(
        "ten_default",
        source_id,
        "expired question",
        {"answer": "stale", "citations": []},
    )
    assert entry_id is not None

    # Age the entry past TTL
    old_ts = (datetime.now(timezone.utc) - timedelta(seconds=container.settings.semantic_cache_ttl_seconds + 60)).isoformat()
    with container.db.transaction() as conn:
        conn.execute("UPDATE semantic_cache SET created_at = %s WHERE id = %s", (old_ts, entry_id))

    assert container.semantic_cache.lookup("ten_default", source_id, "expired question") is None
