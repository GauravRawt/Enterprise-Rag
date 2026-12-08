"""Phase 3 tests: SSE contract, citation verification, query_metrics, RBAC/tenant isolation, and offline mode."""

from __future__ import annotations

from tests.conftest import FakeLLM, auth_headers, ingest_repo, parse_sse_events


def test_sse_stream_event_order_citations_metrics_and_viewer_access(client, tokens, sample_repo):
    ingested = ingest_repo(client, tokens["developer"], sample_repo.url)
    source_id = ingested["source_id"]
    container = client.app.state.container

    fake_llm = FakeLLM(response_text="The function format_name is in [pkg/utils.py:1-3] and called by helper.")
    container.plugins.register("llm_provider", "basic", fake_llm, set_active=True)

    # Viewer role is allowed to stream queries
    resp = client.post(
        "/api/v1/query/stream",
        json={"source_id": source_id, "question": "what calls format_name"},
        headers=auth_headers(tokens["viewer"]),
    )
    assert resp.status_code == 200
    events = parse_sse_events(resp.text)
    event_names = [e["event"] for e in events]

    # Strict ordered contract: intent -> plan -> retrieval -> cache -> token+ -> citations -> done
    assert event_names[0] == "intent"
    assert event_names[1] == "plan"
    assert event_names[2] == "retrieval"
    assert event_names[3] == "cache"
    assert "token" in event_names[4:-2]
    assert event_names[-2] == "citations"
    assert event_names[-1] == "done"

    done_data = events[-1]["data"]
    assert done_data["status"] == "success"
    assert done_data["intent"] == "architecture_dependency"
    assert done_data["strategy"] == "graph_first"
    assert done_data["cache_hit"] is False
    assert done_data["provider"] == "fake_llm"
    assert done_data["latency_ms"] >= 0
    assert done_data["session_id"]

    # Every citation references an actual indexed chunk/file of the source
    citations = events[-2]["data"]["citations"]
    assert len(citations) > 0
    source_chunks = container.chunk_repo.list_by_source("ten_default", source_id)
    valid_chunk_ids = {c["id"] for c in source_chunks}
    valid_files = {c["metadata"]["file_path"] for c in source_chunks}
    for cit in citations:
        assert cit["file_path"] in valid_files
        assert cit["ref"] == f"[{cit['file_path']}:{cit['start_line']}-{cit['end_line']}]"
        assert cit["chunk_ids"]
        for cid in cit["chunk_ids"]:
            assert cid in valid_chunk_ids

    # query_metrics row persisted
    metrics = container.metric_repo.list_by_tenant("ten_default")
    assert len(metrics) >= 1
    assert metrics[0].source_id == source_id
    assert metrics[0].intent == "architecture_dependency"
    assert metrics[0].strategy == "graph_first"

    # Session messages persisted with citations
    sess_detail = client.get(
        f"/api/v1/sessions/{done_data['session_id']}",
        headers=auth_headers(tokens["viewer"]),
    )
    assert sess_detail.status_code == 200
    msgs = sess_detail.json()["messages"]
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[1]["role"] == "assistant"
    assert len(msgs[1]["citations"]) == len(citations)


def test_cross_tenant_source_query_returns_404(client, tokens, sample_repo):
    source_id = ingest_repo(client, tokens["developer"], sample_repo.url)["source_id"]

    reg_other = client.post(
        "/api/v1/auth/register",
        json={
            "email": "cross@tenant.io",
            "password": "password123",
            "full_name": "Cross Tenant",
            "tenant_slug": "cross-tenant-q",
            "tenant_name": "Cross Tenant Q",
        },
    ).json()
    other_token = reg_other["access_token"]

    r_sync = client.post(
        "/api/v1/query",
        json={"source_id": source_id, "question": "where is format_name defined"},
        headers=auth_headers(other_token),
    )
    assert r_sync.status_code == 404

    r_stream = client.post(
        "/api/v1/query/stream",
        json={"source_id": source_id, "question": "where is format_name defined"},
        headers=auth_headers(other_token),
    )
    assert r_stream.status_code == 404


def test_offline_mode_synthesizer_returns_non_empty_grounded_answer_with_citations(
    client, tokens, sample_repo
):
    source_id = ingest_repo(client, tokens["developer"], sample_repo.url)["source_id"]
    container = client.app.state.container
    assert container.plugins.get("llm_provider").get_active_provider() == "local_synthesizer"

    resp = client.post(
        "/api/v1/query",
        json={"source_id": source_id, "question": "where is format_name defined"},
        headers=auth_headers(tokens["viewer"]),
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["provider"] == "local_synthesizer"
    assert len(data["answer"].strip()) > 30
    assert len(data["citations"]) >= 1
    # Offline synthesizer embeds exact `[file_path:start-end]` citation markers in its response
    assert any(cit["ref"] in data["answer"] for cit in data["citations"])
