"""Phase 3 tests: STM sliding window, compaction into rolling_summary, session isolation, and LTM."""

from __future__ import annotations

from tests.conftest import FakeLLM, auth_headers, ingest_repo


def test_stm_sliding_window_and_compaction_triggers_at_threshold(client, tokens):
    container = client.app.state.container
    # Use small window & compaction threshold for fast deterministic testing
    container.settings.stm_window_turns = 2
    container.settings.stm_compaction_threshold = 3

    # Create session as viewer
    create = client.post(
        "/api/v1/sessions",
        json={"title": "Compaction Test"},
        headers=auth_headers(tokens["viewer"]),
    )
    assert create.status_code == 201
    session_id = create.json()["id"]
    user_id = create.json()["user_id"]

    # Record 4 turns (> threshold 3)
    for idx in range(1, 5):
        container.stm_service.record_turn(
            "ten_default",
            user_id,
            session_id,
            user_message=f"Question number {idx} about module_{idx}",
            assistant_message=f"Answer number {idx}.",
            citations=[{"file_path": f"pkg/mod_{idx}.py", "scope": f"fn_{idx}"}],
        )

    window = container.stm_service.get_window("ten_default", user_id, session_id)
    assert window is not None
    # Sliding window retains only the last 2 turns (= 4 messages)
    assert len(window.recent_messages) == 4
    assert "Question number 3" in window.recent_messages[0]["content"]
    assert "Question number 4" in window.recent_messages[2]["content"]

    # Compaction populated rolling_summary with older turns (1 & 2)
    assert window.session.turn_count == 4
    assert window.rolling_summary != ""
    assert "Question number 1" in window.rolling_summary
    assert "pkg/mod_1.py" in window.rolling_summary


def test_stm_session_isolation_across_users_and_tenants(client, tokens):
    # Developer creates a private session
    s_dev = client.post(
        "/api/v1/sessions",
        json={"title": "Dev Private Session"},
        headers=auth_headers(tokens["developer"]),
    )
    assert s_dev.status_code == 201
    session_id = s_dev.json()["id"]

    # Viewer in the SAME tenant cannot read or delete Developer's session
    assert client.get(f"/api/v1/sessions/{session_id}", headers=auth_headers(tokens["viewer"])).status_code == 404
    assert client.delete(f"/api/v1/sessions/{session_id}", headers=auth_headers(tokens["viewer"])).status_code == 404

    # Admin in ANOTHER tenant cannot read or delete Developer's session
    reg_other = client.post(
        "/api/v1/auth/register",
        json={
            "email": "other@iso.io",
            "password": "password123",
            "full_name": "Other Tenant",
            "tenant_slug": "iso-tenant",
            "tenant_name": "Iso Tenant",
        },
    ).json()
    other_token = reg_other["access_token"]
    assert client.get(f"/api/v1/sessions/{session_id}", headers=auth_headers(other_token)).status_code == 404
    assert client.delete(f"/api/v1/sessions/{session_id}", headers=auth_headers(other_token)).status_code == 404

    # Owner can read and delete cleanly
    assert client.get(f"/api/v1/sessions/{session_id}", headers=auth_headers(tokens["developer"])).status_code == 200
    assert client.delete(f"/api/v1/sessions/{session_id}", headers=auth_headers(tokens["developer"])).status_code == 200


def test_ltm_extracts_upserts_without_duplicates_and_injects_into_prompt(client, tokens, sample_repo):
    ingested = ingest_repo(client, tokens["developer"], sample_repo.url)
    source_id = ingested["source_id"]
    container = client.app.state.container

    fake_llm = FakeLLM(response_text="Noted. Here is the answer.")
    container.plugins.register("llm_provider", "basic", fake_llm, set_active=True)

    # First query states explicit preferences
    r1 = client.post(
        "/api/v1/query",
        json={
            "source_id": source_id,
            "question": "I prefer concise TypeScript examples and always include line numbers. Where is format_name defined?",
        },
        headers=auth_headers(tokens["developer"]),
    )
    assert r1.status_code == 200

    mem1 = client.get("/api/v1/memory", headers=auth_headers(tokens["developer"]))
    assert mem1.status_code == 200
    initial_count = mem1.json()["total"]
    assert initial_count >= 2
    values = [m["memory_value"].lower() for m in mem1.json()["memories"]]
    assert any("concise" in v or "typescript" in v for v in values)

    # Repeat same preference on a second different question -> upsert without duplicating rows
    r2 = client.post(
        "/api/v1/query",
        json={
            "source_id": source_id,
            "question": "I prefer concise TypeScript examples. Explain how User.greet works?",
        },
        headers=auth_headers(tokens["developer"]),
    )
    assert r2.status_code == 200

    mem2 = client.get("/api/v1/memory", headers=auth_headers(tokens["developer"]))
    assert mem2.json()["total"] == initial_count  # No duplicate rows

    # Verify LTM memories were injected into the prompt sent to FakeLLM
    last_prompt = fake_llm.calls[-1]["user_prompt"]
    assert "### User Preferences & Long-Term Memory" in last_prompt
    assert "concise" in last_prompt.lower()

    # Delete a specific memory entry via API
    first_mem_id = mem2.json()["memories"][0]["id"]
    del_mem = client.delete(f"/api/v1/memory/{first_mem_id}", headers=auth_headers(tokens["developer"]))
    assert del_mem.status_code == 200
    mem3 = client.get("/api/v1/memory", headers=auth_headers(tokens["developer"]))
    assert mem3.json()["total"] == initial_count - 1
