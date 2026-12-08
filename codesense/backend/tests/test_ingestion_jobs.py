"""Asynchronous ingestion API: 202 + job lifecycle, RBAC, tenant isolation, failure/retry, recovery."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from app.db.models import JobStatus, SourceType
from app.main import create_app
from tests.conftest import auth_headers, get_job, ingest_repo, login_as, make_pdf


def test_repo_ingestion_returns_202_and_completes(client, tokens, sample_repo):
    accepted = ingest_repo(client, tokens["developer"], sample_repo.url)
    assert accepted["created_source"] is True
    assert accepted["status_url"] == f"/api/v1/ingest/jobs/{accepted['job_id']}"

    job = get_job(client, tokens["developer"], accepted["job_id"])
    assert job["status"] == "COMPLETED", job
    assert job["progress"] == 100
    assert job["started_at"] and job["finished_at"]
    assert job["stats"]["files"]["added"] == job["stats"]["files"]["total"] >= 7
    assert job["stats"]["chunks_total"] > 0 and job["stats"]["graph"]["edges"] > 0

    source = client.get(f"/api/v1/sources/{accepted['source_id']}", headers=auth_headers(tokens["viewer"])).json()
    assert source["status"] == "ready"
    assert source["symbol_count"] >= 8
    assert source["latest_job"]["id"] == accepted["job_id"]
    assert source["metadata"]["commit"] == sample_repo.repo.head.commit.hexsha

    # Indexed chunks are retrievable through both the pgvector and BM25 plugins
    container = client.app.state.container
    tenant_id = source["tenant_id"]
    hits = container.plugins.get("vector_store").search(tenant_id, "format name title", source_id=source["id"], top_k=3)
    assert any(h[0]["metadata"]["file_path"] == "pkg/utils.py" for h in hits)
    bm25 = container.plugins.get("keyword_search").search(tenant_id, source["id"], "formatName", top_k=3)
    assert bm25 and bm25[0][0]["metadata"]["file_path"] == "pkg/utils.py"
    assert "format_name" in bm25[0][0]["metadata"].get("symbols", [])


def test_job_lifecycle_is_forward_only_with_monotonic_progress(client, tokens, sample_repo):
    container = client.app.state.container
    seen = []
    original = container.job_repo.update_progress

    def recording(tenant_id, job_id, status, progress, message):
        seen.append((status, progress))
        return original(tenant_id, job_id, status, progress, message)

    container.job_repo.update_progress = recording
    ingest_repo(client, tokens["admin"], sample_repo.url)

    stages = [s for s, _ in seen]
    ordered = [JobStatus.FETCHING, JobStatus.PARSING, JobStatus.INDEXING_VECTOR, JobStatus.INDEXING_GRAPH]
    assert [s for i, s in enumerate(stages) if i == 0 or stages[i - 1] != s] == ordered
    progress = [p for _, p in seen]
    assert progress == sorted(progress) and progress[-1] < 100


def test_viewer_cannot_ingest_and_invalid_url_is_422(client, tokens):
    viewer = client.post(
        "/api/v1/ingest/repo", json={"repo_url": "https://github.com/a/b"}, headers=auth_headers(tokens["viewer"])
    )
    assert viewer.status_code == 403
    bad = client.post(
        "/api/v1/ingest/repo", json={"repo_url": "ftp://github.com/a/b"}, headers=auth_headers(tokens["developer"])
    )
    assert bad.status_code == 422
    upload = client.post(
        "/api/v1/ingest/upload",
        files=[("files", ("a.md", b"# hi", "text/markdown"))],
        headers=auth_headers(tokens["viewer"]),
    )
    assert upload.status_code == 403


def test_jobs_and_sources_are_tenant_isolated(client, tokens, sample_repo):
    accepted = ingest_repo(client, tokens["developer"], sample_repo.url)
    other = client.post(
        "/api/v1/auth/register",
        json={
            "email": "admin@rival.io",
            "password": "password123",
            "full_name": "Rival Admin",
            "tenant_slug": "rival",
            "tenant_name": "Rival",
        },
    ).json()["access_token"]
    assert client.get(f"/api/v1/ingest/jobs/{accepted['job_id']}", headers=auth_headers(other)).status_code == 404
    assert client.get(f"/api/v1/sources/{accepted['source_id']}", headers=auth_headers(other)).status_code == 404
    assert client.get("/api/v1/ingest/jobs", headers=auth_headers(other)).json()["total"] == 0
    assert client.get("/api/v1/sources", headers=auth_headers(other)).json()["total"] == 0
    assert client.post(f"/api/v1/ingest/jobs/{accepted['job_id']}/retry", headers=auth_headers(other)).status_code == 404


def test_failed_job_records_error_and_retry_completes(client, tokens, sample_repo):
    container = client.app.state.container
    extractor = container.ingestion_pipeline.graph_extractor
    real_extract = extractor.extract
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("graph backend unavailable")
        return real_extract(*args, **kwargs)

    extractor.extract = flaky
    accepted = ingest_repo(client, tokens["developer"], sample_repo.url)
    job = get_job(client, tokens["developer"], accepted["job_id"])
    assert job["status"] == "FAILED"
    assert "graph backend unavailable" in job["error_detail"]
    assert job["message"] == "Failed during INDEXING_GRAPH"
    source = client.get(f"/api/v1/sources/{accepted['source_id']}", headers=auth_headers(tokens["developer"])).json()
    assert source["status"] == "failed"

    retried = client.post(f"/api/v1/ingest/jobs/{job['id']}/retry", headers=auth_headers(tokens["developer"]))
    assert retried.status_code == 202, retried.text
    job = get_job(client, tokens["developer"], accepted["job_id"])
    assert job["status"] == "COMPLETED" and job["retry_count"] == 1 and job["error_detail"] is None
    # Vectors were written before the failure, so the retry skips every file
    assert job["stats"]["files"]["unchanged"] == job["stats"]["files"]["total"]

    again = client.post(f"/api/v1/ingest/jobs/{job['id']}/retry", headers=auth_headers(tokens["developer"]))
    assert again.status_code == 409

    audit = client.get("/api/v1/admin/audit-logs?action=ingestion.failed", headers=auth_headers(tokens["admin"]))
    assert audit.json()["total"] == 1


def test_second_job_for_active_source_conflicts(client, tokens, sample_repo):
    container = client.app.state.container
    accepted = ingest_repo(client, tokens["developer"], sample_repo.url)
    source = container.source_repo.get_by_id(
        container.tenant_repo.get_by_slug("default").id, accepted["source_id"]
    )
    active = container.job_repo.create(source.tenant_id, source.id, SourceType.GITHUB_REPO, source.uri, {}, None)
    resp = client.post(
        "/api/v1/ingest/repo", json={"repo_url": sample_repo.url}, headers=auth_headers(tokens["developer"])
    )
    assert resp.status_code == 409
    assert resp.json()["detail"]["active_job_id"] == active.id


def test_interrupted_jobs_are_failed_on_startup(client, tokens, sample_repo):
    container = client.app.state.container
    accepted = ingest_repo(client, tokens["developer"], sample_repo.url)
    tenant_id = container.tenant_repo.get_by_slug("default").id
    stuck = container.job_repo.create(tenant_id, accepted["source_id"], SourceType.GITHUB_REPO, "x", {}, None)
    container.job_repo.update_progress(tenant_id, stuck.id, JobStatus.INDEXING_VECTOR, 50, "embedding")

    container.job_manager.start()  # what a restarted process does
    job = get_job(client, tokens["developer"], stuck.id)
    assert job["status"] == "FAILED" and "restart" in job["message"].lower()


def test_document_upload_ingestion_and_adding_files(client, tokens):
    pdf = make_pdf(["Refund policy: 30 days", "Shipping takes 5 business days"])
    resp = client.post(
        "/api/v1/ingest/upload",
        files=[
            ("files", ("handbook.md", b"# Handbook\n## Leave\nTwenty days per year.", "text/markdown")),
            ("files", ("policy.pdf", pdf, "application/pdf")),
        ],
        data={"name": "Company Docs"},
        headers=auth_headers(tokens["developer"]),
    )
    assert resp.status_code == 202, resp.text
    body = resp.json()
    job = get_job(client, tokens["developer"], body["job_id"])
    assert job["status"] == "COMPLETED", job
    assert job["stats"]["files"]["added"] == 2

    more = client.post(
        "/api/v1/ingest/upload",
        files=[("files", ("faq.txt", b"Q: Where is HQ?\nA: Pune.", "text/plain"))],
        data={"source_id": body["source_id"]},
        headers=auth_headers(tokens["developer"]),
    )
    assert more.status_code == 202, more.text
    assert more.json()["created_source"] is False
    stats = get_job(client, tokens["developer"], more.json()["job_id"])["stats"]["files"]
    assert stats == {"added": 1, "changed": 0, "unchanged": 2, "removed": 0, "total": 3, "skipped": 0}

    docs = client.get(f"/api/v1/sources/{body['source_id']}/documents", headers=auth_headers(tokens["viewer"])).json()
    assert {d["path"] for d in docs["documents"]} == {"handbook.md", "policy.pdf", "faq.txt"}

    container = client.app.state.container
    tenant_id = container.tenant_repo.get_by_slug("default").id
    hits = container.plugins.get("keyword_search").search(tenant_id, body["source_id"], "shipping days", top_k=1)
    assert hits[0][0]["metadata"]["file_path"] == "policy.pdf" and hits[0][0]["metadata"]["page"] == 2

    bad = client.post(
        "/api/v1/ingest/upload",
        files=[("files", ("run.exe", b"MZ", "application/octet-stream"))],
        headers=auth_headers(tokens["developer"]),
    )
    assert bad.status_code == 422


def test_thread_executor_runs_jobs_in_background(test_settings, sample_repo):
    settings = test_settings.model_copy(update={"ingestion_executor": "thread"})
    with TestClient(create_app(settings=settings)) as tc:
        token = login_as(tc, "dev@codesense.dev", "dev12345")["access_token"]
        accepted = ingest_repo(tc, token, sample_repo.url)
        assert accepted["status"] in {s.value for s in JobStatus}
        assert tc.app.state.container.job_manager.wait_idle(timeout=60)
        deadline = time.time() + 10
        while time.time() < deadline:
            job = get_job(tc, token, accepted["job_id"])
            if job["status"] in ("COMPLETED", "FAILED"):
                break
            time.sleep(0.05)
        assert job["status"] == "COMPLETED", job
