"""SHA-256 incremental re-indexing: unchanged files cost zero embeddings; changes and removals are exact."""

from __future__ import annotations

import hashlib

from app.db.models import CanonicalDocument, DocumentRecord
from app.services.ingestion.incremental_hasher import PIPELINE_VERSION, diff_documents
from tests.conftest import auth_headers, get_job, ingest_repo, seed_semantic_cache


def test_diff_documents_classification():
    def doc(path, content):
        return CanonicalDocument(path=path, content=content)

    def rec(path, content, version=PIPELINE_VERSION, hashed=True):
        return DocumentRecord(
            id=f"doc_{path}",
            tenant_id="t",
            source_id="s",
            path=path,
            content_hash=hashlib.sha256(content.encode()).hexdigest() if hashed else "",
            metadata={"pipeline_version": version},
        )

    current = [doc("same.py", "a"), doc("edited.py", "new"), doc("new.py", "x"), doc("old_pipeline.py", "p"), doc("crashed.py", "c")]
    existing = [
        rec("same.py", "a"),
        rec("edited.py", "old"),
        rec("old_pipeline.py", "p", version="2.0"),
        rec("crashed.py", "c", hashed=False),  # placeholder left by an interrupted run
        rec("gone.py", "z"),
    ]
    diff = diff_documents(current, existing)
    assert [d.path for d in diff.unchanged] == ["same.py"]
    assert {d.path for d in diff.changed} == {"edited.py", "old_pipeline.py", "crashed.py"}
    assert [d.path for d in diff.added] == ["new.py"]
    assert [r.path for r in diff.removed] == ["gone.py"]


def _count_embeddings(container):
    store = container.plugins.get("vector_store")
    counter = {"texts": 0}
    original = store._embed_fn

    def counting(texts):
        counter["texts"] += len(texts)
        return original(texts)

    store._embed_fn = counting
    return counter


def test_reingest_skips_unchanged_and_reindexes_only_changes(client, tokens, sample_repo):
    container = client.app.state.container
    counter = _count_embeddings(container)
    token = tokens["developer"]

    first = ingest_repo(client, token, sample_repo.url)
    first_job = get_job(client, token, first["job_id"])
    total_files = first_job["stats"]["files"]["total"]
    assert counter["texts"] == first_job["stats"]["chunks_indexed"] > 0

    # 1) Nothing changed -> zero embedding calls, same source reused
    counter["texts"] = 0
    second = ingest_repo(client, token, sample_repo.url)
    assert second["source_id"] == first["source_id"] and second["created_source"] is False
    stats = get_job(client, token, second["job_id"])["stats"]
    assert stats["files"] == {"added": 0, "changed": 0, "unchanged": total_files, "removed": 0,
                              "total": total_files, "skipped": 1}
    assert counter["texts"] == 0 and stats["chunks_indexed"] == 0

    # 2) Edit one file, delete one file
    sample_repo.write({"pkg/utils.py": "def format_name(n):\n    return n.upper()\n\n\ndef shout(n):\n    return format_name(n) + '!'\n"})
    sample_repo.delete("web/util.ts")
    sample_repo.commit("edit utils, drop util.ts")
    counter["texts"] = 0
    third = ingest_repo(client, token, sample_repo.url)
    stats = get_job(client, token, third["job_id"])["stats"]
    assert stats["files"]["changed"] == 1 and stats["files"]["removed"] == 1 and stats["files"]["added"] == 0
    assert counter["texts"] == stats["chunks_indexed"] > 0

    tenant_id = container.tenant_repo.get_by_slug("default").id
    source_id = first["source_id"]
    docs = {d.path: d for d in container.document_repo.list_by_source(tenant_id, source_id)}
    assert "web/util.ts" not in docs
    assert container.chunk_repo.list_by_file(tenant_id, source_id, "web/util.ts") == []
    new_content = (sample_repo.path / "pkg/utils.py").read_text(encoding="utf-8")
    assert docs["pkg/utils.py"].content_hash == hashlib.sha256(new_content.encode()).hexdigest()
    utils_chunks = container.chunk_repo.list_by_file(tenant_id, source_id, "pkg/utils.py")
    assert any("shout" in c["content"] for c in utils_chunks)
    assert not any("title()" in c["content"] for c in utils_chunks)

    # BM25 cache was invalidated: the new symbol is searchable, the removed file is not
    keyword = container.plugins.get("keyword_search")
    assert keyword.search(tenant_id, source_id, "shout", top_k=1)[0][0]["metadata"]["file_path"] == "pkg/utils.py"
    assert all(h[0]["metadata"]["file_path"] != "web/util.ts" for h in keyword.search(tenant_id, source_id, "formatDate"))

    # Graph rebuilt from the new state
    callers = client.get(
        f"/api/v1/graph/{source_id}/callers", params={"symbol": "format_name"}, headers=auth_headers(token)
    ).json()
    assert "shout" in {r["name"] for r in callers["results"]}


def test_semantic_cache_invalidated_only_when_source_changes(client, tokens, sample_repo):
    container = client.app.state.container
    token = tokens["developer"]
    first = ingest_repo(client, token, sample_repo.url)
    tenant_id = container.tenant_repo.get_by_slug("default").id

    seed_semantic_cache(container, tenant_id, first["source_id"], "sc_1")
    unchanged = get_job(client, token, ingest_repo(client, token, sample_repo.url)["job_id"])
    assert unchanged["stats"]["semantic_cache_invalidated"] == 0
    assert container.semantic_cache_repo.count_by_source(tenant_id, first["source_id"]) == 1

    sample_repo.write({"pkg/new_mod.py": "def brand_new():\n    return 1\n"})
    sample_repo.commit("add module")
    changed = get_job(client, token, ingest_repo(client, token, sample_repo.url)["job_id"])
    assert changed["stats"]["semantic_cache_invalidated"] == 1
    assert container.semantic_cache_repo.count_by_source(tenant_id, first["source_id"]) == 0


def test_switching_embedding_model_reembeds_unchanged_files(client, tokens, sample_repo):
    container = client.app.state.container
    token = tokens["developer"]
    first = get_job(client, token, ingest_repo(client, token, sample_repo.url)["job_id"])
    store = container.plugins.get("vector_store")
    store.embedding_model = "some-other-model"  # what changing EMBEDDING_MODEL does on restart
    second = get_job(client, token, ingest_repo(client, token, sample_repo.url)["job_id"])
    assert second["stats"]["files"]["changed"] == first["stats"]["files"]["total"]
    assert second["stats"]["pipeline_version"].endswith("+some-other-model")
