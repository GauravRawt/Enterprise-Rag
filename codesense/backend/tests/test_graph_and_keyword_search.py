"""Knowledge graph extraction + NetworkX store + graph API, and the tenant-scoped BM25 keyword store."""

from __future__ import annotations

from app.db.models import CanonicalDocument
from app.plugins.graph_db.networkx_graph import NetworkXGraphStore
from app.plugins.keyword_search.bm25_store import BM25KeywordStore
from app.plugins.keyword_search.tokenizer import code_tokenize
from app.services.ingestion.code_graph_extractor import CodeGraphExtractor
from tests.conftest import SAMPLE_REPO_FILES, auth_headers, ingest_repo


def _sample_documents():
    docs = []
    for path, content in SAMPLE_REPO_FILES.items():
        if path.startswith("node_modules/"):
            continue
        lang = {"py": "python", "ts": "typescript", "md": "markdown"}[path.rsplit(".", 1)[1]]
        docs.append(CanonicalDocument(path=path, content=content, language=lang,
                                      doc_type="document" if lang == "markdown" else "code"))
    return docs


def test_extractor_builds_contains_imports_calls_inherits_next_chunk():
    result = CodeGraphExtractor().extract("src_x", "demo", _sample_documents())
    edges = {(e.edge_type.value, e.src, e.dst) for e in result.edges}

    assert ("CONTAINS", "source:src_x", "file:pkg/utils.py") in edges
    assert ("CONTAINS", "class:pkg/models.py::User", "func:pkg/models.py::User.greet") in edges
    assert ("IMPORTS", "file:pkg/service.py", "file:pkg/models.py") in edges  # relative import
    assert ("IMPORTS", "file:pkg/service.py", "file:pkg/utils.py") in edges  # aliased module import
    assert ("IMPORTS", "file:pkg/service.py", "module:numpy") in edges  # external
    assert ("IMPORTS", "file:web/api.ts", "file:web/util.ts") in edges  # TS relative import
    assert ("INHERITS", "class:pkg/models.py::User", "class:pkg/models.py::BaseModel") in edges
    assert ("INHERITS", "class:web/api.ts::ApiClient", "class:web/base.ts::BaseClient") in edges
    assert ("CALLS", "func:pkg/utils.py::helper", "func:pkg/utils.py::format_name") in edges
    assert ("CALLS", "func:pkg/models.py::User.greet", "func:pkg/models.py::BaseModel.save") in edges  # inherited self.
    assert ("CALLS", "func:pkg/service.py::create_user", "func:pkg/utils.py::helper") in edges  # u.helper()
    assert ("CALLS", "func:pkg/service.py::create_user", "class:pkg/models.py::User") in edges  # constructor
    assert ("CALLS", "func:web/api.ts::ApiClient.fetchUser", "func:web/base.ts::BaseClient.request") in edges
    assert ("CALLS", "func:web/api.ts::ApiClient.fetchUser", "func:web/util.ts::formatDate") in edges
    assert ("NEXT_CHUNK", "section:README.md#0", "section:README.md#1") in edges
    # Dynamic call on an untyped local is deliberately left unresolved (no guessed edges)
    assert not any(e[0] == "CALLS" and e[2].endswith("User.greet") for e in edges)
    assert result.stats["calls_unresolved"] >= 1 and result.stats["parse_errors"] == 0


def test_extractor_survives_syntax_errors():
    docs = [CanonicalDocument(path="broken.py", content="def oops(:\n", language="python")]
    result = CodeGraphExtractor().extract("s", "n", docs)
    assert result.stats["parse_errors"] == 1
    assert any(n.node_id == "file:broken.py" and "parse_error" in n.properties for n in result.nodes)


def test_graph_api_traversals(client, tokens, sample_repo):
    token = tokens["viewer"]
    source_id = ingest_repo(client, tokens["developer"], sample_repo.url)["source_id"]
    base = f"/api/v1/graph/{source_id}"

    export = client.get(base, headers=auth_headers(token)).json()
    types = {n["type"] for n in export["nodes"]}
    assert {"Source", "File", "Class", "Function", "Module", "DocSection"} <= types
    small = client.get(base, params={"limit": 3}, headers=auth_headers(token)).json()
    assert len(small["nodes"]) == 3 and small["truncated"] is True
    only_classes = client.get(base, params={"node_types": "Class"}, headers=auth_headers(token)).json()
    assert {n["type"] for n in only_classes["nodes"]} == {"Class"}

    callers = client.get(f"{base}/callers", params={"symbol": "format_name"}, headers=auth_headers(token)).json()
    assert {r["name"] for r in callers["results"]} == {"helper", "greet"}
    deep = client.get(f"{base}/callers", params={"symbol": "format_name", "depth": 2}, headers=auth_headers(token)).json()
    assert "create_user" in {r["name"] for r in deep["results"]}
    greet = client.get(f"{base}/callers", params={"symbol": "BaseModel.save"}, headers=auth_headers(token)).json()
    assert [r["properties"]["qualname"] for r in greet["results"]] == ["User.greet"]

    deps = client.get(f"{base}/dependents", params={"module": "pkg.utils"}, headers=auth_headers(token)).json()
    assert {r["file_path"] for r in deps["results"]} == {"pkg/models.py", "pkg/service.py"}
    numpy = client.get(f"{base}/dependents", params={"module": "numpy"}, headers=auth_headers(token)).json()
    assert [r["file_path"] for r in numpy["results"]] == ["pkg/service.py"]

    node_id = "func:pkg/utils.py::format_name"
    one = client.get(f"{base}/neighbors", params={"node_id": node_id}, headers=auth_headers(token)).json()
    two = client.get(f"{base}/neighbors", params={"node_id": node_id, "hops": 2}, headers=auth_headers(token)).json()
    assert one["center"]["id"] == node_id and max(n["hop"] for n in one["nodes"]) == 1
    assert len(two["nodes"]) > len(one["nodes"]) and max(n["hop"] for n in two["nodes"]) == 2
    calls_only = client.get(
        f"{base}/neighbors", params={"node_id": node_id, "edge_types": "CALLS", "direction": "in"},
        headers=auth_headers(token),
    ).json()
    assert all(e["type"] == "CALLS" for e in calls_only["edges"])

    search = client.get(f"{base}/search", params={"q": "user"}, headers=auth_headers(token)).json()
    assert search["nodes"][0]["name"] == "User"

    assert client.get(f"{base}/neighbors", params={"node_id": "func:nope"}, headers=auth_headers(token)).status_code == 404
    assert client.get(f"{base}/callers", params={"symbol": "x", "depth": 9}, headers=auth_headers(token)).status_code == 422
    assert client.get("/api/v1/graph/src_missing", headers=auth_headers(token)).status_code == 404


def test_graph_store_persists_and_isolates_tenants(client, tokens, sample_repo):
    container = client.app.state.container
    source_id = ingest_repo(client, tokens["developer"], sample_repo.url)["source_id"]
    tenant_id = container.tenant_repo.get_by_slug("default").id
    stats = container.plugins.get("graph_store").get_stats(tenant_id, source_id)
    assert stats["nodes"] > 0 and stats["edge_types"]["CALLS"] >= 6

    fresh = NetworkXGraphStore(container.graph_repo)  # simulates a process restart (empty cache)
    assert fresh.get_stats(tenant_id, source_id) == stats
    assert fresh.get_stats("ten_someone_else", source_id)["nodes"] == 0
    assert fresh.get_callers("ten_someone_else", source_id, "func:pkg/utils.py::format_name") == []


# --------------------------------------------------------------------------- BM25 keyword store
def test_code_tokenizer_splits_identifiers_and_drops_stop_words():
    tokens = code_tokenize("How does the UserRepository call get_by_id and parseHTTPResponse?")
    assert {"userrepository", "user", "repository", "get_by_id", "get", "id", "parsehttpresponse", "http", "response"} <= set(tokens)
    assert "the" not in tokens and "how" not in tokens and "by" not in tokens  # stop words, incl. sub-tokens


def test_bm25_store_scoping_ranking_and_invalidation():
    data = {
        ("ten_a", "src_1"): [
            {"id": "c1", "content": "class UserRepository: def get_by_id(self, user_id)", "metadata": {}},
            {"id": "c2", "content": "def render_chart(colors): pass", "metadata": {}},
        ],
        ("ten_b", "src_1"): [{"id": "secret", "content": "class UserRepository: tenant b", "metadata": {}}],
    }
    loads = []

    def loader(tenant_id, source_id):
        loads.append((tenant_id, source_id))
        return list(data.get((tenant_id, source_id), []))

    store = BM25KeywordStore(chunk_loader=loader)
    hits = store.search("ten_a", "src_1", "user repository lookup by id")
    assert [h[0]["id"] for h in hits] == ["c1"] and hits[0][1] == 1.0  # non-matching chunk not returned
    assert all(h[0]["id"] != "secret" for h in hits)
    assert store.search("ten_b", "src_1", "UserRepository")[0][0]["id"] == "secret"
    assert store.search("ten_c", "src_1", "UserRepository") == []

    store.search("ten_a", "src_1", "chart")
    assert loads.count(("ten_a", "src_1")) == 1  # cached
    data[("ten_a", "src_1")].append({"id": "c3", "content": "def render_chart_legend(): pass", "metadata": {}})
    store.invalidate("ten_a", "src_1")
    assert {h[0]["id"] for h in store.search("ten_a", "src_1", "render chart")} == {"c2", "c3"}
    assert loads.count(("ten_a", "src_1")) == 2
