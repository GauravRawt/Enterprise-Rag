"""Phase 3 tests: HybridRetriever (RRF, dedup, alpha extremes, reranker fallback) and GraphSubAgent."""

from __future__ import annotations

from app.plugins.registry import PluginRegistry
from app.services.retrieval.hybrid_retriever import HybridRetriever
from app.services.retrieval.reranker import IReranker
from tests.conftest import ingest_repo


class _StubVectorStore:
    def __init__(self, results):
        self.results = results
        self.called = 0

    def search(self, tenant_id, query, source_id=None, top_k=10):
        self.called += 1
        return self.results[:top_k]


class _StubKeywordStore:
    def __init__(self, results):
        self.results = results
        self.called = 0

    def search(self, tenant_id, source_id, query, top_k=10):
        self.called += 1
        return self.results[:top_k]


class _ExplodingReranker(IReranker):
    def rerank(self, query, candidates, top_k=5):
        raise RuntimeError("Simulated ONNX failure")


def _chunk(cid: str, path: str, content: str) -> dict:
    return {
        "id": cid,
        "tenant_id": "t1",
        "source_id": "s1",
        "document_id": "d1",
        "content": content,
        "contextualized_content": content,
        "metadata": {"file_path": path, "start_line": 1, "end_line": 10, "scope": "fn", "language": "python"},
    }


def test_hybrid_retriever_rrf_dedup_alpha_extremes_and_reranker_fallback():
    c1 = _chunk("chk_1", "a.py", "def shared_top(): pass")
    c2 = _chunk("chk_2", "b.py", "def dense_only(): pass")
    c3 = _chunk("chk_3", "c.py", "def sparse_only(): pass")

    vec = _StubVectorStore([(c2, 0.95), (c1, 0.90)])
    kw = _StubKeywordStore([(c3, 1.0), (c1, 0.85)])

    plugins = PluginRegistry()
    plugins.register("vector_store", "stub_v", vec, set_active=True)
    plugins.register("keyword_search", "stub_k", kw, set_active=True)

    # Balanced RRF: c1 appears in both pools (rank 2 in both) so it beats single-pool rank-1 items!
    retriever = HybridRetriever(plugins=plugins, reranker=_ExplodingReranker())
    fused = retriever.search("t1", "s1", "query", top_k=5, alpha=0.5, use_reranker=True)

    # Deduplicated: 3 unique chunks, not 4
    assert [c["id"] for c in fused] == ["chk_1", "chk_2", "chk_3"]
    assert fused[0]["dense_rank"] == 2
    assert fused[0]["sparse_rank"] == 2
    # Reranker raised -> gracefully fell back to hybrid_rrf
    assert fused[0]["retrieval_method"] == "hybrid_rrf"

    # alpha = 1.0 -> dense-only (keyword store not even queried)
    vec.called = kw.called = 0
    dense_only = retriever.search("t1", "s1", "query", top_k=5, alpha=1.0, use_reranker=False)
    assert vec.called == 1 and kw.called == 0
    assert [c["id"] for c in dense_only] == ["chk_2", "chk_1"]
    assert dense_only[0]["retrieval_method"] == "vector_only"

    # alpha = 0.0 -> BM25-only (vector store not even queried)
    vec.called = kw.called = 0
    sparse_only = retriever.search("t1", "s1", "query", top_k=5, alpha=0.0, use_reranker=False)
    assert kw.called == 1 and vec.called == 0
    assert [c["id"] for c in sparse_only] == ["chk_3", "chk_1"]
    assert sparse_only[0]["retrieval_method"] == "keyword_only"


def test_graph_sub_agent_callers_of_format_name(client, tokens, sample_repo):
    ingested = ingest_repo(client, tokens["developer"], sample_repo.url)
    source_id = ingested["source_id"]
    container = client.app.state.container

    chunks = container.graph_sub_agent.run(
        tenant_id="ten_default",
        source_id=source_id,
        query="what calls format_name",
        entities=["format_name"],
        hops=1,
        top_k=10,
    )
    assert chunks, "Expected graph sub-agent to return caller chunks"

    paths_and_nodes = {(c["metadata"]["file_path"], c.get("graph_node_name")) for c in chunks}
    assert ("pkg/utils.py", "helper") in paths_and_nodes
    assert ("pkg/models.py", "User.greet") in paths_and_nodes

    for ch in chunks:
        assert ch["retrieval_method"] == "graph"
        assert ch.get("graph_path"), f"Missing graph_path on {ch}"
        if ch.get("graph_node_name") in ("helper", "User.greet"):
            assert "CALLS" in ch["graph_path"]
