"""
Tenant- and source-scoped HybridRetriever combining pgvector dense search and BM25 lexical search
via weighted Reciprocal Rank Fusion (RRF, k=60) + optional neural reranking.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from app.monitoring.structured_logger import get_logger
from app.plugins.registry import PluginRegistry
from app.services.retrieval.reranker import IReranker

logger = get_logger(__name__)


class HybridRetriever:
    """Combines dense (`vector_store`) and sparse (`keyword_search`) plugins via RRF + Reranker."""

    def __init__(
        self,
        plugins: PluginRegistry,
        reranker: Optional[IReranker] = None,
        *,
        rrf_k: int = 60,
        candidate_pool_size: int = 20,
    ):
        self.plugins = plugins
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.candidate_pool_size = candidate_pool_size

    def search(
        self,
        tenant_id: str,
        source_id: str,
        query: str,
        *,
        top_k: int = 5,
        alpha: float = 0.5,
        use_reranker: bool = True,
        candidate_pool_size: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Execute hybrid retrieval scoped strictly to `(tenant_id, source_id)`.
        - `alpha = 1.0`: dense-only (vector store)
        - `alpha = 0.0`: sparse-only (BM25 keyword search)
        - `0.0 < alpha < 1.0`: weighted RRF fusion of both pools
        """
        alpha = max(0.0, min(1.0, float(alpha)))
        pool = max(top_k, candidate_pool_size or self.candidate_pool_size)

        vector_store = self.plugins.get("vector_store")
        keyword_store = self.plugins.get("keyword_search")

        dense_results: List[Tuple[Dict[str, Any], float]] = []
        sparse_results: List[Tuple[Dict[str, Any], float]] = []

        if alpha > 0.0:
            dense_results = vector_store.search(
                tenant_id=tenant_id,
                query=query,
                source_id=source_id,
                top_k=pool,
            )
        if alpha < 1.0:
            sparse_results = keyword_store.search(
                tenant_id=tenant_id,
                source_id=source_id,
                query=query,
                top_k=pool,
            )

        fused_scores: Dict[str, float] = {}
        candidate_map: Dict[str, Dict[str, Any]] = {}
        dense_ranks: Dict[str, int] = {}
        sparse_ranks: Dict[str, int] = {}

        for rank, (chunk, score) in enumerate(dense_results, start=1):
            cid = str(chunk["id"])
            if cid not in candidate_map:
                candidate_map[cid] = dict(chunk)
            if cid not in dense_ranks:
                dense_ranks[cid] = rank
                fused_scores[cid] = fused_scores.get(cid, 0.0) + alpha * (1.0 / (self.rrf_k + rank))
                candidate_map[cid]["dense_score"] = round(float(score), 6)

        for rank, (chunk, score) in enumerate(sparse_results, start=1):
            cid = str(chunk["id"])
            if cid not in candidate_map:
                candidate_map[cid] = dict(chunk)
            if cid not in sparse_ranks:
                sparse_ranks[cid] = rank
                fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 - alpha) * (
                    1.0 / (self.rrf_k + rank)
                )
                candidate_map[cid]["sparse_score"] = round(float(score), 6)

        if not fused_scores:
            return []

        sorted_ids = sorted(
            fused_scores.keys(),
            key=lambda cid: (
                -fused_scores[cid],
                dense_ranks.get(cid, 10_000) + sparse_ranks.get(cid, 10_000),
                cid,
            ),
        )

        base_method = (
            "vector_only"
            if alpha == 1.0
            else "keyword_only"
            if alpha == 0.0
            else "hybrid_rrf"
        )

        candidates: List[Dict[str, Any]] = []
        for cid in sorted_ids[:pool]:
            item = dict(candidate_map[cid])
            rrf = round(fused_scores[cid], 6)
            item["dense_rank"] = dense_ranks.get(cid)
            item["sparse_rank"] = sparse_ranks.get(cid)
            item["rrf_score"] = rrf
            item["final_score"] = rrf
            item["retrieval_method"] = base_method
            candidates.append(item)

        if use_reranker and self.reranker is not None:
            try:
                reranked = self.reranker.rerank(query=query, candidates=candidates, top_k=top_k)
                if reranked:
                    out: List[Dict[str, Any]] = []
                    for chunk, rerank_score in reranked:
                        item = dict(chunk)
                        item["final_score"] = round(float(rerank_score), 6)
                        item["retrieval_method"] = (
                            "hybrid_reranked" if 0.0 < alpha < 1.0 else f"{base_method}_reranked"
                        )
                        out.append(item)
                    return out
            except Exception as exc:
                logger.warning(
                    "Reranker raised an error; falling back to RRF order",
                    extra={"error": str(exc)},
                )

        return candidates[:top_k]
