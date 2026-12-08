from typing import List, Dict, Any, Tuple
from .vector_store import DenseVectorStore
from .bm25_search import BM25SearchEngine
from .reranker import NeuralReranker

class HybridRetriever:
    """
    State-of-the-art Hybrid Retriever combining Dense Vector Search (FAISS + FastEmbed)
    and Sparse Keyword Search (BM25 with code tokenization) via Reciprocal Rank Fusion (RRF),
    with second-stage Neural Cross-Encoder Re-ranking.
    """

    def __init__(self, vector_store: DenseVectorStore, bm25_engine: BM25SearchEngine, reranker: NeuralReranker = None):
        self.vector_store = vector_store
        self.bm25_engine = bm25_engine
        self.reranker = reranker or NeuralReranker()

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_pool_size: int = 20,
        alpha: float = 0.5,
        use_reranker: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Executes hybrid retrieval:
        1. Queries Dense Vector Store for top-N candidates.
        2. Queries BM25 Engine for top-N candidates.
        3. Fuses rankings using Reciprocal Rank Fusion (RRF) weighted by alpha.
        4. Re-ranks top candidates using Neural Cross-Encoder.
        """
        # 1. Fetch dense candidates
        dense_results = self.vector_store.search(query, top_k=candidate_pool_size)
        # 2. Fetch sparse candidates
        sparse_results = self.bm25_engine.search(query, top_k=candidate_pool_size)

        # 3. Reciprocal Rank Fusion
        rrf_k = 60
        fused_scores: Dict[int, float] = {}
        candidate_map: Dict[int, Dict[str, Any]] = {}
        dense_ranks: Dict[int, int] = {}
        sparse_ranks: Dict[int, int] = {}

        # Process dense ranks
        for rank, (chunk, score) in enumerate(dense_results, start=1):
            chunk_id = id(chunk) if "id" not in chunk else chunk["id"]
            if chunk_id not in candidate_map:
                candidate_map[chunk_id] = chunk
            dense_ranks[chunk_id] = rank
            rrf_score = alpha * (1.0 / (rrf_k + rank))
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + rrf_score

        # Process sparse ranks
        for rank, (chunk, score) in enumerate(sparse_results, start=1):
            chunk_id = id(chunk) if "id" not in chunk else chunk["id"]
            if chunk_id not in candidate_map:
                candidate_map[chunk_id] = chunk
            sparse_ranks[chunk_id] = rank
            rrf_score = (1.0 - alpha) * (1.0 / (rrf_k + rank))
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + rrf_score

        # Sort candidates by fused RRF score
        sorted_ids = sorted(fused_scores.keys(), key=lambda cid: fused_scores[cid], reverse=True)
        top_candidates = []
        for cid in sorted_ids[:candidate_pool_size]:
            item = dict(candidate_map[cid])
            item["rrf_score"] = round(fused_scores[cid], 5)
            item["dense_rank"] = dense_ranks.get(cid, None)
            item["sparse_rank"] = sparse_ranks.get(cid, None)
            top_candidates.append(item)

        # 4. Neural Re-ranking Stage
        if use_reranker and self.reranker and top_candidates:
            reranked_tuples = self.reranker.rerank(query, top_candidates, top_k=top_k)
            final_results = []
            for chunk_data, rerank_score in reranked_tuples:
                chunk_data["final_score"] = round(rerank_score, 4)
                chunk_data["retrieval_method"] = "hybrid_reranked"
                final_results.append(chunk_data)
            return final_results
        else:
            final_results = []
            for chunk_data in top_candidates[:top_k]:
                chunk_data["final_score"] = chunk_data.get("rrf_score", 0.0)
                chunk_data["retrieval_method"] = "hybrid_rrf"
                final_results.append(chunk_data)
            return final_results
