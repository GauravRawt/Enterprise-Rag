from typing import List, Dict, Any, Tuple
from flashrank import Ranker, RerankRequest

class NeuralReranker:
    """
    High-performance neural cross-encoder reranker using FlashRank (ONNX-optimized).
    Re-scores candidate code chunks against the user query, filtering out distractors
    and sorting by semantic relevance.
    """

    def __init__(self, model_name: str = "ms-marco-TinyBERT-L-2-v2"):
        self.model_name = model_name
        self._ranker = None

    @property
    def ranker(self) -> Ranker:
        if self._ranker is None:
            try:
                self._ranker = Ranker(model_name=self.model_name, cache_dir="storage/cache")
            except Exception as e:
                print(f"Warning: Failed to load FlashRank ({e}). Using heuristic reranker.")
                self._ranker = False
        return self._ranker

    def rerank(self, query: str, candidates: List[Dict[str, Any]], top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        if not candidates:
            return []

        if not self.ranker:
            # Fallback if neural ranker not available
            sorted_candidates = sorted(
                candidates,
                key=lambda c: c.get("rrf_score", 0.0),
                reverse=True
            )[:top_k]
            return [(c, c.get("rrf_score", 0.5)) for c in sorted_candidates]

        passages = [
            {"id": i, "text": c.get("contextualized_content", c.get("content", ""))}
            for i, c in enumerate(candidates)
        ]

        try:
            rerank_request = RerankRequest(query=query, passages=passages)
            results = self.ranker.rerank(rerank_request)
            
            reranked = []
            for res in results[:top_k]:
                idx = res["id"]
                score = round(float(res["score"]), 4)
                candidate = dict(candidates[idx])
                candidate["rerank_score"] = score
                reranked.append((candidate, score))
            return reranked
        except Exception as e:
            print(f"FlashRank inference error: {e}. Falling back to candidate scores.")
            sorted_candidates = sorted(
                candidates,
                key=lambda c: c.get("rrf_score", 0.0),
                reverse=True
            )[:top_k]
            return [(c, c.get("rrf_score", 0.5)) for c in sorted_candidates]
