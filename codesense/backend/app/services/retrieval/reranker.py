"""
Neural cross-encoder reranker plugin with graceful RRF fallback.

Ported cleanly from v2 `retrieval/reranker.py` without touching the legacy `retrieval` package.
When `enabled=False` (default in unit tests) or when FlashRank / model weights are unavailable,
degrades transparently to candidate RRF ordering without downloading models or raising errors.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.monitoring.structured_logger import get_logger

logger = get_logger(__name__)


class IReranker(ABC):
    """Contract for second-stage candidate rerankers."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Re-score candidate chunks against `query` and return top_k `(chunk, score)` pairs."""


class FlashRankReranker(IReranker):
    """ONNX CPU cross-encoder reranker backed by FlashRank, with graceful fallback."""

    def __init__(
        self,
        model_name: str = "ms-marco-TinyBERT-L-2-v2",
        *,
        enabled: bool = True,
        cache_dir: Optional[str] = None,
    ):
        self.model_name = model_name
        self.enabled = enabled
        self.cache_dir = cache_dir or str(Path("storage") / "cache")
        self._ranker: Any = None
        self._load_failed = False

    def _get_ranker(self) -> Any:
        if not self.enabled or self._load_failed:
            return None
        if self._ranker is None:
            try:
                from flashrank import Ranker

                Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
                self._ranker = Ranker(model_name=self.model_name, cache_dir=self.cache_dir)
            except Exception as exc:
                self._load_failed = True
                logger.warning(
                    "FlashRank unavailable; degrading to RRF ordering",
                    extra={"model": self.model_name, "error": str(exc)},
                )
                return None
        return self._ranker

    @staticmethod
    def _fallback_order(candidates: List[Dict[str, Any]], top_k: int) -> List[Tuple[Dict[str, Any], float]]:
        ordered = sorted(
            candidates,
            key=lambda c: float(c.get("rrf_score", c.get("final_score", 0.0))),
            reverse=True,
        )[:top_k]
        return [(dict(c), float(c.get("rrf_score", c.get("final_score", 0.0)))) for c in ordered]

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> List[Tuple[Dict[str, Any], float]]:
        if not candidates:
            return []

        ranker = self._get_ranker()
        if ranker is None:
            return self._fallback_order(candidates, top_k)

        try:
            from flashrank import RerankRequest

            passages = [
                {"id": idx, "text": c.get("contextualized_content") or c.get("content", "")}
                for idx, c in enumerate(candidates)
            ]
            results = ranker.rerank(RerankRequest(query=query, passages=passages))
            reranked: List[Tuple[Dict[str, Any], float]] = []
            for res in results[:top_k]:
                idx = int(res["id"])
                score = round(float(res["score"]), 6)
                item = dict(candidates[idx])
                item["rerank_score"] = score
                reranked.append((item, score))
            return reranked
        except Exception as exc:
            logger.warning(
                "FlashRank inference failed; falling back to RRF order",
                extra={"error": str(exc)},
            )
            return self._fallback_order(candidates, top_k)
