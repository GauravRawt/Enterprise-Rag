"""
Tenant- and source-scoped SemanticCache backed by PostgreSQL + pgvector (or SQLite mirror).

Uses the exact same shared `container.embedder` as chunk indexing so vector dimensions and spaces
stay aligned. Automatically invalidated by Phase 2 ingestion/deletion via `SemanticCacheRepository`.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from app.config import Settings
from app.db.repositories import SemanticCacheRepository
from app.services.ingestion.embedders import Embedder


class SemanticCache:
    """High-level semantic query cache with threshold, TTL, hit tracking, and groundedness guard."""

    def __init__(
        self,
        settings: Settings,
        repo: SemanticCacheRepository,
        embedder: Embedder,
    ):
        self.settings = settings
        self.repo = repo
        self.embedder = embedder

    @property
    def enabled(self) -> bool:
        return bool(self.settings.semantic_cache_enabled)

    def lookup(
        self,
        tenant_id: str,
        source_id: str,
        query: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Look up a semantically equivalent cached answer for `(tenant_id, source_id)`.
        Increments `hit_count` on hit and returns `{id, query_text, similarity, hit_count, payload}`.
        """
        if not self.enabled or not (query or "").strip():
            return None

        query_vec = self.embedder.embed([query.strip()])[0].tolist()
        match = self.repo.lookup(
            tenant_id=tenant_id,
            source_id=source_id,
            query_embedding=query_vec,
            threshold=self.settings.semantic_cache_threshold,
            ttl_seconds=self.settings.semantic_cache_ttl_seconds,
        )
        if match is None:
            return None

        self.repo.touch(tenant_id=tenant_id, entry_id=match["id"])
        return {
            "id": match["id"],
            "query_text": match["query_text"],
            "similarity": match["similarity"],
            "hit_count": match["hit_count"] + 1,
            "payload": match["response_payload"],
        }

    def store(
        self,
        tenant_id: str,
        source_id: str,
        query: str,
        response_payload: Dict[str, Any],
        *,
        grounded: bool = True,
        blocked: bool = False,
    ) -> Optional[str]:
        """Store a response in semantic cache ONLY if enabled, grounded, and not blocked."""
        if not self.enabled or blocked or not grounded or not (query or "").strip():
            return None

        query_vec = self.embedder.embed([query.strip()])[0].tolist()
        return self.repo.insert(
            tenant_id=tenant_id,
            source_id=source_id,
            query_text=query.strip(),
            query_embedding=query_vec,
            response_payload=response_payload,
        )

    def invalidate_source(self, tenant_id: str, source_id: str) -> int:
        return self.repo.delete_by_source(tenant_id=tenant_id, source_id=source_id)
