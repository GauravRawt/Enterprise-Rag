"""
Data source lifecycle: creation for ingestion requests and cascading deletion.

Deletion order (the `data_sources` row goes last, so a failure part-way leaves the source visible
and the delete can simply be repeated):
1. refuse with 409 while an ingestion job is active (checked under the JobManager lock, and the
   source is flagged `deleting` so no new job can start)
2. vector store plugin `delete_by_source` (explicit, so non-Postgres backends like Qdrant work too)
3. keyword index cache, knowledge graph partition, semantic cache entries
4. local artifacts (git clone / uploaded files) via the source adapter
5. `DELETE FROM data_sources` -> FK cascade removes any remaining `documents`, `document_chunks`,
   `semantic_cache`, `graph_nodes`, `graph_edges` rows
6. immutable audit log entry with per-store counts
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from app.db.models import DataSource, SourceStatus, SourceType
from app.db.repositories import (
    ChunkRepository,
    DataSourceRepository,
    DocumentRepository,
    IngestionJobRepository,
    SemanticCacheRepository,
)
from app.plugins.registry import PluginRegistry
from app.services.audit_service import AuditService
from app.services.ingestion.job_manager import JobConflictError, JobManager


class SourceNotFoundError(Exception):
    pass


class SourceService:
    def __init__(
        self,
        source_repo: DataSourceRepository,
        document_repo: DocumentRepository,
        chunk_repo: ChunkRepository,
        job_repo: IngestionJobRepository,
        semantic_cache_repo: SemanticCacheRepository,
        plugins: PluginRegistry,
        job_manager: JobManager,
        audit_service: AuditService,
    ):
        self.source_repo = source_repo
        self.document_repo = document_repo
        self.chunk_repo = chunk_repo
        self.job_repo = job_repo
        self.semantic_cache_repo = semantic_cache_repo
        self.plugins = plugins
        self.job_manager = job_manager
        self.audit_service = audit_service

    def get_or_create(
        self, tenant_id: str, source_type: SourceType, uri: str, name: str, metadata: Optional[Dict[str, Any]] = None
    ) -> tuple:
        """Reuse an existing source with the same URI (incremental re-index) or create one."""
        with self.job_manager.lock:
            existing = self.source_repo.get_by_uri(tenant_id, source_type, uri)
            if existing:
                return existing, False
            created = self.source_repo.create(
                tenant_id=tenant_id,
                name=name,
                source_type=source_type,
                uri=uri,
                metadata=metadata or {},
                status=SourceStatus.PENDING.value,
            )
            return created, True

    def get(self, tenant_id: str, source_id: str) -> DataSource:
        source = self.source_repo.get_by_id(tenant_id, source_id)
        if source is None:
            raise SourceNotFoundError(source_id)
        return source

    def delete_source(
        self, tenant_id: str, source_id: str, *, user_id: Optional[str], ip_address: Optional[str] = None
    ) -> Dict[str, Any]:
        with self.job_manager.lock:
            source = self.get(tenant_id, source_id)
            active = self.job_repo.get_active_for_source(tenant_id, source_id)
            if active:
                raise JobConflictError(
                    f"Cannot delete while job {active.id} is {active.status.value}.", active.id
                )
            self.source_repo.update_status(tenant_id, source_id, SourceStatus.DELETING)

        counts: Dict[str, Any] = {
            "documents": self.document_repo.count_by_source(tenant_id, source_id),
            "chunks": self.plugins.get("vector_store").delete_by_source(tenant_id, source_id),
        }
        self.plugins.get("keyword_search").delete_by_source(tenant_id, source_id)
        graph_store = self.plugins.get("graph_store")
        counts["graph_nodes"] = graph_store.get_stats(tenant_id, source_id)["nodes"]
        graph_store.delete_by_source(tenant_id, source_id)
        counts["semantic_cache_entries"] = self.semantic_cache_repo.delete_by_source(tenant_id, source_id)
        self.plugins.get("source_adapter", source.source_type.value).delete_artifacts(tenant_id, source_id)
        self.source_repo.delete(tenant_id, source_id)

        self.audit_service.record(
            "source.deleted",
            tenant_id=tenant_id,
            user_id=user_id,
            resource_type="data_source",
            resource_id=source_id,
            ip_address=ip_address,
            details={"name": source.name, "uri": source.uri, "source_type": source.source_type.value, **counts},
        )
        return {"source_id": source_id, "deleted": counts}
