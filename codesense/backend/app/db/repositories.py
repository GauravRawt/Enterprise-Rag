"""Tenant-scoped SQL repositories backed by PostgreSQL + pgvector (or SQLite test mirror)."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.db.database import DatabaseManager
from app.db.models import (
    TERMINAL_JOB_STATUSES,
    AuditLog,
    DataSource,
    DocumentRecord,
    GraphEdge,
    GraphNode,
    IngestionJob,
    JobStatus,
    SourceStatus,
    SourceType,
    Tenant,
    User,
    UserRole,
)


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_json_field(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except Exception:
        return default


def _parse_dt(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value))


class TenantRepository:
    """CRUD operations for workspaces / tenants."""

    def __init__(self, db: DatabaseManager):
        self.db = db

    def create(self, name: str, slug: str, tenant_id: Optional[str] = None) -> Tenant:
        tid = tenant_id or f"ten_{uuid.uuid4().hex[:12]}"
        now = _iso_now()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO tenants (id, name, slug, is_active, created_at)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (tid, name, slug, True, now),
            )
        return self.get_by_id(tid)  # type: ignore[return-value]

    def get_by_id(self, tenant_id: str) -> Optional[Tenant]:
        with self.db.connection() as conn:
            row = conn.fetchone("SELECT * FROM tenants WHERE id = %s", (tenant_id,))
        if not row:
            return None
        return Tenant(
            id=row["id"],
            name=row["name"],
            slug=row["slug"],
            is_active=bool(row["is_active"]),
            created_at=_parse_dt(row["created_at"]),
        )

    def get_by_slug(self, slug: str) -> Optional[Tenant]:
        with self.db.connection() as conn:
            row = conn.fetchone("SELECT * FROM tenants WHERE slug = %s", (slug,))
        if not row:
            return None
        return Tenant(
            id=row["id"],
            name=row["name"],
            slug=row["slug"],
            is_active=bool(row["is_active"]),
            created_at=_parse_dt(row["created_at"]),
        )

    def list_all(self) -> List[Tenant]:
        with self.db.connection() as conn:
            rows = conn.fetchall("SELECT * FROM tenants ORDER BY created_at ASC")
        return [
            Tenant(
                id=r["id"],
                name=r["name"],
                slug=r["slug"],
                is_active=bool(r["is_active"]),
                created_at=_parse_dt(r["created_at"]),
            )
            for r in rows
        ]


class UserRepository:
    """Strictly tenant-aware user repository."""

    def __init__(self, db: DatabaseManager):
        self.db = db

    def _row_to_user(self, row: Dict[str, Any]) -> User:
        return User(
            id=row["id"],
            tenant_id=row["tenant_id"],
            email=row["email"],
            full_name=row["full_name"],
            role=UserRole(row["role"]),
            password_hash=row["password_hash"],
            is_active=bool(row["is_active"]),
            created_at=_parse_dt(row["created_at"]),
        )

    def create(
        self,
        tenant_id: str,
        email: str,
        full_name: str,
        role: UserRole,
        password_hash: str,
        user_id: Optional[str] = None,
    ) -> User:
        uid = user_id or f"usr_{uuid.uuid4().hex[:12]}"
        now = _iso_now()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO users (id, tenant_id, email, full_name, role, password_hash, is_active, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (uid, tenant_id, email.lower(), full_name, role.value, password_hash, True, now),
            )
        return self.get_by_id(tenant_id, uid)  # type: ignore[return-value]

    def get_by_email(self, email: str) -> Optional[User]:
        with self.db.connection() as conn:
            row = conn.fetchone("SELECT * FROM users WHERE email = %s", (email.lower(),))
        return self._row_to_user(row) if row else None

    def get_by_id(self, tenant_id: str, user_id: str) -> Optional[User]:
        """Strictly scoped by tenant_id so one tenant can never resolve another tenant's user."""
        with self.db.connection() as conn:
            row = conn.fetchone(
                "SELECT * FROM users WHERE tenant_id = %s AND id = %s",
                (tenant_id, user_id),
            )
        return self._row_to_user(row) if row else None

    def list_by_tenant(self, tenant_id: str) -> List[User]:
        with self.db.connection() as conn:
            rows = conn.fetchall(
                "SELECT * FROM users WHERE tenant_id = %s ORDER BY created_at ASC",
                (tenant_id,),
            )
        return [self._row_to_user(r) for r in rows]

    def update_role(self, tenant_id: str, user_id: str, new_role: UserRole) -> Optional[User]:
        """Update role only if user belongs to the caller's tenant."""
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE users SET role = %s WHERE tenant_id = %s AND id = %s",
                (new_role.value, tenant_id, user_id),
            )
        return self.get_by_id(tenant_id, user_id)


class AuditLogRepository:
    """Tenant-scoped audit trail repository."""

    def __init__(self, db: DatabaseManager):
        self.db = db

    def create(
        self,
        action: str,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None,
        resource_type: Optional[str] = None,
        resource_id: Optional[str] = None,
        status: str = "success",
        correlation_id: Optional[str] = None,
        ip_address: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> AuditLog:
        log_id = f"aud_{uuid.uuid4().hex[:14]}"
        now = _iso_now()
        payload = details or {}
        serialized_details = json.dumps(payload, ensure_ascii=False)
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (
                    id, tenant_id, user_id, action, resource_type, resource_id,
                    status, correlation_id, ip_address, details, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    log_id,
                    tenant_id,
                    user_id,
                    action,
                    resource_type,
                    resource_id,
                    status,
                    correlation_id,
                    ip_address,
                    serialized_details,
                    now,
                ),
            )
        return AuditLog(
            id=log_id,
            tenant_id=tenant_id,
            user_id=user_id,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            status=status,
            correlation_id=correlation_id,
            ip_address=ip_address,
            details=payload,
            created_at=_parse_dt(now),
        )

    def list_by_tenant(
        self,
        tenant_id: str,
        limit: int = 100,
        action: Optional[str] = None,
    ) -> List[AuditLog]:
        with self.db.connection() as conn:
            if action:
                rows = conn.fetchall(
                    """
                    SELECT * FROM audit_logs
                    WHERE tenant_id = %s AND action = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (tenant_id, action, limit),
                )
            else:
                rows = conn.fetchall(
                    """
                    SELECT * FROM audit_logs
                    WHERE tenant_id = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (tenant_id, limit),
                )
        return [
            AuditLog(
                id=r["id"],
                tenant_id=r["tenant_id"],
                user_id=r["user_id"],
                action=r["action"],
                resource_type=r["resource_type"],
                resource_id=r["resource_id"],
                status=r["status"],
                correlation_id=r["correlation_id"],
                ip_address=r["ip_address"],
                details=_parse_json_field(r["details"], {}),
                created_at=_parse_dt(r["created_at"]),
            )
            for r in rows
        ]


class DataSourceRepository:
    """Tenant-scoped data source repository (used for multi-tenant isolation & Phase 2 ingestion)."""

    def __init__(self, db: DatabaseManager):
        self.db = db

    def _row_to_source(self, row: Dict[str, Any]) -> DataSource:
        return DataSource(
            id=row["id"],
            tenant_id=row["tenant_id"],
            name=row["name"],
            source_type=SourceType(row["source_type"]),
            uri=row["uri"],
            metadata=_parse_json_field(row["metadata"], {}),
            file_count=int(row["file_count"]),
            chunk_count=int(row["chunk_count"]),
            symbol_count=int(row["symbol_count"]),
            status=row["status"],
            created_at=_parse_dt(row["created_at"]),
            updated_at=_parse_dt(row["updated_at"]),
        )

    def create(
        self,
        tenant_id: str,
        name: str,
        source_type: SourceType,
        uri: str,
        source_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        status: str = SourceStatus.READY.value,
    ) -> DataSource:
        sid = source_id or f"src_{uuid.uuid4().hex[:12]}"
        now = _iso_now()
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO data_sources (
                    id, tenant_id, name, source_type, uri, metadata,
                    file_count, chunk_count, symbol_count, status, created_at, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (sid, tenant_id, name, source_type.value, uri, meta_json, 0, 0, 0, status, now, now),
            )
        return self.get_by_id(tenant_id, sid)  # type: ignore[return-value]

    def get_by_id(self, tenant_id: str, source_id: str) -> Optional[DataSource]:
        with self.db.connection() as conn:
            row = conn.fetchone(
                "SELECT * FROM data_sources WHERE tenant_id = %s AND id = %s",
                (tenant_id, source_id),
            )
        return self._row_to_source(row) if row else None

    def list_by_tenant(self, tenant_id: str) -> List[DataSource]:
        with self.db.connection() as conn:
            rows = conn.fetchall(
                "SELECT * FROM data_sources WHERE tenant_id = %s ORDER BY created_at DESC",
                (tenant_id,),
            )
        return [self._row_to_source(r) for r in rows]

    def get_by_uri(self, tenant_id: str, source_type: SourceType, uri: str) -> Optional[DataSource]:
        with self.db.connection() as conn:
            row = conn.fetchone(
                "SELECT * FROM data_sources WHERE tenant_id = %s AND source_type = %s AND uri = %s",
                (tenant_id, source_type.value, uri),
            )
        return self._row_to_source(row) if row else None

    def update_status(self, tenant_id: str, source_id: str, status: SourceStatus) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE data_sources SET status = %s, updated_at = %s WHERE tenant_id = %s AND id = %s",
                (status.value, _iso_now(), tenant_id, source_id),
            )

    def update_index_stats(
        self,
        tenant_id: str,
        source_id: str,
        *,
        file_count: int,
        chunk_count: int,
        symbol_count: int,
        status: SourceStatus,
        metadata: Dict[str, Any],
    ) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE data_sources
                SET file_count = %s, chunk_count = %s, symbol_count = %s,
                    status = %s, metadata = %s, updated_at = %s
                WHERE tenant_id = %s AND id = %s
                """,
                (
                    file_count,
                    chunk_count,
                    symbol_count,
                    status.value,
                    json.dumps(metadata, ensure_ascii=False, default=str),
                    _iso_now(),
                    tenant_id,
                    source_id,
                ),
            )

    def delete(self, tenant_id: str, source_id: str) -> bool:
        with self.db.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM data_sources WHERE tenant_id = %s AND id = %s",
                (tenant_id, source_id),
            )
            return cur.rowcount > 0


def row_to_chunk_dict(row: Dict[str, Any]) -> Dict[str, Any]:
    """Canonical chunk dict shape shared by vector, keyword, and graph retrieval paths."""
    meta = dict(_parse_json_field(row.get("metadata"), {}))
    meta.setdefault("file_path", row["file_path"])
    meta.setdefault("start_line", row["start_line"])
    meta.setdefault("end_line", row["end_line"])
    meta.setdefault("scope", row["scope"])
    meta.setdefault("language", row["language"])
    return {
        "id": row["id"],
        "tenant_id": row["tenant_id"],
        "source_id": row["source_id"],
        "document_id": row["document_id"],
        "content": row["content"],
        "contextualized_content": row["contextualized_content"],
        "metadata": meta,
    }


class DocumentRepository:
    """Tenant-scoped `documents` rows (one per file) with SHA-256 content hashes."""

    def __init__(self, db: DatabaseManager):
        self.db = db

    @staticmethod
    def _row_to_document(row: Dict[str, Any]) -> DocumentRecord:
        return DocumentRecord(
            id=row["id"],
            tenant_id=row["tenant_id"],
            source_id=row["source_id"],
            path=row["path"],
            content_hash=row["content_hash"],
            language=row["language"],
            char_count=int(row["char_count"]),
            chunk_count=int(row["chunk_count"]),
            metadata=_parse_json_field(row["metadata"], {}),
            updated_at=_parse_dt(row["updated_at"]),
        )

    def list_by_source(self, tenant_id: str, source_id: str) -> List[DocumentRecord]:
        with self.db.connection() as conn:
            rows = conn.fetchall(
                "SELECT * FROM documents WHERE tenant_id = %s AND source_id = %s ORDER BY path ASC",
                (tenant_id, source_id),
            )
        return [self._row_to_document(r) for r in rows]

    def get_by_path(self, tenant_id: str, source_id: str, path: str) -> Optional[DocumentRecord]:
        with self.db.connection() as conn:
            row = conn.fetchone(
                "SELECT * FROM documents WHERE tenant_id = %s AND source_id = %s AND path = %s",
                (tenant_id, source_id, path),
            )
        return self._row_to_document(row) if row else None

    def ensure(self, tenant_id: str, source_id: str, path: str, language: str) -> DocumentRecord:
        """
        Return the document row for `path`, creating a placeholder if missing.

        A new placeholder has an empty `content_hash` so it is never mistaken for an indexed file:
        the real hash is written by `mark_indexed` only after its chunks are stored.
        """
        existing = self.get_by_path(tenant_id, source_id, path)
        if existing:
            return existing
        doc_id = f"doc_{uuid.uuid4().hex[:14]}"
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, tenant_id, source_id, path, content_hash, language,
                    char_count, chunk_count, metadata, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, source_id, path) DO NOTHING
                """,
                (doc_id, tenant_id, source_id, path, "", language, 0, 0, "{}", _iso_now()),
            )
        return self.get_by_path(tenant_id, source_id, path)  # type: ignore[return-value]

    def mark_indexed(
        self,
        tenant_id: str,
        document_id: str,
        *,
        content_hash: str,
        language: str,
        char_count: int,
        chunk_count: int,
        metadata: Dict[str, Any],
    ) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE documents
                SET content_hash = %s, language = %s, char_count = %s, chunk_count = %s,
                    metadata = %s, updated_at = %s
                WHERE tenant_id = %s AND id = %s
                """,
                (
                    content_hash,
                    language,
                    char_count,
                    chunk_count,
                    json.dumps(metadata, ensure_ascii=False, default=str),
                    _iso_now(),
                    tenant_id,
                    document_id,
                ),
            )

    def delete(self, tenant_id: str, document_id: str) -> bool:
        """Delete a document; `document_chunks` rows cascade via FK."""
        with self.db.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM documents WHERE tenant_id = %s AND id = %s",
                (tenant_id, document_id),
            )
            return cur.rowcount > 0

    def count_by_source(self, tenant_id: str, source_id: str) -> int:
        with self.db.connection() as conn:
            row = conn.fetchone(
                "SELECT COUNT(*) AS n FROM documents WHERE tenant_id = %s AND source_id = %s",
                (tenant_id, source_id),
            )
        return int(row["n"]) if row else 0


class ChunkRepository:
    """Read-side access to `document_chunks` (writes go through the `IVectorStore` plugin)."""

    _COLUMNS = (
        "id, tenant_id, source_id, document_id, file_path, chunk_index, start_line, end_line, "
        "scope, language, content, contextualized_content, metadata"
    )

    def __init__(self, db: DatabaseManager):
        self.db = db

    def list_by_source(self, tenant_id: str, source_id: str) -> List[Dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.fetchall(
                f"""
                SELECT {self._COLUMNS} FROM document_chunks
                WHERE tenant_id = %s AND source_id = %s
                ORDER BY file_path ASC, chunk_index ASC
                """,
                (tenant_id, source_id),
            )
        return [row_to_chunk_dict(r) for r in rows]

    def list_by_file(self, tenant_id: str, source_id: str, file_path: str) -> List[Dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.fetchall(
                f"""
                SELECT {self._COLUMNS} FROM document_chunks
                WHERE tenant_id = %s AND source_id = %s AND file_path = %s
                ORDER BY chunk_index ASC
                """,
                (tenant_id, source_id, file_path),
            )
        return [row_to_chunk_dict(r) for r in rows]

    def count_by_source(self, tenant_id: str, source_id: str) -> int:
        with self.db.connection() as conn:
            row = conn.fetchone(
                "SELECT COUNT(*) AS n FROM document_chunks WHERE tenant_id = %s AND source_id = %s",
                (tenant_id, source_id),
            )
        return int(row["n"]) if row else 0


class IngestionJobRepository:
    """Tenant-scoped persistence of asynchronous ingestion job lifecycle."""

    def __init__(self, db: DatabaseManager):
        self.db = db

    @staticmethod
    def _row_to_job(row: Dict[str, Any]) -> IngestionJob:
        return IngestionJob(
            id=row["id"],
            tenant_id=row["tenant_id"],
            source_id=row["source_id"],
            source_type=SourceType(row["source_type"]),
            target_uri=row["target_uri"],
            status=JobStatus(row["status"]),
            progress=int(row["progress"]),
            message=row["message"] or "",
            error_detail=row["error_detail"],
            created_by=row["created_by"],
            config=_parse_json_field(row.get("config"), {}),
            stats=_parse_json_field(row.get("stats"), {}),
            retry_count=int(row.get("retry_count") or 0),
            started_at=_parse_dt(row["started_at"]) if row.get("started_at") else None,
            finished_at=_parse_dt(row["finished_at"]) if row.get("finished_at") else None,
            created_at=_parse_dt(row["created_at"]),
            updated_at=_parse_dt(row["updated_at"]),
        )

    def create(
        self,
        tenant_id: str,
        source_id: str,
        source_type: SourceType,
        target_uri: str,
        config: Dict[str, Any],
        created_by: Optional[str],
    ) -> IngestionJob:
        job_id = f"job_{uuid.uuid4().hex[:14]}"
        now = _iso_now()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO ingestion_jobs (
                    id, tenant_id, source_id, source_type, target_uri, status, progress,
                    message, error_detail, created_by, config, stats, retry_count,
                    created_at, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    job_id,
                    tenant_id,
                    source_id,
                    source_type.value,
                    target_uri,
                    JobStatus.QUEUED.value,
                    0,
                    "Queued for ingestion",
                    None,
                    created_by,
                    json.dumps(config, ensure_ascii=False, default=str),
                    "{}",
                    0,
                    now,
                    now,
                ),
            )
        return self.get(tenant_id, job_id)  # type: ignore[return-value]

    def get(self, tenant_id: str, job_id: str) -> Optional[IngestionJob]:
        with self.db.connection() as conn:
            row = conn.fetchone(
                "SELECT * FROM ingestion_jobs WHERE tenant_id = %s AND id = %s",
                (tenant_id, job_id),
            )
        return self._row_to_job(row) if row else None

    def list_by_tenant(
        self, tenant_id: str, limit: int = 50, source_id: Optional[str] = None
    ) -> List[IngestionJob]:
        with self.db.connection() as conn:
            if source_id:
                rows = conn.fetchall(
                    """
                    SELECT * FROM ingestion_jobs WHERE tenant_id = %s AND source_id = %s
                    ORDER BY created_at DESC LIMIT %s
                    """,
                    (tenant_id, source_id, limit),
                )
            else:
                rows = conn.fetchall(
                    "SELECT * FROM ingestion_jobs WHERE tenant_id = %s ORDER BY created_at DESC LIMIT %s",
                    (tenant_id, limit),
                )
        return [self._row_to_job(r) for r in rows]

    def get_active_for_source(self, tenant_id: str, source_id: str) -> Optional[IngestionJob]:
        terminal = tuple(s.value for s in TERMINAL_JOB_STATUSES)
        with self.db.connection() as conn:
            row = conn.fetchone(
                """
                SELECT * FROM ingestion_jobs
                WHERE tenant_id = %s AND source_id = %s AND status NOT IN (%s, %s)
                ORDER BY created_at DESC LIMIT 1
                """,
                (tenant_id, source_id, *terminal),
            )
        return self._row_to_job(row) if row else None

    def update_progress(
        self, tenant_id: str, job_id: str, status: JobStatus, progress: int, message: str
    ) -> None:
        now = _iso_now()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = %s, progress = %s, message = %s, updated_at = %s,
                    started_at = COALESCE(started_at, %s)
                WHERE tenant_id = %s AND id = %s
                """,
                (status.value, progress, message, now, now, tenant_id, job_id),
            )

    def mark_completed(self, tenant_id: str, job_id: str, stats: Dict[str, Any], message: str) -> None:
        now = _iso_now()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = %s, progress = 100, message = %s, stats = %s, error_detail = NULL,
                    updated_at = %s, finished_at = %s
                WHERE tenant_id = %s AND id = %s
                """,
                (
                    JobStatus.COMPLETED.value,
                    message,
                    json.dumps(stats, ensure_ascii=False, default=str),
                    now,
                    now,
                    tenant_id,
                    job_id,
                ),
            )

    def mark_failed(self, tenant_id: str, job_id: str, error_detail: str, message: str) -> None:
        now = _iso_now()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = %s, message = %s, error_detail = %s, updated_at = %s, finished_at = %s
                WHERE tenant_id = %s AND id = %s
                """,
                (JobStatus.FAILED.value, message, error_detail, now, now, tenant_id, job_id),
            )

    def reset_for_retry(self, tenant_id: str, job_id: str) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = %s, progress = 0, message = %s, error_detail = NULL, stats = %s,
                    retry_count = retry_count + 1, started_at = NULL, finished_at = NULL,
                    updated_at = %s
                WHERE tenant_id = %s AND id = %s
                """,
                (JobStatus.QUEUED.value, "Queued for retry", "{}", _iso_now(), tenant_id, job_id),
            )

    def fail_interrupted_jobs(self) -> int:
        """
        System maintenance (runs once at startup, across all tenants): jobs left in a non-terminal
        state by a previous process can never finish, so mark them FAILED to make them retryable.
        """
        terminal = tuple(s.value for s in TERMINAL_JOB_STATUSES)
        now = _iso_now()
        with self.db.transaction() as conn:
            cur = conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = %s, message = %s, error_detail = %s, updated_at = %s, finished_at = %s
                WHERE status NOT IN (%s, %s)
                """,
                (
                    JobStatus.FAILED.value,
                    "Interrupted by server restart",
                    "Job was still running when the server stopped. Retry to resume.",
                    now,
                    now,
                    *terminal,
                ),
            )
            return int(cur.rowcount or 0)


class GraphRepository:
    """Persistence of per-source knowledge graph partitions (`graph_nodes` / `graph_edges`)."""

    def __init__(self, db: DatabaseManager):
        self.db = db

    def replace_source_graph(
        self, tenant_id: str, source_id: str, nodes: List[GraphNode], edges: List[GraphEdge]
    ) -> None:
        """Atomically swap a source's whole graph partition."""
        with self.db.transaction() as conn:
            conn.execute(
                "DELETE FROM graph_edges WHERE tenant_id = %s AND source_id = %s", (tenant_id, source_id)
            )
            conn.execute(
                "DELETE FROM graph_nodes WHERE tenant_id = %s AND source_id = %s", (tenant_id, source_id)
            )
            self._insert_nodes(conn, tenant_id, source_id, nodes)
            self._insert_edges(conn, tenant_id, source_id, edges)

    def upsert_nodes(self, tenant_id: str, source_id: str, nodes: List[GraphNode]) -> int:
        with self.db.transaction() as conn:
            self._insert_nodes(conn, tenant_id, source_id, nodes)
        return len(nodes)

    def upsert_edges(self, tenant_id: str, source_id: str, edges: List[GraphEdge]) -> int:
        with self.db.transaction() as conn:
            self._insert_edges(conn, tenant_id, source_id, edges)
        return len(edges)

    @staticmethod
    def _insert_nodes(conn: Any, tenant_id: str, source_id: str, nodes: List[GraphNode]) -> None:
        conn.executemany(
            """
            INSERT INTO graph_nodes (
                tenant_id, source_id, node_id, node_type, name, file_path, start_line, end_line, properties
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (tenant_id, source_id, node_id) DO UPDATE SET
                node_type = excluded.node_type, name = excluded.name, file_path = excluded.file_path,
                start_line = excluded.start_line, end_line = excluded.end_line,
                properties = excluded.properties
            """,
            [
                (
                    tenant_id,
                    source_id,
                    n.node_id,
                    n.node_type.value,
                    n.name,
                    n.file_path,
                    n.start_line,
                    n.end_line,
                    json.dumps(n.properties, ensure_ascii=False, default=str),
                )
                for n in nodes
            ],
        )

    @staticmethod
    def _insert_edges(conn: Any, tenant_id: str, source_id: str, edges: List[GraphEdge]) -> None:
        conn.executemany(
            """
            INSERT INTO graph_edges (tenant_id, source_id, src_node_id, dst_node_id, edge_type, properties)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (tenant_id, source_id, src_node_id, dst_node_id, edge_type) DO UPDATE SET
                properties = excluded.properties
            """,
            [
                (
                    tenant_id,
                    source_id,
                    e.src,
                    e.dst,
                    e.edge_type.value,
                    json.dumps(e.properties, ensure_ascii=False, default=str),
                )
                for e in edges
            ],
        )

    def load_source_graph(self, tenant_id: str, source_id: str) -> Tuple[List[GraphNode], List[GraphEdge]]:
        with self.db.connection() as conn:
            node_rows = conn.fetchall(
                "SELECT * FROM graph_nodes WHERE tenant_id = %s AND source_id = %s",
                (tenant_id, source_id),
            )
            edge_rows = conn.fetchall(
                "SELECT * FROM graph_edges WHERE tenant_id = %s AND source_id = %s",
                (tenant_id, source_id),
            )
        nodes = [
            GraphNode(
                node_id=r["node_id"],
                node_type=r["node_type"],
                name=r["name"],
                file_path=r["file_path"],
                start_line=r["start_line"],
                end_line=r["end_line"],
                properties=_parse_json_field(r["properties"], {}),
            )
            for r in node_rows
        ]
        edges = [
            GraphEdge(
                src=r["src_node_id"],
                dst=r["dst_node_id"],
                edge_type=r["edge_type"],
                properties=_parse_json_field(r["properties"], {}),
            )
            for r in edge_rows
        ]
        return nodes, edges

    def delete_by_source(self, tenant_id: str, source_id: str) -> int:
        with self.db.transaction() as conn:
            conn.execute(
                "DELETE FROM graph_edges WHERE tenant_id = %s AND source_id = %s", (tenant_id, source_id)
            )
            cur = conn.execute(
                "DELETE FROM graph_nodes WHERE tenant_id = %s AND source_id = %s", (tenant_id, source_id)
            )
            return int(cur.rowcount or 0)


class SemanticCacheRepository:
    """
    Minimal Phase 2 access to `semantic_cache`: invalidation when a source changes.
    Phase 3 adds lookup/insert (pgvector HNSW similarity) on top of this repository.
    """

    def __init__(self, db: DatabaseManager):
        self.db = db

    def delete_by_source(self, tenant_id: str, source_id: str) -> int:
        with self.db.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM semantic_cache WHERE tenant_id = %s AND source_id = %s",
                (tenant_id, source_id),
            )
            return int(cur.rowcount or 0)

    def count_by_source(self, tenant_id: str, source_id: str) -> int:
        with self.db.connection() as conn:
            row = conn.fetchone(
                "SELECT COUNT(*) AS n FROM semantic_cache WHERE tenant_id = %s AND source_id = %s",
                (tenant_id, source_id),
            )
        return int(row["n"]) if row else 0
