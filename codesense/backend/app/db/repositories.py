"""Tenant-scoped SQL repositories backed by PostgreSQL + pgvector (or SQLite test mirror)."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.db.database import DatabaseManager
from app.db.models import AuditLog, DataSource, SourceType, Tenant, User, UserRole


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
                (sid, tenant_id, name, source_type.value, uri, meta_json, 0, 0, 0, "ready", now, now),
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

    def delete(self, tenant_id: str, source_id: str) -> bool:
        with self.db.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM data_sources WHERE tenant_id = %s AND id = %s",
                (tenant_id, source_id),
            )
            return cur.rowcount > 0
