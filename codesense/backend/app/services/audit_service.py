"""Audit trail service recording security, auth, tenant, and admin events."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.db.models import AuditLog
from app.db.repositories import AuditLogRepository
from app.monitoring.structured_logger import correlation_id_ctx, get_logger

logger = get_logger(__name__)


class AuditService:
    """High-level audit logging service persisting immutable audit records."""

    def __init__(self, repo: AuditLogRepository):
        self.repo = repo

    def record(
        self,
        action: str,
        *,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None,
        resource_type: Optional[str] = None,
        resource_id: Optional[str] = None,
        status: str = "success",
        ip_address: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        correlation_id: Optional[str] = None,
    ) -> AuditLog:
        cid = correlation_id or correlation_id_ctx.get()
        entry = self.repo.create(
            action=action,
            tenant_id=tenant_id,
            user_id=user_id,
            resource_type=resource_type,
            resource_id=resource_id,
            status=status,
            correlation_id=cid,
            ip_address=ip_address,
            details=details,
        )
        logger.info(
            "audit_event",
            extra={
                "audit_id": entry.id,
                "audit_action": action,
                "audit_status": status,
                "resource_type": resource_type,
                "resource_id": resource_id,
            },
        )
        return entry

    def list_for_tenant(
        self,
        tenant_id: str,
        limit: int = 100,
        action: Optional[str] = None,
    ) -> List[AuditLog]:
        return self.repo.list_by_tenant(tenant_id=tenant_id, limit=limit, action=action)
