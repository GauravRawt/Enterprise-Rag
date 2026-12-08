"""Pydantic v2 schemas for health, readiness, and audit log endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    environment: str
    database: Dict[str, Any]
    vector_store: Dict[str, Any]
    components: Dict[str, Dict[str, Any]] = {}
    plugins: Dict[str, Dict[str, Any]]


class AuditLogResponse(BaseModel):
    id: str
    tenant_id: Optional[str] = None
    user_id: Optional[str] = None
    action: str
    resource_type: Optional[str] = None
    resource_id: Optional[str] = None
    status: str
    correlation_id: Optional[str] = None
    ip_address: Optional[str] = None
    details: Dict[str, Any]
    created_at: datetime


class AuditLogListResponse(BaseModel):
    tenant_id: str
    logs: List[AuditLogResponse]
    total: int
