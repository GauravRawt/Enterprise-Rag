"""Pydantic v2 schemas for tenant management and RBAC administration."""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field

from app.api.schemas.auth import TenantSummary, UserResponse
from app.db.models import UserRole


class CreateTenantRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120, description="Workspace display name.")
    slug: Optional[str] = Field(
        default=None,
        min_length=2,
        max_length=64,
        description="Optional URL-safe workspace slug.",
    )


class UpdateUserRoleRequest(BaseModel):
    role: UserRole = Field(..., description="New RBAC role (`admin`, `developer`, or `viewer`).")


class TenantListResponse(BaseModel):
    tenants: List[TenantSummary]
    total: int


class TenantUsersResponse(BaseModel):
    tenant_id: str
    users: List[UserResponse]
    total: int
