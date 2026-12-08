"""Pydantic v2 schemas for authentication and user profiles."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field, field_validator

from app.db.models import UserRole


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=255, description="Unique user email address.")
    password: str = Field(..., min_length=6, max_length=128, description="Account password.")
    full_name: str = Field(..., min_length=1, max_length=120, description="User display name.")
    tenant_slug: Optional[str] = Field(
        default=None,
        max_length=64,
        description="Existing workspace slug to join, or a new slug to provision an isolated tenant.",
    )
    tenant_name: Optional[str] = Field(
        default=None,
        max_length=120,
        description="Workspace display name when creating a new tenant.",
    )
    role: Optional[UserRole] = Field(
        default=None,
        description="Requested role (`viewer`, `developer`, or `admin` when creating a new tenant).",
    )

    @field_validator("email")
    @classmethod
    def _validate_email(cls, v: str) -> str:
        cleaned = v.strip().lower()
        if "@" not in cleaned or "." not in cleaned.split("@")[-1]:
            raise ValueError("Must be a valid email address.")
        return cleaned


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=255)
    password: str = Field(..., min_length=1, max_length=128)


class UserResponse(BaseModel):
    id: str
    tenant_id: str
    email: str
    full_name: str
    role: UserRole
    is_active: bool
    created_at: datetime


class TenantSummary(BaseModel):
    id: str
    name: str
    slug: str
    is_active: bool
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserResponse
    tenant: TenantSummary
