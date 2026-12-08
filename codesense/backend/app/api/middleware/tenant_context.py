"""Strict tenant context propagation and cross-tenant spoofing protection."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException, Request, status

from app.api.middleware.auth import get_container, get_current_user
from app.db.models import User, UserRole


@dataclass(frozen=True)
class TenantContext:
    """Immutable authenticated tenant context passed to route handlers and services."""

    tenant_id: str
    user_id: str
    email: str
    role: UserRole


def get_tenant_context(
    request: Request,
    x_tenant_id: str | None = Header(default=None, alias="X-Tenant-ID"),
    current_user: User = Depends(get_current_user),
    container=Depends(get_container),
) -> TenantContext:
    """
    Derive and enforce strict tenant isolation.
    If the caller sends an `X-Tenant-ID` header that does not match their authenticated
    JWT `tenant_id`, reject immediately with 403 and log a security audit event.
    """
    if x_tenant_id is not None and x_tenant_id.strip() and x_tenant_id.strip() != current_user.tenant_id:
        client_ip = request.client.host if request.client else None
        container.audit_service.record(
            "tenant.isolation_violation",
            tenant_id=current_user.tenant_id,
            user_id=current_user.id,
            resource_type="tenant",
            resource_id=x_tenant_id.strip(),
            status="blocked",
            ip_address=client_ip,
            details={
                "authenticated_tenant_id": current_user.tenant_id,
                "attempted_tenant_id": x_tenant_id.strip(),
                "path": request.url.path,
            },
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cross-tenant access denied: X-Tenant-ID does not match your authenticated workspace.",
        )

    return TenantContext(
        tenant_id=current_user.tenant_id,
        user_id=current_user.id,
        email=current_user.email,
        role=current_user.role,
    )
