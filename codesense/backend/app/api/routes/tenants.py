"""Multi-tenant workspace management and tenant-scoped user administration routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.api.middleware.auth import get_container, require_roles
from app.api.middleware.tenant_context import TenantContext, get_tenant_context
from app.api.schemas.auth import TenantSummary, UserResponse
from app.api.schemas.tenant import (
    CreateTenantRequest,
    TenantListResponse,
    TenantUsersResponse,
    UpdateUserRoleRequest,
)
from app.db.models import User, UserRole
from app.services.auth_service import slugify

router = APIRouter(prefix="/tenants", tags=["Tenants & RBAC"])


@router.get(
    "/me",
    response_model=TenantSummary,
    status_code=status.HTTP_200_OK,
    summary="Get current user's workspace",
    description="Returns workspace details for the authenticated user's tenant.",
)
def get_my_tenant(
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    container=Depends(get_container),
) -> TenantSummary:
    tenant = container.tenant_repo.get_by_id(tenant_ctx.tenant_id)
    if tenant is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workspace not found.")
    return TenantSummary(
        id=tenant.id,
        name=tenant.name,
        slug=tenant.slug,
        is_active=tenant.is_active,
        created_at=tenant.created_at,
    )


@router.post(
    "",
    response_model=TenantSummary,
    status_code=status.HTTP_201_CREATED,
    summary="Provision a new workspace (Admin only)",
    description="Creates a new isolated tenant workspace. Restricted to `admin` role.",
)
def create_tenant(
    payload: CreateTenantRequest,
    request: Request,
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _admin: User = Depends(require_roles(UserRole.ADMIN)),
    container=Depends(get_container),
) -> TenantSummary:
    target_slug = slugify(payload.slug or payload.name)
    if container.tenant_repo.get_by_slug(target_slug) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Workspace slug '{target_slug}' already exists.",
        )

    tenant = container.tenant_repo.create(name=payload.name, slug=target_slug)
    container.audit_service.record(
        "tenant.created",
        tenant_id=tenant_ctx.tenant_id,
        user_id=tenant_ctx.user_id,
        resource_type="tenant",
        resource_id=tenant.id,
        ip_address=request.client.host if request.client else None,
        details={"new_tenant_slug": tenant.slug, "new_tenant_name": tenant.name},
    )
    return TenantSummary(
        id=tenant.id,
        name=tenant.name,
        slug=tenant.slug,
        is_active=tenant.is_active,
        created_at=tenant.created_at,
    )


@router.get(
    "",
    response_model=TenantListResponse,
    status_code=status.HTTP_200_OK,
    summary="List tenant workspace metadata (Admin only)",
    description="Returns tenant metadata visible to the authenticated admin (strictly scoped to caller's tenant).",
)
def list_tenants(
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _admin: User = Depends(require_roles(UserRole.ADMIN)),
    container=Depends(get_container),
) -> TenantListResponse:
    tenant = container.tenant_repo.get_by_id(tenant_ctx.tenant_id)
    items = (
        [
            TenantSummary(
                id=tenant.id,
                name=tenant.name,
                slug=tenant.slug,
                is_active=tenant.is_active,
                created_at=tenant.created_at,
            )
        ]
        if tenant
        else []
    )
    return TenantListResponse(tenants=items, total=len(items))


@router.get(
    "/users",
    response_model=TenantUsersResponse,
    status_code=status.HTTP_200_OK,
    summary="List users in the current tenant (Admin only)",
    description="Strictly scoped to the authenticated admin's `tenant_id`.",
)
def list_tenant_users(
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _admin: User = Depends(require_roles(UserRole.ADMIN)),
    container=Depends(get_container),
) -> TenantUsersResponse:
    users = container.user_repo.list_by_tenant(tenant_ctx.tenant_id)
    return TenantUsersResponse(
        tenant_id=tenant_ctx.tenant_id,
        users=[
            UserResponse(
                id=u.id,
                tenant_id=u.tenant_id,
                email=u.email,
                full_name=u.full_name,
                role=u.role,
                is_active=u.is_active,
                created_at=u.created_at,
            )
            for u in users
        ],
        total=len(users),
    )


@router.patch(
    "/users/{user_id}/role",
    response_model=UserResponse,
    status_code=status.HTTP_200_OK,
    summary="Update a user's RBAC role within the current tenant (Admin only)",
    description="Updates role only if the target user belongs to the caller's tenant.",
)
def update_user_role(
    user_id: str,
    payload: UpdateUserRoleRequest,
    request: Request,
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _admin: User = Depends(require_roles(UserRole.ADMIN)),
    container=Depends(get_container),
) -> UserResponse:
    updated = container.user_repo.update_role(
        tenant_id=tenant_ctx.tenant_id,
        user_id=user_id,
        new_role=payload.role,
    )
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User '{user_id}' not found in your workspace.",
        )

    container.audit_service.record(
        "user.role_updated",
        tenant_id=tenant_ctx.tenant_id,
        user_id=tenant_ctx.user_id,
        resource_type="user",
        resource_id=updated.id,
        ip_address=request.client.host if request.client else None,
        details={"target_email": updated.email, "new_role": updated.role.value},
    )
    return UserResponse(
        id=updated.id,
        tenant_id=updated.tenant_id,
        email=updated.email,
        full_name=updated.full_name,
        role=updated.role,
        is_active=updated.is_active,
        created_at=updated.created_at,
    )
