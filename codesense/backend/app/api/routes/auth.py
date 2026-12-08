"""Authentication routes: registration, JWT login, and current profile inspection."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.api.middleware.auth import get_container, get_current_user
from app.api.middleware.tenant_context import TenantContext, get_tenant_context
from app.api.schemas.auth import (
    LoginRequest,
    RegisterRequest,
    TenantSummary,
    TokenResponse,
    UserResponse,
)
from app.db.models import User
from app.services.auth_service import DuplicateEmailError, InvalidCredentialsError

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _to_user_response(user: User) -> UserResponse:
    return UserResponse(
        id=user.id,
        tenant_id=user.tenant_id,
        email=user.email,
        full_name=user.full_name,
        role=user.role,
        is_active=user.is_active,
        created_at=user.created_at,
    )


@router.post(
    "/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a user and receive a JWT access token",
    description=(
        "Creates a user inside an existing workspace (by `tenant_slug`) or provisions a new "
        "isolated tenant workspace when a new `tenant_slug` / `tenant_name` is provided."
    ),
)
def register_user(
    payload: RegisterRequest,
    request: Request,
    container=Depends(get_container),
) -> TokenResponse:
    client_ip = request.client.host if request.client else None
    try:
        user, tenant, token, expires_in = container.auth_service.register(
            email=payload.email,
            password=payload.password,
            full_name=payload.full_name,
            tenant_slug=payload.tenant_slug,
            tenant_name=payload.tenant_name,
            role=payload.role,
            ip_address=client_ip,
        )
    except DuplicateEmailError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    return TokenResponse(
        access_token=token,
        expires_in=expires_in,
        user=_to_user_response(user),
        tenant=TenantSummary(
            id=tenant.id,
            name=tenant.name,
            slug=tenant.slug,
            is_active=tenant.is_active,
            created_at=tenant.created_at,
        ),
    )


@router.post(
    "/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate with email and password",
    description="Validates credentials and returns a signed HS256 JWT access token scoped to the user's tenant.",
)
def login_user(
    payload: LoginRequest,
    request: Request,
    container=Depends(get_container),
) -> TokenResponse:
    client_ip = request.client.host if request.client else None
    try:
        user, tenant, token, expires_in = container.auth_service.login(
            email=payload.email,
            password=payload.password,
            ip_address=client_ip,
        )
    except InvalidCredentialsError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    return TokenResponse(
        access_token=token,
        expires_in=expires_in,
        user=_to_user_response(user),
        tenant=TenantSummary(
            id=tenant.id,
            name=tenant.name,
            slug=tenant.slug,
            is_active=tenant.is_active,
            created_at=tenant.created_at,
        ),
    )


@router.get(
    "/me",
    response_model=UserResponse,
    status_code=status.HTTP_200_OK,
    summary="Get current authenticated user profile",
    description="Returns the authenticated user's profile and validates optional X-Tenant-ID isolation.",
)
def get_me(
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    current_user: User = Depends(get_current_user),
) -> UserResponse:
    return _to_user_response(current_user)
