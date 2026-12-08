"""JWT authentication and RBAC authorization dependencies for FastAPI routes."""

from __future__ import annotations

from typing import Callable

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.db.models import User, UserRole
from app.monitoring.structured_logger import tenant_id_ctx, user_id_ctx
from app.services.auth_service import TokenValidationError

bearer_scheme = HTTPBearer(auto_error=False)


def get_container(request: Request):
    container = getattr(request.app.state, "container", None)
    if container is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Application container is not initialized.",
        )
    return container


def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    container=Depends(get_container),
) -> User:
    """Validate Bearer JWT token, resolve tenant-scoped User, and populate logging context."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or malformed Authorization Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        claims = container.auth_service.decode_access_token(credentials.credentials)
    except TokenValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    user_id = claims["sub"]
    tenant_id = claims["tenant_id"]
    user = container.user_repo.get_by_id(tenant_id=tenant_id, user_id=user_id)
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authenticated user no longer exists or is inactive.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    request.state.user = user
    request.state.tenant_id = user.tenant_id
    tenant_id_ctx.set(user.tenant_id)
    user_id_ctx.set(user.id)
    return user


def require_roles(*allowed_roles: UserRole) -> Callable:
    """RBAC guard dependency enforcing role membership and recording audit denials."""
    allowed_set = set(allowed_roles)

    def _dependency(
        request: Request,
        current_user: User = Depends(get_current_user),
        container=Depends(get_container),
    ) -> User:
        if current_user.role not in allowed_set:
            client_ip = request.client.host if request.client else None
            container.audit_service.record(
                "rbac.denied",
                tenant_id=current_user.tenant_id,
                user_id=current_user.id,
                resource_type="http_endpoint",
                resource_id=request.url.path,
                status="denied",
                ip_address=client_ip,
                details={
                    "user_role": current_user.role.value,
                    "required_roles": sorted(r.value for r in allowed_set),
                },
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Insufficient permissions. Role '{current_user.role.value}' is not in "
                    f"allowed roles: {sorted(r.value for r in allowed_set)}."
                ),
            )
        return current_user

    return _dependency
