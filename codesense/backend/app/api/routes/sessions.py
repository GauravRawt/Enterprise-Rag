"""Chat session (STM) and user Long-Term Memory (LTM) management routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.api.middleware.auth import get_container, require_roles
from app.api.middleware.tenant_context import TenantContext, get_tenant_context
from app.api.schemas.session import (
    ChatMessageResponse,
    ChatSessionDetailResponse,
    ChatSessionListResponse,
    ChatSessionResponse,
    CreateSessionRequest,
    LongTermMemoryListResponse,
    LongTermMemoryResponse,
)
from app.db.models import ChatSession, LongTermMemory, User, UserRole

router = APIRouter(tags=["Sessions & Memory"])


def _to_session_resp(s: ChatSession) -> ChatSessionResponse:
    return ChatSessionResponse(
        id=s.id,
        tenant_id=s.tenant_id,
        user_id=s.user_id,
        source_id=s.source_id,
        title=s.title,
        rolling_summary=s.rolling_summary,
        turn_count=s.turn_count,
        created_at=s.created_at,
        updated_at=s.updated_at,
    )


def _to_memory_resp(m: LongTermMemory) -> LongTermMemoryResponse:
    return LongTermMemoryResponse(
        id=m.id,
        tenant_id=m.tenant_id,
        user_id=m.user_id,
        memory_key=m.memory_key,
        memory_value=m.memory_value,
        category=m.category,
        confidence=m.confidence,
        updated_at=m.updated_at,
    )


@router.post(
    "/sessions",
    response_model=ChatSessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new chat session",
    description="Creates a persistent Short-Term Memory session owned by the authenticated user.",
)
def create_session(
    payload: CreateSessionRequest,
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _user: User = Depends(require_roles(UserRole.VIEWER, UserRole.DEVELOPER, UserRole.ADMIN)),
    container=Depends(get_container),
) -> ChatSessionResponse:
    if payload.source_id:
        source = container.source_repo.get_by_id(tenant_ctx.tenant_id, payload.source_id)
        if source is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Source '{payload.source_id}' not found in your workspace.",
            )
    session = container.stm_service.create_session(
        tenant_ctx.tenant_id,
        tenant_ctx.user_id,
        source_id=payload.source_id,
        title=payload.title,
    )
    return _to_session_resp(session)


@router.get(
    "/sessions",
    response_model=ChatSessionListResponse,
    status_code=status.HTTP_200_OK,
    summary="List current user's chat sessions",
    description="Strictly scoped to the caller's `(tenant_id, user_id)`.",
)
def list_sessions(
    limit: int = Query(default=50, ge=1, le=200),
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _user: User = Depends(require_roles(UserRole.VIEWER, UserRole.DEVELOPER, UserRole.ADMIN)),
    container=Depends(get_container),
) -> ChatSessionListResponse:
    sessions = container.stm_service.list_sessions(tenant_ctx.tenant_id, tenant_ctx.user_id, limit=limit)
    return ChatSessionListResponse(
        sessions=[_to_session_resp(s) for s in sessions],
        total=len(sessions),
    )


@router.get(
    "/sessions/{session_id}",
    response_model=ChatSessionDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Get chat session details and messages with citations",
    description="Returns 404 if the session does not exist or belongs to another user or tenant.",
)
def get_session(
    session_id: str,
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _user: User = Depends(require_roles(UserRole.VIEWER, UserRole.DEVELOPER, UserRole.ADMIN)),
    container=Depends(get_container),
) -> ChatSessionDetailResponse:
    session = container.stm_service.get_session(tenant_ctx.tenant_id, tenant_ctx.user_id, session_id)
    if session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found.")
    messages = container.stm_service.get_session_messages(tenant_ctx.tenant_id, tenant_ctx.user_id, session_id) or []
    return ChatSessionDetailResponse(
        session=_to_session_resp(session),
        messages=[
            ChatMessageResponse(
                id=m.id,
                session_id=m.session_id,
                role=m.role,
                content=m.content,
                citations=m.citations,
                metadata=m.metadata,
                created_at=m.created_at,
            )
            for m in messages
        ],
    )


@router.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete a chat session and its messages",
    description="Deletes the session owned by the caller; messages cascade via foreign key.",
)
def delete_session(
    session_id: str,
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _user: User = Depends(require_roles(UserRole.VIEWER, UserRole.DEVELOPER, UserRole.ADMIN)),
    container=Depends(get_container),
):
    deleted = container.stm_service.delete_session(tenant_ctx.tenant_id, tenant_ctx.user_id, session_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found.")
    return {"status": "deleted", "session_id": session_id}


@router.get(
    "/memory",
    response_model=LongTermMemoryListResponse,
    status_code=status.HTTP_200_OK,
    summary="List current user's Long-Term Memories",
    description="Returns durable preferences and facts learned for the authenticated user.",
)
def list_memories(
    limit: int = Query(default=100, ge=1, le=200),
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _user: User = Depends(require_roles(UserRole.VIEWER, UserRole.DEVELOPER, UserRole.ADMIN)),
    container=Depends(get_container),
) -> LongTermMemoryListResponse:
    items = container.ltm_service.list_memories(tenant_ctx.tenant_id, tenant_ctx.user_id, limit=limit)
    return LongTermMemoryListResponse(
        memories=[_to_memory_resp(m) for m in items],
        total=len(items),
    )


@router.delete(
    "/memory/{memory_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete a specific Long-Term Memory entry",
    description="Removes a single long-term memory belonging to the authenticated user.",
)
def delete_memory_item(
    memory_id: str,
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _user: User = Depends(require_roles(UserRole.VIEWER, UserRole.DEVELOPER, UserRole.ADMIN)),
    container=Depends(get_container),
):
    deleted = container.ltm_service.delete_memory(tenant_ctx.tenant_id, tenant_ctx.user_id, memory_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory entry not found.")
    return {"status": "deleted", "memory_id": memory_id}


@router.delete(
    "/memory",
    status_code=status.HTTP_200_OK,
    summary="Clear all Long-Term Memories for the current user",
    description="Removes all stored long-term memory facts for the authenticated user.",
)
def clear_memories(
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _user: User = Depends(require_roles(UserRole.VIEWER, UserRole.DEVELOPER, UserRole.ADMIN)),
    container=Depends(get_container),
):
    removed = container.ltm_repo.clear_user(tenant_ctx.tenant_id, tenant_ctx.user_id)
    return {"status": "cleared", "deleted_count": removed}
