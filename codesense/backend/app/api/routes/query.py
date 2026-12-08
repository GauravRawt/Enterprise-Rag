"""Agentic RAG query endpoints (synchronous JSON and Server-Sent Events streaming)."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, status
from sse_starlette.sse import EventSourceResponse

from app.api.middleware.auth import get_container, require_roles
from app.api.middleware.tenant_context import TenantContext, get_tenant_context
from app.api.schemas.query import QueryRequest, QueryResponse
from app.db.models import User, UserRole

router = APIRouter(prefix="/query", tags=["Agentic RAG Query"])


def _validate_query_scope(container, tenant_ctx: TenantContext, payload: QueryRequest) -> None:
    source = container.source_repo.get_by_id(tenant_ctx.tenant_id, payload.source_id)
    if source is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Source '{payload.source_id}' not found in your workspace.",
        )
    if payload.session_id:
        session = container.stm_service.get_session(
            tenant_ctx.tenant_id, tenant_ctx.user_id, payload.session_id
        )
        if session is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session '{payload.session_id}' not found for current user.",
            )


@router.post(
    "",
    response_model=QueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Execute an Agentic RAG query synchronously",
    description=(
        "Runs intent classification, dynamic retrieval planning (pgvector + BM25 + Knowledge Graph), "
        "semantic cache lookup, adaptive token budgeting, two-tier memory, and grounded synthesis. "
        "Available to all authenticated roles (`viewer`, `developer`, `admin`)."
    ),
)
def query_rag(
    payload: QueryRequest,
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _user: User = Depends(require_roles(UserRole.VIEWER, UserRole.DEVELOPER, UserRole.ADMIN)),
    container=Depends(get_container),
) -> QueryResponse:
    _validate_query_scope(container, tenant_ctx, payload)
    result = container.rag_orchestrator.query(
        tenant_id=tenant_ctx.tenant_id,
        user_id=tenant_ctx.user_id,
        source_id=payload.source_id,
        question=payload.question,
        session_id=payload.session_id,
        top_k=payload.top_k,
        strategy_override=payload.strategy_override,
    )
    return QueryResponse(**result)


@router.post(
    "/stream",
    status_code=status.HTTP_200_OK,
    summary="Stream an Agentic RAG query via Server-Sent Events (SSE)",
    description=(
        "Streams typed JSON SSE events in order: `intent`, `plan`, `retrieval`, `cache`, "
        "`token` (repeated), `citations`, and `done`. Scoped strictly to the caller's tenant."
    ),
)
async def stream_query_rag(
    payload: QueryRequest,
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _user: User = Depends(require_roles(UserRole.VIEWER, UserRole.DEVELOPER, UserRole.ADMIN)),
    container=Depends(get_container),
):
    _validate_query_scope(container, tenant_ctx, payload)

    async def event_generator():
        for event in container.rag_orchestrator.stream(
            tenant_id=tenant_ctx.tenant_id,
            user_id=tenant_ctx.user_id,
            source_id=payload.source_id,
            question=payload.question,
            session_id=payload.session_id,
            top_k=payload.top_k,
            strategy_override=payload.strategy_override,
        ):
            yield {
                "event": event["type"],
                "data": json.dumps(event["data"], ensure_ascii=False, default=str),
            }

    return EventSourceResponse(event_generator())
