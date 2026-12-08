"""Tenant-scoped data source inspection and cascading deletion routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.api.middleware.auth import get_container, require_roles
from app.api.middleware.tenant_context import TenantContext, get_tenant_context
from app.api.schemas.ingest import IngestionJobResponse
from app.api.schemas.source import (
    DocumentResponse,
    SourceDeletedResponse,
    SourceDetailResponse,
    SourceDocumentsResponse,
    SourceListResponse,
    SourceResponse,
)
from app.db.models import User, UserRole
from app.services.ingestion.job_manager import JobConflictError
from app.services.source_service import SourceNotFoundError

router = APIRouter(prefix="/sources", tags=["Sources"])

_NOT_FOUND = {404: {"description": "Source not found in your workspace."}}


def _source_or_404(container, tenant_id: str, source_id: str):
    source = container.source_repo.get_by_id(tenant_id, source_id)
    if source is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Source not found in your workspace.")
    return source


@router.get(
    "",
    response_model=SourceListResponse,
    summary="List data sources in the current workspace",
    description="Repositories and document sets with indexing status and file/chunk/symbol counts.",
)
def list_sources(
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    container=Depends(get_container),
) -> SourceListResponse:
    sources = container.source_repo.list_by_tenant(tenant_ctx.tenant_id)
    return SourceListResponse(
        tenant_id=tenant_ctx.tenant_id,
        sources=[SourceResponse.from_source(s) for s in sources],
        total=len(sources),
    )


@router.get(
    "/{source_id}",
    response_model=SourceDetailResponse,
    summary="Get a data source with its latest job and graph statistics",
    responses=_NOT_FOUND,
)
def get_source(
    source_id: str,
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    container=Depends(get_container),
) -> SourceDetailResponse:
    source = _source_or_404(container, tenant_ctx.tenant_id, source_id)
    jobs = container.job_repo.list_by_tenant(tenant_ctx.tenant_id, limit=1, source_id=source_id)
    graph_stats = container.plugins.get("graph_store").get_stats(tenant_ctx.tenant_id, source_id)
    return SourceDetailResponse(
        **SourceResponse.from_source(source).model_dump(),
        latest_job=IngestionJobResponse.from_job(jobs[0]) if jobs else None,
        graph=graph_stats,
    )


@router.get(
    "/{source_id}/documents",
    response_model=SourceDocumentsResponse,
    summary="List indexed documents (files) of a source with their SHA-256 content hashes",
    responses=_NOT_FOUND,
)
def list_source_documents(
    source_id: str,
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    container=Depends(get_container),
) -> SourceDocumentsResponse:
    _source_or_404(container, tenant_ctx.tenant_id, source_id)
    docs = container.document_repo.list_by_source(tenant_ctx.tenant_id, source_id)
    return SourceDocumentsResponse(
        source_id=source_id,
        documents=[DocumentResponse.from_record(d) for d in docs],
        total=len(docs),
    )


@router.delete(
    "/{source_id}",
    response_model=SourceDeletedResponse,
    status_code=status.HTTP_200_OK,
    summary="Delete a data source and all derived data (Admin only)",
    description=(
        "Cascades across PostgreSQL (`data_sources`, `documents`, `document_chunks`/pgvector embeddings, "
        "`semantic_cache`, graph tables), the BM25 index cache, the knowledge graph, and local files "
        "(git clone / uploads). Returns per-store deletion counts and writes an audit log entry."
    ),
    responses={**_NOT_FOUND, 409: {"description": "An ingestion job is active for this source."}},
)
def delete_source(
    source_id: str,
    request: Request,
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _admin: User = Depends(require_roles(UserRole.ADMIN)),
    container=Depends(get_container),
) -> SourceDeletedResponse:
    try:
        result = container.source_service.delete_source(
            tenant_ctx.tenant_id,
            source_id,
            user_id=tenant_ctx.user_id,
            ip_address=request.client.host if request.client else None,
        )
    except SourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Source not found in your workspace.") from exc
    except JobConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"message": str(exc), "active_job_id": exc.active_job_id},
        ) from exc
    return SourceDeletedResponse(**result)
