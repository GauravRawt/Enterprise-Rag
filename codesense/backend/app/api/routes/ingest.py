"""Asynchronous multi-source ingestion routes (GitHub repositories and document uploads)."""

from __future__ import annotations

import uuid
from typing import List, Optional, Tuple

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app.api.middleware.auth import get_container, require_roles
from app.api.middleware.tenant_context import TenantContext, get_tenant_context
from app.api.schemas.ingest import (
    IngestionJobListResponse,
    IngestionJobResponse,
    IngestJobAccepted,
    RepoIngestRequest,
)
from app.db.models import IngestionJob, SourceStatus, SourceType, User, UserRole
from app.services.ingestion.job_manager import JobConflictError, JobStateError

router = APIRouter(prefix="/ingest", tags=["Ingestion"])

_ERROR_RESPONSES = {
    403: {"description": "Role not permitted (viewers cannot ingest)."},
    409: {"description": "An ingestion job is already active for this source."},
    422: {"description": "Invalid source configuration."},
}


def _client_ip(request: Request) -> Optional[str]:
    return request.client.host if request.client else None


def _accepted(job: IngestionJob, created_source: bool) -> IngestJobAccepted:
    return IngestJobAccepted(
        job_id=job.id,
        source_id=job.source_id or "",
        status=job.status,
        progress=job.progress,
        message=job.message,
        created_source=created_source,
        status_url=f"/api/v1/ingest/jobs/{job.id}",
    )


def _conflict(exc: JobConflictError) -> HTTPException:
    detail = {"message": str(exc), "active_job_id": exc.active_job_id}
    return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=detail)


@router.post(
    "/repo",
    response_model=IngestJobAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Queue a GitHub repository for ingestion (Developer/Admin)",
    description=(
        "Validates the repository URL and returns `202 Accepted` with a `job_id` immediately. "
        "Cloning, chunking, pgvector embedding, BM25 and knowledge-graph indexing run in the background; "
        "poll `status_url`. Re-submitting the same URL re-indexes the existing source incrementally "
        "(unchanged files are skipped by SHA-256 hash)."
    ),
    responses=_ERROR_RESPONSES,
)
def ingest_repo(
    payload: RepoIngestRequest,
    request: Request,
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _user: User = Depends(require_roles(UserRole.DEVELOPER, UserRole.ADMIN)),
    container=Depends(get_container),
) -> IngestJobAccepted:
    adapter = container.plugins.get("source_adapter", SourceType.GITHUB_REPO.value)
    try:
        config = adapter.validate_config(payload.model_dump(exclude={"name"}))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    source, created = container.source_service.get_or_create(
        tenant_ctx.tenant_id,
        SourceType.GITHUB_REPO,
        config["repo_url"],
        payload.name or adapter.default_name(config["repo_url"]),
    )
    try:
        job = container.job_manager.enqueue(source=source, config=config, created_by=tenant_ctx.user_id)
    except JobConflictError as exc:
        raise _conflict(exc) from exc

    container.audit_service.record(
        "ingestion.queued",
        tenant_id=tenant_ctx.tenant_id,
        user_id=tenant_ctx.user_id,
        resource_type="data_source",
        resource_id=source.id,
        ip_address=_client_ip(request),
        details={"job_id": job.id, "source_type": "github_repo", "uri": config["repo_url"], "branch": config["branch"]},
    )
    return _accepted(job, created)


def _queue_upload(
    container,
    tenant_ctx: TenantContext,
    files: List[Tuple[str, bytes]],
    source_id: Optional[str],
    name: Optional[str],
    ip: Optional[str],
) -> IngestJobAccepted:
    adapter = container.plugins.get("source_adapter", SourceType.DOCUMENT_UPLOAD.value)
    try:
        cleaned = adapter.validate_uploads(files)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    filenames = [n for n, _ in cleaned]

    created = False
    with container.job_manager.lock:
        if source_id:
            source = container.source_repo.get_by_id(tenant_ctx.tenant_id, source_id)
            if source is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Source not found in your workspace.")
            if source.source_type != SourceType.DOCUMENT_UPLOAD:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="Files can only be added to a document_upload source.",
                )
            active = container.job_repo.get_active_for_source(tenant_ctx.tenant_id, source.id)
            if active:
                raise _conflict(JobConflictError(f"Job {active.id} is {active.status.value}.", active.id))
        else:
            new_id = f"src_{uuid.uuid4().hex[:12]}"
            source = container.source_repo.create(
                tenant_id=tenant_ctx.tenant_id,
                name=name or (filenames[0] if len(filenames) == 1 else f"{len(filenames)} documents"),
                source_type=SourceType.DOCUMENT_UPLOAD,
                uri=f"upload://{new_id}",
                source_id=new_id,
                status=SourceStatus.PENDING.value,
            )
            created = True
        adapter.save_uploads(tenant_ctx.tenant_id, source.id, cleaned)

    try:
        job = container.job_manager.enqueue(source=source, config={"files": filenames}, created_by=tenant_ctx.user_id)
    except JobConflictError as exc:
        raise _conflict(exc) from exc

    container.audit_service.record(
        "ingestion.queued",
        tenant_id=tenant_ctx.tenant_id,
        user_id=tenant_ctx.user_id,
        resource_type="data_source",
        resource_id=source.id,
        ip_address=ip,
        details={"job_id": job.id, "source_type": "document_upload", "files": filenames},
    )
    return _accepted(job, created)


@router.post(
    "/upload",
    response_model=IngestJobAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload PDF / Markdown / text documents for ingestion (Developer/Admin)",
    description=(
        "Multipart upload of one or more `.pdf`, `.md`, `.markdown` or `.txt` files. Creates a new "
        "`document_upload` source, or adds/replaces files in an existing one when `source_id` is given. "
        "Returns `202 Accepted` with a `job_id`; indexing runs in the background."
    ),
    responses={**_ERROR_RESPONSES, 404: {"description": "source_id not found"}, 413: {"description": "File too large"}},
)
async def ingest_upload(
    request: Request,
    files: List[UploadFile] = File(..., description="Files to ingest (.pdf, .md, .markdown, .txt)."),
    source_id: Optional[str] = Form(default=None, description="Existing document_upload source to add files to."),
    name: Optional[str] = Form(default=None, max_length=200, description="Display name for a new source."),
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _user: User = Depends(require_roles(UserRole.DEVELOPER, UserRole.ADMIN)),
    container=Depends(get_container),
) -> IngestJobAccepted:
    max_bytes = container.settings.max_upload_mb * 1024 * 1024
    raw: List[Tuple[str, bytes]] = []
    for upload in files:
        data = await upload.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File '{upload.filename}' exceeds the {container.settings.max_upload_mb} MB limit.",
            )
        raw.append((upload.filename or "", data))
    return await run_in_threadpool(_queue_upload, container, tenant_ctx, raw, source_id, name, _client_ip(request))


@router.get(
    "/jobs",
    response_model=IngestionJobListResponse,
    summary="List ingestion jobs in the current workspace",
    description="Most recent first, optionally filtered by `source_id`. Strictly tenant-scoped.",
)
def list_jobs(
    limit: int = Query(default=50, ge=1, le=200),
    source_id: Optional[str] = Query(default=None),
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    container=Depends(get_container),
) -> IngestionJobListResponse:
    jobs = container.job_repo.list_by_tenant(tenant_ctx.tenant_id, limit=limit, source_id=source_id)
    return IngestionJobListResponse(
        tenant_id=tenant_ctx.tenant_id,
        jobs=[IngestionJobResponse.from_job(j) for j in jobs],
        total=len(jobs),
    )


@router.get(
    "/jobs/{job_id}",
    response_model=IngestionJobResponse,
    summary="Get ingestion job status and progress",
    description=(
        "Lifecycle: QUEUED -> FETCHING -> PARSING -> INDEXING_VECTOR -> INDEXING_GRAPH -> COMPLETED | FAILED. "
        "Jobs of other workspaces return 404."
    ),
    responses={404: {"description": "Job not found in your workspace."}},
)
def get_job(
    job_id: str,
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    container=Depends(get_container),
) -> IngestionJobResponse:
    job = container.job_repo.get(tenant_ctx.tenant_id, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found in your workspace.")
    return IngestionJobResponse.from_job(job)


@router.post(
    "/jobs/{job_id}/retry",
    response_model=IngestJobAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Retry a FAILED ingestion job (Developer/Admin)",
    description="Re-runs the job with its original configuration. Already indexed unchanged files are skipped.",
    responses={404: {"description": "Job not found."}, 409: {"description": "Job is not FAILED, or another job is active."}},
)
def retry_job(
    job_id: str,
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _user: User = Depends(require_roles(UserRole.DEVELOPER, UserRole.ADMIN)),
    container=Depends(get_container),
) -> IngestJobAccepted:
    try:
        job = container.job_manager.retry(tenant_ctx.tenant_id, job_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found in your workspace.") from exc
    except JobConflictError as exc:
        raise _conflict(exc) from exc
    except JobStateError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return _accepted(job, created_source=False)
