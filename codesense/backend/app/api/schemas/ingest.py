"""Pydantic v2 DTOs for asynchronous ingestion endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.db.models import IngestionJob, JobStatus, SourceType


class RepoIngestRequest(BaseModel):
    repo_url: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description="HTTPS URL of the repository, e.g. https://github.com/owner/repo",
        examples=["https://github.com/tiangolo/fastapi"],
    )
    branch: Optional[str] = Field(default=None, max_length=200, description="Branch to index (default: remote HEAD).")
    name: Optional[str] = Field(default=None, max_length=200, description="Display name (default: owner/repo).")


class IngestJobAccepted(BaseModel):
    job_id: str
    source_id: str
    status: JobStatus
    progress: int
    message: str
    created_source: bool = Field(description="False when an existing source with the same URI was re-indexed.")
    status_url: str


class IngestionJobResponse(BaseModel):
    id: str
    tenant_id: str
    source_id: Optional[str]
    source_type: SourceType
    target_uri: str
    status: JobStatus
    progress: int
    message: str
    error_detail: Optional[str] = None
    created_by: Optional[str] = None
    stats: Dict[str, Any] = Field(default_factory=dict)
    retry_count: int = 0
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_job(cls, job: IngestionJob) -> "IngestionJobResponse":
        return cls(**job.model_dump(exclude={"config"}))


class IngestionJobListResponse(BaseModel):
    tenant_id: str
    jobs: List[IngestionJobResponse]
    total: int
