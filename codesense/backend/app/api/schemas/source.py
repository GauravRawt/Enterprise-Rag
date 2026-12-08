"""Pydantic v2 DTOs for data source endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.api.schemas.ingest import IngestionJobResponse
from app.db.models import DataSource, DocumentRecord, SourceType


class SourceResponse(BaseModel):
    id: str
    tenant_id: str
    name: str
    source_type: SourceType
    uri: str
    status: str
    file_count: int
    chunk_count: int
    symbol_count: int
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_source(cls, source: DataSource) -> "SourceResponse":
        return cls(**source.model_dump())


class SourceListResponse(BaseModel):
    tenant_id: str
    sources: List[SourceResponse]
    total: int


class DocumentResponse(BaseModel):
    id: str
    path: str
    language: str
    content_hash: str
    char_count: int
    chunk_count: int
    updated_at: datetime

    @classmethod
    def from_record(cls, rec: DocumentRecord) -> "DocumentResponse":
        return cls(**rec.model_dump(include=set(cls.model_fields)))


class SourceDetailResponse(SourceResponse):
    latest_job: Optional[IngestionJobResponse] = None
    graph: Dict[str, Any] = Field(default_factory=dict)


class SourceDocumentsResponse(BaseModel):
    source_id: str
    documents: List[DocumentResponse]
    total: int


class SourceDeletedResponse(BaseModel):
    source_id: str
    deleted: Dict[str, Any]
