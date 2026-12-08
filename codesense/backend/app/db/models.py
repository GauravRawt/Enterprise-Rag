"""Pydantic v2 domain models representing PostgreSQL + pgvector tables."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class UserRole(str, Enum):
    ADMIN = "admin"
    DEVELOPER = "developer"
    VIEWER = "viewer"


class SourceType(str, Enum):
    GITHUB_REPO = "github_repo"
    DOCUMENT_UPLOAD = "document_upload"


class JobStatus(str, Enum):
    QUEUED = "QUEUED"
    FETCHING = "FETCHING"
    PARSING = "PARSING"
    INDEXING_VECTOR = "INDEXING_VECTOR"
    INDEXING_GRAPH = "INDEXING_GRAPH"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class SourceStatus(str, Enum):
    PENDING = "pending"
    INDEXING = "indexing"
    READY = "ready"
    FAILED = "failed"
    DELETING = "deleting"


TERMINAL_JOB_STATUSES = frozenset({JobStatus.COMPLETED, JobStatus.FAILED})


class Tenant(BaseModel):
    id: str
    name: str
    slug: str
    is_active: bool = True
    created_at: datetime = Field(default_factory=utc_now)


class User(BaseModel):
    id: str
    tenant_id: str
    email: str
    full_name: str
    role: UserRole = UserRole.VIEWER
    password_hash: str
    is_active: bool = True
    created_at: datetime = Field(default_factory=utc_now)


class DataSource(BaseModel):
    id: str
    tenant_id: str
    name: str
    source_type: SourceType
    uri: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    file_count: int = 0
    chunk_count: int = 0
    symbol_count: int = 0
    status: str = "ready"
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class DocumentRecord(BaseModel):
    id: str
    tenant_id: str
    source_id: str
    path: str
    content_hash: str
    language: str = "text"
    char_count: int = 0
    chunk_count: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)
    updated_at: datetime = Field(default_factory=utc_now)


class DocumentChunk(BaseModel):
    id: str
    tenant_id: str
    source_id: str
    document_id: str
    file_path: str
    chunk_index: int
    start_line: int = 1
    end_line: int = 1
    scope: str = "module"
    language: str = "text"
    content: str
    contextualized_content: str
    embedding: Optional[List[float]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class IngestionJob(BaseModel):
    id: str
    tenant_id: str
    source_id: Optional[str] = None
    source_type: SourceType
    target_uri: str
    status: JobStatus = JobStatus.QUEUED
    progress: int = 0
    message: str = ""
    error_detail: Optional[str] = None
    created_by: Optional[str] = None
    config: Dict[str, Any] = Field(default_factory=dict)
    stats: Dict[str, Any] = Field(default_factory=dict)
    retry_count: int = 0
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_JOB_STATUSES


class CanonicalDocument(BaseModel):
    """Source-agnostic normalized document emitted by every `ISourceAdapter`."""

    path: str
    content: str
    language: str = "text"
    doc_type: Literal["code", "document"] = "code"
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.content.encode("utf-8", errors="replace")).hexdigest()


class SourceFetchResult(BaseModel):
    """Full current document set of a source plus source-level metadata (commit, ecosystem, ...)."""

    documents: List[CanonicalDocument] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    skipped: List[Dict[str, str]] = Field(default_factory=list)


class GraphNodeType(str, Enum):
    SOURCE = "Source"
    FILE = "File"
    MODULE = "Module"
    CLASS = "Class"
    FUNCTION = "Function"
    DOC_SECTION = "DocSection"


class GraphEdgeType(str, Enum):
    CONTAINS = "CONTAINS"
    IMPORTS = "IMPORTS"
    CALLS = "CALLS"
    INHERITS = "INHERITS"
    NEXT_CHUNK = "NEXT_CHUNK"


class GraphNode(BaseModel):
    node_id: str
    node_type: GraphNodeType
    name: str
    file_path: Optional[str] = None
    start_line: Optional[int] = None
    end_line: Optional[int] = None
    properties: Dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    src: str
    dst: str
    edge_type: GraphEdgeType
    properties: Dict[str, Any] = Field(default_factory=dict)


class ChatSession(BaseModel):
    id: str
    tenant_id: str
    user_id: str
    source_id: Optional[str] = None
    title: str = "New Chat"
    rolling_summary: str = ""
    turn_count: int = 0
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class ChatMessage(BaseModel):
    id: str
    tenant_id: str
    session_id: str
    role: str
    content: str
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class LongTermMemory(BaseModel):
    id: str
    tenant_id: str
    user_id: str
    memory_key: str
    memory_value: str
    category: str = "preference"
    confidence: float = 1.0
    updated_at: datetime = Field(default_factory=utc_now)


class SemanticCacheEntry(BaseModel):
    id: str
    tenant_id: str
    source_id: str
    query_text: str
    query_embedding: List[float]
    response_payload: Dict[str, Any]
    hit_count: int = 0
    created_at: datetime = Field(default_factory=utc_now)


class AuditLog(BaseModel):
    id: str
    tenant_id: Optional[str] = None
    user_id: Optional[str] = None
    action: str
    resource_type: Optional[str] = None
    resource_id: Optional[str] = None
    status: str = "success"
    correlation_id: Optional[str] = None
    ip_address: Optional[str] = None
    details: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class QueryMetric(BaseModel):
    id: str
    tenant_id: str
    user_id: Optional[str] = None
    source_id: Optional[str] = None
    intent: Optional[str] = None
    strategy: Optional[str] = None
    provider: Optional[str] = None
    cache_hit: bool = False
    grounding_score: Optional[float] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0
    created_at: datetime = Field(default_factory=utc_now)
