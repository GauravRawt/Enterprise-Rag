"""Pydantic v2 schemas for chat sessions (STM) and long-term memory (LTM)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class CreateSessionRequest(BaseModel):
    source_id: Optional[str] = Field(default=None, description="Optional source ID associated with this chat session.")
    title: str = Field(default="New Chat", min_length=1, max_length=160, description="Session title.")


class ChatSessionResponse(BaseModel):
    id: str
    tenant_id: str
    user_id: str
    source_id: Optional[str] = None
    title: str
    rolling_summary: str
    turn_count: int
    created_at: datetime
    updated_at: datetime


class ChatSessionListResponse(BaseModel):
    sessions: List[ChatSessionResponse]
    total: int


class ChatMessageResponse(BaseModel):
    id: str
    session_id: str
    role: str
    content: str
    citations: List[Dict[str, Any]]
    metadata: Dict[str, Any]
    created_at: datetime


class ChatSessionDetailResponse(BaseModel):
    session: ChatSessionResponse
    messages: List[ChatMessageResponse]


class LongTermMemoryResponse(BaseModel):
    id: str
    tenant_id: str
    user_id: str
    memory_key: str
    memory_value: str
    category: str
    confidence: float
    updated_at: datetime


class LongTermMemoryListResponse(BaseModel):
    memories: List[LongTermMemoryResponse]
    total: int
