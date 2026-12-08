"""
Short-Term Memory (STM) service persisted in `chat_sessions` and `chat_messages`.

- Strictly scoped by `(tenant_id, user_id)` — users cannot read or mutate other users' sessions.
- Sliding window of the most recent `STM_WINDOW_TURNS` turns.
- When `turn_count > STM_COMPACTION_THRESHOLD`, older turns outside the sliding window are
  compacted into `chat_sessions.rolling_summary` (LLM when external provider active, else a
  deterministic extractive summary of prior questions and cited files/symbols).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from app.config import Settings
from app.db.models import ChatMessage, ChatSession
from app.db.repositories import ChatMessageRepository, ChatSessionRepository
from app.monitoring.structured_logger import get_logger
from app.plugins.interfaces import ILLMProvider

logger = get_logger(__name__)


@dataclass
class STMWindow:
    session: ChatSession
    rolling_summary: str
    recent_messages: List[Dict[str, Any]]
    formatted_turns: str


class STMService:
    """Persistent short-term conversational memory with sliding window & compaction."""

    def __init__(
        self,
        settings: Settings,
        session_repo: ChatSessionRepository,
        message_repo: ChatMessageRepository,
        llm_provider: Optional[ILLMProvider] = None,
    ):
        self.settings = settings
        self.session_repo = session_repo
        self.message_repo = message_repo
        self.llm = llm_provider

    def create_session(
        self,
        tenant_id: str,
        user_id: str,
        *,
        source_id: Optional[str] = None,
        title: str = "New Chat",
    ) -> ChatSession:
        return self.session_repo.create(
            tenant_id=tenant_id,
            user_id=user_id,
            source_id=source_id,
            title=title,
        )

    def get_session(self, tenant_id: str, user_id: str, session_id: str) -> Optional[ChatSession]:
        return self.session_repo.get(tenant_id=tenant_id, user_id=user_id, session_id=session_id)

    def list_sessions(self, tenant_id: str, user_id: str, limit: int = 50) -> List[ChatSession]:
        return self.session_repo.list_by_user(tenant_id=tenant_id, user_id=user_id, limit=limit)

    def delete_session(self, tenant_id: str, user_id: str, session_id: str) -> bool:
        return self.session_repo.delete(tenant_id=tenant_id, user_id=user_id, session_id=session_id)

    def get_session_messages(
        self, tenant_id: str, user_id: str, session_id: str
    ) -> Optional[List[ChatMessage]]:
        session = self.get_session(tenant_id, user_id, session_id)
        if session is None:
            return None
        return self.message_repo.list_by_session(tenant_id=tenant_id, session_id=session_id)

    def get_window(self, tenant_id: str, user_id: str, session_id: str) -> Optional[STMWindow]:
        session = self.get_session(tenant_id, user_id, session_id)
        if session is None:
            return None
        all_messages = self.message_repo.list_by_session(tenant_id=tenant_id, session_id=session_id)
        max_msgs = self.settings.stm_window_turns * 2
        window_msgs = all_messages[-max_msgs:] if max_msgs > 0 else []

        serialized = [
            {
                "role": m.role,
                "content": m.content,
                "citations": m.citations,
            }
            for m in window_msgs
        ]
        lines = []
        for m in window_msgs:
            label = "User" if m.role == "user" else "Assistant"
            lines.append(f"{label}: {m.content}")
        return STMWindow(
            session=session,
            rolling_summary=session.rolling_summary,
            recent_messages=serialized,
            formatted_turns="\n".join(lines),
        )

    def record_turn(
        self,
        tenant_id: str,
        user_id: str,
        session_id: str,
        *,
        user_message: str,
        assistant_message: str,
        citations: Optional[List[Dict[str, Any]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        source_id: Optional[str] = None,
    ) -> Optional[ChatSession]:
        session = self.get_session(tenant_id, user_id, session_id)
        if session is None:
            return None

        self.message_repo.add(
            tenant_id=tenant_id,
            session_id=session_id,
            role="user",
            content=user_message,
        )
        self.message_repo.add(
            tenant_id=tenant_id,
            session_id=session_id,
            role="assistant",
            content=assistant_message,
            citations=citations or [],
            metadata=metadata or {},
        )

        new_turn_count = session.turn_count + 1
        new_title = session.title
        if session.turn_count == 0 and session.title == "New Chat" and user_message.strip():
            new_title = user_message.strip()[:80]

        rolling_summary = session.rolling_summary
        if new_turn_count > self.settings.stm_compaction_threshold:
            all_messages = self.message_repo.list_by_session(tenant_id=tenant_id, session_id=session_id)
            window_size = self.settings.stm_window_turns * 2
            older_messages = all_messages[:-window_size] if len(all_messages) > window_size else []
            if older_messages:
                rolling_summary = self._compact(session.rolling_summary, older_messages)

        return self.session_repo.update(
            tenant_id=tenant_id,
            user_id=user_id,
            session_id=session_id,
            rolling_summary=rolling_summary,
            turn_count=new_turn_count,
            title=new_title,
            source_id=source_id or session.source_id,
        )

    def _compact(self, existing_summary: str, older_messages: List[ChatMessage]) -> str:
        if self.llm is not None and self.llm.get_active_provider() != "local_synthesizer":
            try:
                transcript = "\n".join(
                    f"{m.role}: {m.content[:240]}" for m in older_messages[-16:]
                )
                prompt = (
                    f"Existing summary:\n{existing_summary or 'None'}\n\n"
                    f"Older turns to fold into the rolling summary:\n{transcript}\n\n"
                    "Produce a concise technical summary preserving key questions, symbols, and file paths."
                )
                result = self.llm.complete(
                    "You summarize multi-turn codebase Q&A conversations concisely.",
                    prompt,
                    temperature=0.0,
                )
                if result and result.strip():
                    return result.strip()[:1200]
            except Exception as exc:
                logger.warning(
                    "LLM STM compaction failed; using deterministic extractive compaction",
                    extra={"error": str(exc)},
                )

        # Deterministic extractive compaction
        questions: List[str] = []
        cited_refs: List[str] = []
        seen_refs = set()
        for msg in older_messages:
            if msg.role == "user":
                q = msg.content.strip().replace("\n", " ")[:120]
                if q and q not in questions:
                    questions.append(q)
            else:
                for cit in msg.citations or []:
                    fp = cit.get("file_path")
                    scope = cit.get("scope")
                    ref = f"{fp} ({scope})" if fp and scope and scope != "module" else (fp or "")
                    if ref and ref not in seen_refs:
                        seen_refs.add(ref)
                        cited_refs.append(ref)

        parts: List[str] = []
        if questions:
            parts.append("Prior topics: " + "; ".join(questions[-8:]))
        if cited_refs:
            parts.append("Referenced files/symbols: " + ", ".join(cited_refs[:12]))
        return " | ".join(parts)[:1200]
