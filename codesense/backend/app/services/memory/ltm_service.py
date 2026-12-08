"""
Long-Term Memory (LTM) service persisted in `long_term_memories`.

- Strictly scoped by `(tenant_id, user_id)` with UNIQUE `(tenant_id, user_id, memory_key)`.
- Deterministic rule-based extraction of durable preferences & facts from user turns:
  - "I prefer ..." / "always ..." / "my team uses ..." / "we use ..."
  - Language / framework / explanation-style preferences
  - Frequently queried source/repository tracking
- Top-N relevance retrieval for prompt injection under the `ltm` token budget.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from app.config import Settings
from app.db.models import LongTermMemory
from app.db.repositories import LongTermMemoryRepository
from app.plugins.keyword_search.tokenizer import STOP_WORDS, code_tokenize

_PREF_PATTERNS: List[Tuple[str, str, re.Pattern]] = [
    (
        "preference",
        "pref",
        re.compile(
            r"\bi\s+prefer\s+([^.!?\n;]{3,140}?)(?=\s+\band\s+(?:always|please|i\s+prefer|we\s+use|my\s+team)|[.!?\n;]|$)",
            re.IGNORECASE,
        ),
    ),
    (
        "preference",
        "rule",
        re.compile(r"\b(?:please\s+)?always\s+([^.!?\n;]{3,140})", re.IGNORECASE),
    ),
    (
        "stack",
        "team_stack",
        re.compile(r"\b(?:my\s+team|we)\s+(?:use|uses|work\s+with)\s+([^.!?\n;]{3,140})", re.IGNORECASE),
    ),
    (
        "preference",
        "style",
        re.compile(
            r"\b(?:give\s+me|use|keep\s+answers?)\s+(concise|brief|detailed|step-by-step|code-first)\b",
            re.IGNORECASE,
        ),
    ),
]

_TECH_KEYWORDS = {
    "python", "typescript", "javascript", "fastapi", "postgres", "postgresql",
    "pgvector", "react", "docker", "rust", "golang", "java", "pytest",
}


def _normalize_key(prefix: str, value: str) -> str:
    tokens = [
        t
        for t in re.findall(r"[a-z0-9]+", value.lower())
        if len(t) > 1 and t not in STOP_WORDS
    ][:4]
    slug = "_".join(tokens) or "general"
    return f"{prefix}:{slug}"


class LTMService:
    """Extracts, persists, and retrieves durable tenant/user-scoped memories."""

    def __init__(self, settings: Settings, repo: LongTermMemoryRepository):
        self.settings = settings
        self.repo = repo

    def extract_and_upsert(
        self,
        tenant_id: str,
        user_id: str,
        user_message: str,
        *,
        source_name: Optional[str] = None,
    ) -> List[LongTermMemory]:
        """Extract durable facts/preferences from a user turn and upsert without duplicates."""
        text = (user_message or "").strip()
        if not text:
            return []

        saved: List[LongTermMemory] = []
        seen_keys = set()

        for category, prefix, pattern in _PREF_PATTERNS:
            for match in pattern.finditer(text):
                raw_val = match.group(1).strip(" ,;:")
                if not raw_val:
                    continue
                if prefix == "style":
                    key = "pref:response_style"
                    val = f"User prefers {raw_val.lower()} explanations"
                elif prefix == "team_stack":
                    key = "stack:team_tools"
                    val = f"Team uses {raw_val}"
                elif prefix == "rule":
                    key = _normalize_key("rule", raw_val)
                    val = f"Always {raw_val}"
                else:
                    key = _normalize_key("pref", raw_val)
                    val = f"User prefers {raw_val}"

                if key in seen_keys:
                    continue
                seen_keys.add(key)
                saved.append(
                    self.repo.upsert(
                        tenant_id=tenant_id,
                        user_id=user_id,
                        memory_key=key,
                        memory_value=val,
                        category=category,
                        confidence=0.95,
                    )
                )

        # Detect explicit tech stack preferences if user mentions preference + known tech
        lower = text.lower()
        if any(cue in lower for cue in ("prefer", "use ", "using ", "favorite", "stack")):
            found_tech = sorted(t for t in _TECH_KEYWORDS if re.search(rf"\b{re.escape(t)}\b", lower))
            if found_tech:
                key = "stack:technologies"
                if key not in seen_keys:
                    saved.append(
                        self.repo.upsert(
                            tenant_id=tenant_id,
                            user_id=user_id,
                            memory_key=key,
                            memory_value="Frequently uses: " + ", ".join(found_tech),
                            category="stack",
                            confidence=0.85,
                        )
                    )

        if source_name:
            saved.append(
                self.repo.upsert(
                    tenant_id=tenant_id,
                    user_id=user_id,
                    memory_key=f"repo:{_normalize_key('src', source_name)}",
                    memory_value=f"Works on source '{source_name}'",
                    category="workspace",
                    confidence=0.7,
                )
            )

        return saved

    def retrieve_relevant(
        self,
        tenant_id: str,
        user_id: str,
        query: str,
        *,
        max_items: Optional[int] = None,
    ) -> List[LongTermMemory]:
        """Rank stored memories by lexical overlap with `query` + preference priority + confidence."""
        limit = max_items or self.settings.ltm_max_items
        all_items = self.repo.list_by_user(tenant_id=tenant_id, user_id=user_id, limit=100)
        if not all_items:
            return []

        query_tokens = set(code_tokenize(query or ""))

        def _score(item: LongTermMemory) -> tuple[float, float]:
            mem_tokens = set(code_tokenize(f"{item.memory_key} {item.memory_value}"))
            overlap = len(query_tokens & mem_tokens)
            # Preferences and rules always receive a baseline boost so style preferences apply
            cat_boost = 0.5 if item.category in ("preference", "stack") else 0.1
            return (overlap + cat_boost + item.confidence * 0.2, item.updated_at.timestamp())

        ranked = sorted(all_items, key=_score, reverse=True)
        return ranked[:limit]

    @staticmethod
    def format_for_prompt(memories: List[LongTermMemory]) -> str:
        if not memories:
            return ""
        lines = [f"- [{m.category}] {m.memory_value}" for m in memories]
        return "\n".join(lines)

    def list_memories(self, tenant_id: str, user_id: str, limit: int = 100) -> List[LongTermMemory]:
        return self.repo.list_by_user(tenant_id=tenant_id, user_id=user_id, limit=limit)

    def delete_memory(self, tenant_id: str, user_id: str, memory_id: str) -> bool:
        return self.repo.delete(tenant_id=tenant_id, user_id=user_id, memory_id=memory_id)
