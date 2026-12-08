"""
Multi-turn QueryRewriter and code-aware query expander.

Rewrites conversational follow-up queries ("what about its callers?") into standalone queries
using STM rolling summary, recent turns, and recently cited files/symbols. Uses an external
LLM when configured, with a deterministic coreference heuristic fallback for offline/test mode.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.monitoring.structured_logger import get_logger
from app.plugins.interfaces import ILLMProvider
from app.plugins.keyword_search.tokenizer import code_tokenize

logger = get_logger(__name__)

_FOLLOWUP_RE = re.compile(
    r"\b(it|its|they|them|their|that|this|those|these|above|previous|same|callers|there)\b",
    re.IGNORECASE,
)
_BACKTICK_SYMBOL_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_./:-]*)`")
_QUALIFIED_ID_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*)\b")
_SNAKE_OR_CAMEL_RE = re.compile(
    r"\b([a-z]+_[a-z0-9_]+|[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-z]{2,}[0-9]*)\b"
)


@dataclass
class RewrittenQuery:
    original: str
    rewritten: str
    was_rewritten: bool = False
    resolved_entity: Optional[str] = None
    expansions: List[str] = field(default_factory=list)


class QueryRewriter:
    """Rewrites follow-up queries into standalone form and generates code identifier expansions."""

    def __init__(self, llm_provider: Optional[ILLMProvider] = None):
        self.llm = llm_provider

    def rewrite(
        self,
        question: str,
        *,
        rolling_summary: str = "",
        recent_messages: Optional[List[Dict[str, Any]]] = None,
    ) -> RewrittenQuery:
        cleaned = (question or "").strip()
        recent = recent_messages or []
        expansions = self.expand_terms(cleaned)

        needs_rewrite = bool(recent or rolling_summary) and self._looks_like_followup(cleaned)
        if not needs_rewrite:
            return RewrittenQuery(
                original=cleaned,
                rewritten=cleaned,
                was_rewritten=False,
                expansions=expansions,
            )

        # Optional LLM rewrite only when a real external LLM provider is active
        if self.llm is not None and self.llm.get_active_provider() != "local_synthesizer":
            try:
                rewritten = self._llm_rewrite(cleaned, rolling_summary, recent)
                if rewritten and rewritten.strip():
                    return RewrittenQuery(
                        original=cleaned,
                        rewritten=rewritten.strip(),
                        was_rewritten=rewritten.strip().lower() != cleaned.lower(),
                        expansions=self.expand_terms(rewritten),
                    )
            except Exception as exc:
                logger.warning(
                    "LLM query rewrite failed; using deterministic heuristic",
                    extra={"error": str(exc)},
                )

        # Deterministic heuristic coreference resolution
        anchor = self._extract_anchor_entity(recent, rolling_summary)
        if not anchor:
            return RewrittenQuery(
                original=cleaned,
                rewritten=cleaned,
                was_rewritten=False,
                expansions=expansions,
            )

        rewritten = self._apply_heuristic_rewrite(cleaned, anchor)
        return RewrittenQuery(
            original=cleaned,
            rewritten=rewritten,
            was_rewritten=rewritten != cleaned,
            resolved_entity=anchor,
            expansions=self.expand_terms(rewritten),
        )

    @staticmethod
    def expand_terms(query: str) -> List[str]:
        """Generate deduplicated code-aware sub-tokens (camelCase/snake_case splits)."""
        raw_words = {w.lower() for w in re.findall(r"[A-Za-z0-9_]+", query or "")}
        tokens = code_tokenize(query or "")
        expansions: List[str] = []
        seen = set()
        for tok in tokens:
            if tok not in seen and (tok not in raw_words or "_" in tok):
                seen.add(tok)
                expansions.append(tok)
        return expansions[:15]

    @staticmethod
    def _looks_like_followup(question: str) -> bool:
        if _FOLLOWUP_RE.search(question):
            return True
        words = question.split()
        if len(words) <= 5 and question.lower().startswith(("what about", "and ", "how about", "why ", "where ")):
            return True
        return False

    @staticmethod
    def _extract_anchor_entity(recent_messages: List[Dict[str, Any]], rolling_summary: str) -> Optional[str]:
        """Find the most recent concrete symbol or file mentioned in turns or citations."""
        for msg in reversed(recent_messages):
            # 1. Prefer symbols / files explicitly cited in the last assistant turn
            citations = msg.get("citations") or []
            for cit in citations:
                scope = cit.get("scope") or ""
                if scope and scope != "module":
                    return scope.split("(")[0].replace("def ", "").replace("class ", "").strip()
            # 2. Check backticked symbols or qualified names in message text
            content = msg.get("content") or ""
            for regex in (_BACKTICK_SYMBOL_RE, _QUALIFIED_ID_RE, _SNAKE_OR_CAMEL_RE):
                m = regex.search(content)
                if m:
                    return m.group(1)
            # 3. Fall back to cited file_path
            if citations and citations[0].get("file_path"):
                return citations[0]["file_path"]

        if rolling_summary:
            for regex in (_BACKTICK_SYMBOL_RE, _QUALIFIED_ID_RE, _SNAKE_OR_CAMEL_RE):
                m = regex.search(rolling_summary)
                if m:
                    return m.group(1)
        return None

    @staticmethod
    def _apply_heuristic_rewrite(question: str, anchor: str) -> str:
        # Replace possessive pronouns ("its callers" -> "format_name's callers" / "callers of format_name")
        if re.search(r"\bits\b", question, re.IGNORECASE):
            return re.sub(r"\bits\b", f"{anchor}'s", question, count=1, flags=re.IGNORECASE)
        if re.search(r"\b(it|that|this)\b", question, re.IGNORECASE):
            return re.sub(r"\b(it|that|this)\b", anchor, question, count=1, flags=re.IGNORECASE)
        return f"{question} (regarding {anchor})"

    def _llm_rewrite(
        self,
        question: str,
        rolling_summary: str,
        recent_messages: List[Dict[str, Any]],
    ) -> str:
        history_lines = []
        if rolling_summary:
            history_lines.append(f"Summary: {rolling_summary}")
        for m in recent_messages[-4:]:
            history_lines.append(f"{m.get('role', 'user')}: {(m.get('content') or '')[:300]}")
        prompt = (
            "Rewrite the follow-up question into a concise standalone technical question using the "
            "conversation context. Output ONLY the rewritten question.\n\n"
            f"Conversation:\n{chr(10).join(history_lines)}\n\n"
            f"Follow-up: {question}"
        )
        return self.llm.complete(  # type: ignore[union-attr]
            "You rewrite conversational codebase questions into standalone queries.",
            prompt,
            temperature=0.0,
        )
