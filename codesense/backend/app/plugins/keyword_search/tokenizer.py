"""
Code-aware tokenizer (refactored from v2.0 `retrieval/bm25_search.code_tokenize`).

Emits each identifier lower-cased plus its camelCase / PascalCase / snake_case sub-tokens, so a
query for "user repository" matches `UserRepository` and `user_repository`.

v3.0 changes: proper term frequencies (v2 de-duplicated sub-tokens against the whole token list,
which was O(n^2) and distorted BM25 tf), and a small English stop-word list so natural-language
questions ("how does the ...") do not dilute scores.
"""

from __future__ import annotations

import re
from typing import List

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_RE = re.compile(r"[A-Z]?[a-z0-9]+|[A-Z]+(?=[A-Z][a-z0-9]|\b|$)")

STOP_WORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "how",
        "i", "in", "is", "it", "me", "of", "on", "or", "so", "that", "the", "this", "to", "was",
        "what", "when", "where", "which", "who", "why", "will", "with", "you", "your",
    }
)


def code_tokenize(text: str) -> List[str]:
    tokens: List[str] = []
    for word in _WORD_RE.findall(text or ""):
        lower = word.lower()
        if lower not in STOP_WORDS:
            tokens.append(lower)
        parts: List[str] = []
        if "_" in word:
            for seg in word.split("_"):
                parts.extend(_CAMEL_RE.findall(seg) or [seg])
        else:
            parts = _CAMEL_RE.findall(word)
        if len(parts) > 1:
            for part in parts:
                p = part.lower()
                if len(p) > 1 and p != lower and p not in STOP_WORDS:
                    tokens.append(p)
    return tokens
