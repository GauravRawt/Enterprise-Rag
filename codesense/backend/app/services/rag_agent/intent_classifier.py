"""
IntentClassifier: classifies user queries into one of five structured intents:
- `symbol_lookup`
- `architecture_dependency`
- `code_explanation`
- `doc_qa`
- `comparative_multi_hop`

Uses deterministic graph + lexical signals by default so routing is fast, transparent, and
100% testable without external API keys. Supports an optional LLM classifier fallback.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

from app.db.repositories import DocumentRepository
from app.plugins.interfaces import ILLMProvider
from app.plugins.keyword_search.tokenizer import STOP_WORDS
from app.services.retrieval.graph_retriever import GraphRetriever

IntentType = Literal[
    "symbol_lookup",
    "architecture_dependency",
    "code_explanation",
    "doc_qa",
    "comparative_multi_hop",
]

_COMPARISON_RE = re.compile(
    r"\b(compare|comparison|difference\s+between|differences\s+between|versus|vs\.?|contrast)\b",
    re.IGNORECASE,
)
_DEPENDENCY_RE = re.compile(
    r"\b(what\s+calls|who\s+calls|callers?\s+of|called\s+by|depends\s+on|dependents?\s+of|"
    r"what\s+imports|who\s+imports|imports?\s+of|who\s+uses|used\s+by|inherits\s+from|"
    r"subclasses\s+of|dependency\s+graph|call\s+graph)\b",
    re.IGNORECASE,
)
_SYMBOL_LOOKUP_RE = re.compile(
    r"\b(where\s+is\b.*\bdefined|where\s+is\b.*\bdeclared|definition\s+of|find\s+symbol|"
    r"locate\s+(?:class|function|method|symbol)?|signature\s+of|which\s+file\s+defines)\b",
    re.IGNORECASE,
)
_DOC_QA_RE = re.compile(
    r"\b(readme|documentation|docs?\b|setup|install(?:ation)?|getting\s+started|"
    r"architecture\s+doc|prd|pdf|manual|guide|say\s+about|section\b|changelog|license)\b",
    re.IGNORECASE,
)
_EXPLANATION_RE = re.compile(
    r"\b(explain|how\s+does|how\s+do|walk\s+through|what\s+does|describe|overview\s+of|summarize)\b",
    re.IGNORECASE,
)

_BACKTICK_RE = re.compile(r"`([^`]+)`")
_QUALIFIED_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*)\b")
_FILE_PATH_RE = re.compile(r"\b([A-Za-z0-9_./-]+\.(?:py|ts|tsx|js|jsx|md|txt|pdf|go|rs|java))\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\b")

_QUERY_NOISE_WORDS = STOP_WORDS | {
    "about", "all", "between", "call", "called", "caller", "callers", "calls", "class",
    "code", "compare", "contrast", "define", "defined", "definition", "depend", "dependents",
    "depends", "describe", "difference", "differences", "doc", "docs", "document", "explain",
    "file", "find", "function", "guide", "import", "imports", "install", "locate", "method",
    "module", "overview", "readme", "say", "says", "section", "setup", "show", "symbol",
    "tell", "use", "used", "uses", "using", "versus", "vs", "walk", "work", "works",
}


@dataclass
class IntentResult:
    intent: IntentType
    confidence: float
    signals: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent,
            "confidence": round(self.confidence, 4),
            "signals": self.signals,
        }


def extract_candidate_entities(question: str) -> List[str]:
    """Extract ordered, deduplicated code symbols, qualified names, file paths, and key nouns."""
    candidates: List[str] = []
    seen = set()

    def _add(val: str) -> None:
        cleaned = val.strip().strip("`'\"(),;:?!")
        if cleaned and cleaned.lower() not in seen and cleaned.lower() not in _QUERY_NOISE_WORDS:
            seen.add(cleaned.lower())
            candidates.append(cleaned)

    for rx in (_BACKTICK_RE, _FILE_PATH_RE, _QUALIFIED_RE):
        for m in rx.finditer(question or ""):
            _add(m.group(1))

    for m in _TOKEN_RE.finditer(question or ""):
        word = m.group(1)
        if word.lower() not in _QUERY_NOISE_WORDS:
            _add(word)

    return candidates


class IntentClassifier:
    """Rule-based intent classifier enriched with live Knowledge Graph symbol resolution."""

    def __init__(
        self,
        graph_retriever: GraphRetriever,
        document_repo: Optional[DocumentRepository] = None,
        llm_provider: Optional[ILLMProvider] = None,
    ):
        self.graph_retriever = graph_retriever
        self.document_repo = document_repo
        self.llm = llm_provider

    def classify(
        self,
        tenant_id: str,
        source_id: str,
        question: str,
    ) -> IntentResult:
        q = (question or "").strip()
        candidates = extract_candidate_entities(q)

        matched_nodes: List[Dict[str, Any]] = []
        matched_entities: List[str] = []
        seen_node_ids = set()

        for cand in candidates[:10]:
            hits = self.graph_retriever.search(tenant_id, source_id, cand, limit=5)
            # Only treat exact name/qualname/path/module matches as strong entity signals
            exact = [
                n
                for n in hits
                if cand.lower()
                in (
                    (n.get("name") or "").lower(),
                    (n.get("properties", {}).get("qualname") or "").lower(),
                    (n.get("file_path") or "").lower(),
                    (n.get("properties", {}).get("module") or "").lower(),
                )
            ]
            for node in exact:
                if node["id"] not in seen_node_ids:
                    seen_node_ids.add(node["id"])
                    matched_nodes.append(node)
                    if cand not in matched_entities:
                        matched_entities.append(cand)

        dominant_doc_type = self._dominant_doc_type(tenant_id, source_id)

        has_comparison = bool(_COMPARISON_RE.search(q))
        has_dependency = bool(_DEPENDENCY_RE.search(q))
        has_symbol_lookup = bool(_SYMBOL_LOOKUP_RE.search(q))
        has_doc_qa = bool(_DOC_QA_RE.search(q))
        has_explanation = bool(_EXPLANATION_RE.search(q))

        signals: Dict[str, Any] = {
            "candidate_entities": candidates[:8],
            "matched_entities": matched_entities,
            "matched_node_ids": [n["id"] for n in matched_nodes[:8]],
            "dominant_doc_type": dominant_doc_type,
            "patterns": {
                "comparison": has_comparison,
                "dependency": has_dependency,
                "symbol_lookup": has_symbol_lookup,
                "doc_qa": has_doc_qa,
                "explanation": has_explanation,
            },
        }

        # Deterministic precedence order
        if has_comparison:
            return IntentResult("comparative_multi_hop", 0.92, signals)

        if has_dependency:
            return IntentResult("architecture_dependency", 0.93, signals)

        if has_symbol_lookup:
            conf = 0.94 if matched_nodes else 0.82
            return IntentResult("symbol_lookup", conf, signals)

        if has_doc_qa:
            return IntentResult("doc_qa", 0.90, signals)

        if has_explanation:
            if dominant_doc_type == "document" and not matched_nodes:
                return IntentResult("doc_qa", 0.78, signals)
            return IntentResult("code_explanation", 0.88 if matched_nodes else 0.78, signals)

        if dominant_doc_type == "document" and not matched_nodes:
            return IntentResult("doc_qa", 0.75, signals)

        # Short query naming a single known symbol -> symbol_lookup
        if matched_nodes and len(q.split()) <= 4:
            return IntentResult("symbol_lookup", 0.80, signals)

        return IntentResult("code_explanation", 0.70, signals)

    def _dominant_doc_type(self, tenant_id: str, source_id: str) -> str:
        if self.document_repo is None:
            return "code"
        docs = self.document_repo.list_by_source(tenant_id, source_id)
        if not docs:
            return "code"
        doc_count = sum(1 for d in docs if (d.metadata or {}).get("doc_type") == "document")
        return "document" if doc_count > len(docs) / 2 else "code"
