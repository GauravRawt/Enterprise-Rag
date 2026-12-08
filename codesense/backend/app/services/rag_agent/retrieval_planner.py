"""
RetrievalPlanner: table-driven mapping from classified intent + signals to an executable
`RetrievalPlan` (`vector_only`, `hybrid`, `graph_first`, or `hybrid_plus_graph`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

from app.config import Settings
from app.services.rag_agent.intent_classifier import IntentResult, IntentType
from app.services.retrieval.query_rewriter import QueryRewriter

StrategyType = Literal["vector_only", "hybrid", "graph_first", "hybrid_plus_graph"]

VALID_STRATEGIES = frozenset({"vector_only", "hybrid", "graph_first", "hybrid_plus_graph"})

# Documented, table-driven strategy routing per intent
INTENT_STRATEGY_TABLE: Dict[IntentType, Dict[str, Any]] = {
    "symbol_lookup": {
        "strategy": "hybrid",
        "alpha": 0.35,        # BM25-leaning for exact identifier matches
        "use_reranker": True,
        "graph_hops": 1,
        "symbol_boost": True,
    },
    "architecture_dependency": {
        "strategy": "graph_first",
        "alpha": 0.45,
        "use_reranker": True,
        "graph_hops": 2,
        "symbol_boost": True,
    },
    "code_explanation": {
        "strategy": "hybrid",
        "alpha": 0.55,
        "use_reranker": True,
        "graph_hops": 1,
        "symbol_boost": False,
    },
    "doc_qa": {
        "strategy": "vector_only",
        "alpha": 1.0,
        "use_reranker": True,
        "graph_hops": 0,
        "symbol_boost": False,
    },
    "comparative_multi_hop": {
        "strategy": "hybrid_plus_graph",
        "alpha": 0.50,
        "use_reranker": True,
        "graph_hops": 2,
        "symbol_boost": True,
    },
}


@dataclass
class RetrievalPlan:
    intent: IntentType
    strategy: StrategyType
    top_k: int
    alpha: float
    use_reranker: bool
    graph_hops: int
    symbol_boost: bool
    original_query: str
    rewritten_query: str
    was_rewritten: bool = False
    expansions: List[str] = field(default_factory=list)
    sub_queries: List[str] = field(default_factory=list)
    entities: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent,
            "strategy": self.strategy,
            "top_k": self.top_k,
            "alpha": self.alpha,
            "use_reranker": self.use_reranker,
            "graph_hops": self.graph_hops,
            "symbol_boost": self.symbol_boost,
            "original_query": self.original_query,
            "rewritten_query": self.rewritten_query,
            "was_rewritten": self.was_rewritten,
            "expansions": list(self.expansions),
            "sub_queries": list(self.sub_queries),
            "entities": list(self.entities),
        }


class RetrievalPlanner:
    """Produces a concrete `RetrievalPlan` from an `IntentResult` and conversation state."""

    def __init__(self, settings: Settings, query_rewriter: QueryRewriter):
        self.settings = settings
        self.rewriter = query_rewriter

    def plan(
        self,
        question: str,
        intent_result: IntentResult,
        *,
        top_k: Optional[int] = None,
        strategy_override: Optional[StrategyType] = None,
        rolling_summary: str = "",
        recent_messages: Optional[List[Dict[str, Any]]] = None,
    ) -> RetrievalPlan:
        rewritten = self.rewriter.rewrite(
            question,
            rolling_summary=rolling_summary,
            recent_messages=recent_messages,
        )

        spec = dict(INTENT_STRATEGY_TABLE[intent_result.intent])
        strategy: StrategyType = spec["strategy"]
        if strategy_override and strategy_override in VALID_STRATEGIES:
            strategy = strategy_override

        alpha = float(spec["alpha"])
        graph_hops = int(spec["graph_hops"])
        if strategy == "vector_only":
            alpha = 1.0
            graph_hops = 0
        elif strategy in ("graph_first", "hybrid_plus_graph") and graph_hops == 0:
            graph_hops = 2

        effective_top_k = top_k or self.settings.default_top_k
        use_reranker = bool(spec["use_reranker"] and self.settings.reranker_enabled)

        matched_entities = list(intent_result.signals.get("matched_entities") or [])
        candidate_entities = list(intent_result.signals.get("candidate_entities") or [])
        entities = matched_entities or candidate_entities[:4]

        sub_queries: List[str] = []
        if intent_result.intent == "comparative_multi_hop" and len(entities) >= 2:
            sub_queries = [f"{ent} implementation and methods" for ent in entities[:4]]
        else:
            sub_queries = [rewritten.rewritten]

        return RetrievalPlan(
            intent=intent_result.intent,
            strategy=strategy,
            top_k=effective_top_k,
            alpha=alpha,
            use_reranker=use_reranker,
            graph_hops=graph_hops,
            symbol_boost=bool(spec["symbol_boost"]),
            original_query=question,
            rewritten_query=rewritten.rewritten,
            was_rewritten=rewritten.was_rewritten,
            expansions=rewritten.expansions,
            sub_queries=sub_queries,
            entities=entities,
        )
