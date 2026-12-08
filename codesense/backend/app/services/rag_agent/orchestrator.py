"""
RAGOrchestrator: 3-stage Agentic RAG pipeline with semantic caching, two-tier memory (STM + LTM),
adaptive token budgeting, context assembly, query telemetry, and typed SSE event streaming.

Ordered event stream:
    intent -> plan -> retrieval -> cache -> token* -> citations -> done

Extension points for Phase 4 guardrails:
    `pre_generation_hooks` and `post_generation_hooks` (empty lists by default).
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Generator, List, Optional

from app.config import Settings
from app.db.repositories import DataSourceRepository, QueryMetricRepository
from app.plugins.registry import PluginRegistry
from app.services.context.context_assembler import ContextAssembler
from app.services.context.token_budget import TokenBudgetManager
from app.services.memory.ltm_service import LTMService
from app.services.memory.stm_service import STMService
from app.services.rag_agent.intent_classifier import IntentClassifier
from app.services.rag_agent.retrieval_planner import RetrievalPlan, RetrievalPlanner, StrategyType
from app.services.rag_agent.sub_agents import GraphSubAgent, VectorSubAgent, fuse_sub_agent_results
from app.services.retrieval.semantic_cache import SemanticCache

SYSTEM_PROMPT = (
    "You are CodeSense Enterprise, an expert AI Software Architect and Code Intelligence Agent.\n"
    "Answer technical questions strictly grounded in the provided retrieved context.\n"
    "RULES:\n"
    "1. Cite exact file paths and line ranges using `[file_path:start-end]` matching the context headers.\n"
    "2. Never fabricate files, line numbers, or symbols absent from the provided context.\n"
    "3. Explain architectural relationships (callers, imports, inheritance) when graph paths are provided.\n"
    "4. Respect any stated user preferences from Long-Term Memory.\n"
)


class RAGOrchestrator:
    """Orchestrates intent routing, retrieval, caching, context assembly, memory, and streaming."""

    def __init__(
        self,
        *,
        settings: Settings,
        plugins: PluginRegistry,
        source_repo: DataSourceRepository,
        metric_repo: QueryMetricRepository,
        intent_classifier: IntentClassifier,
        retrieval_planner: RetrievalPlanner,
        vector_sub_agent: VectorSubAgent,
        graph_sub_agent: GraphSubAgent,
        semantic_cache: SemanticCache,
        token_budget_manager: TokenBudgetManager,
        context_assembler: ContextAssembler,
        stm_service: STMService,
        ltm_service: LTMService,
    ):
        self.settings = settings
        self.plugins = plugins
        self.source_repo = source_repo
        self.metric_repo = metric_repo
        self.intent_classifier = intent_classifier
        self.retrieval_planner = retrieval_planner
        self.vector_sub_agent = vector_sub_agent
        self.graph_sub_agent = graph_sub_agent
        self.semantic_cache = semantic_cache
        self.budget_manager = token_budget_manager
        self.context_assembler = context_assembler
        self.stm = stm_service
        self.ltm = ltm_service

        # Phase 4 guardrail extension hooks (kept empty by default in Phase 3)
        self.pre_generation_hooks: List[Callable[[Dict[str, Any]], Dict[str, Any]]] = []
        self.post_generation_hooks: List[Callable[[Dict[str, Any]], Dict[str, Any]]] = []

    def stream(
        self,
        *,
        tenant_id: str,
        user_id: str,
        source_id: str,
        question: str,
        session_id: Optional[str] = None,
        top_k: Optional[int] = None,
        strategy_override: Optional[StrategyType] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """Yield typed SSE event dicts in strict order: intent -> plan -> retrieval -> cache -> token* -> citations -> done."""
        start_time = time.perf_counter()
        llm = self.plugins.get("llm_provider")
        provider_name = llm.get_active_provider()
        model_name = (
            llm.get_active_model()
            if hasattr(llm, "get_active_model")
            else ("offline" if provider_name == "local_synthesizer" else provider_name)
        )

        # Resolve source metadata (used for LTM workspace memory)
        source = self.source_repo.get_by_id(tenant_id, source_id)
        source_name = source.name if source else None

        # Ensure or load STM session
        active_session_id = session_id
        rolling_summary = ""
        recent_messages: List[Dict[str, Any]] = []
        formatted_turns = ""
        if active_session_id:
            window = self.stm.get_window(tenant_id, user_id, active_session_id)
            if window is not None:
                rolling_summary = window.rolling_summary
                recent_messages = window.recent_messages
                formatted_turns = window.formatted_turns
        else:
            created = self.stm.create_session(tenant_id, user_id, source_id=source_id)
            active_session_id = created.id

        # Extract LTM facts/preferences from the incoming turn immediately so they inform this turn too
        self.ltm.extract_and_upsert(tenant_id, user_id, question, source_name=source_name)

        # Stage 1: Intent classification
        intent_res = self.intent_classifier.classify(tenant_id, source_id, question)
        yield {"type": "intent", "data": intent_res.as_dict()}

        # Stage 2: Retrieval planning (+ query rewriting)
        plan: RetrievalPlan = self.retrieval_planner.plan(
            question,
            intent_res,
            top_k=top_k,
            strategy_override=strategy_override,
            rolling_summary=rolling_summary,
            recent_messages=recent_messages,
        )
        yield {"type": "plan", "data": plan.as_dict()}

        # Check Semantic Cache (only when no explicit strategy_override forces fresh execution)
        cache_hit = None
        if strategy_override is None:
            cache_hit = self.semantic_cache.lookup(tenant_id, source_id, plan.rewritten_query)

        if cache_hit is not None:
            cached_payload = cache_hit["payload"]
            cached_answer = str(cached_payload.get("answer") or "")
            cached_citations = list(cached_payload.get("citations") or [])
            cached_provider = str(cached_payload.get("provider") or provider_name)

            yield {
                "type": "retrieval",
                "data": {
                    "vector_count": 0,
                    "graph_count": 0,
                    "fused_count": len(cached_citations),
                    "skipped_due_to_cache": True,
                    "top_citations": cached_citations[:3],
                },
            }
            yield {
                "type": "cache",
                "data": {
                    "hit": True,
                    "cache_id": cache_hit["id"],
                    "similarity": cache_hit["similarity"],
                    "hit_count": cache_hit["hit_count"],
                },
            }

            for tok in self._chunk_text_for_stream(cached_answer):
                yield {"type": "token", "data": {"token": tok}}

            yield {"type": "citations", "data": {"citations": cached_citations}}

            latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            self.stm.record_turn(
                tenant_id,
                user_id,
                active_session_id,
                user_message=question,
                assistant_message=cached_answer,
                citations=cached_citations,
                metadata={"cache_hit": True, "intent": plan.intent, "strategy": plan.strategy},
                source_id=source_id,
            )
            self.metric_repo.create(
                tenant_id=tenant_id,
                user_id=user_id,
                source_id=source_id,
                intent=plan.intent,
                strategy=plan.strategy,
                provider=cached_provider,
                cache_hit=True,
                grounding_score=1.0 if cached_citations else None,
                prompt_tokens=0,
                completion_tokens=0,
                estimated_cost_usd=0.0,
                latency_ms=latency_ms,
            )
            yield {
                "type": "done",
                "data": {
                    "status": "success",
                    "session_id": active_session_id,
                    "latency_ms": latency_ms,
                    "cache_hit": True,
                    "strategy": plan.strategy,
                    "intent": plan.intent,
                    "provider": cached_provider,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
            }
            return

        # Stage 3: Execute Sub-Agents & Fuse
        vector_chunks: List[Dict[str, Any]] = []
        graph_chunks: List[Dict[str, Any]] = []

        if plan.strategy == "vector_only":
            vector_chunks = self.vector_sub_agent.run(tenant_id, source_id, plan)
        elif plan.strategy == "hybrid":
            vector_chunks = self.vector_sub_agent.run(tenant_id, source_id, plan)
            if plan.symbol_boost and plan.entities:
                graph_chunks = self.graph_sub_agent.run(
                    tenant_id,
                    source_id,
                    plan.rewritten_query,
                    entities=plan.entities,
                    hops=max(1, plan.graph_hops),
                    top_k=max(3, plan.top_k // 2),
                )
        elif plan.strategy == "graph_first":
            graph_chunks = self.graph_sub_agent.run(
                tenant_id,
                source_id,
                plan.rewritten_query,
                entities=plan.entities,
                hops=max(1, plan.graph_hops),
                top_k=max(plan.top_k, 8),
            )
            vector_chunks = self.vector_sub_agent.run(tenant_id, source_id, plan)
        else:  # hybrid_plus_graph
            vector_chunks = self.vector_sub_agent.run(tenant_id, source_id, plan)
            graph_chunks = self.graph_sub_agent.run(
                tenant_id,
                source_id,
                plan.rewritten_query,
                entities=plan.entities,
                hops=max(1, plan.graph_hops),
                top_k=max(plan.top_k, 8),
            )

        fused_chunks = fuse_sub_agent_results(
            vector_chunks,
            graph_chunks,
            strategy=plan.strategy,
            top_k=max(plan.top_k, 6),
        )

        # Build LTM + Graph summary + Context Assembly with Token Budget Manager
        ltm_items = self.ltm.retrieve_relevant(tenant_id, user_id, plan.rewritten_query)
        ltm_text = self.ltm.format_for_prompt(ltm_items)
        graph_paths = [
            f"- {c['graph_path']} ({c.get('metadata', {}).get('file_path', '')})"
            for c in graph_chunks
            if c.get("graph_path")
        ]
        graph_context_text = "\n".join(dict.fromkeys(graph_paths))

        fixed_usage = {
            "system": self.budget_manager.count_tokens(SYSTEM_PROMPT),
            "guardrails": 0,
            "ltm": self.budget_manager.count_tokens(ltm_text),
            "stm_summary": self.budget_manager.count_tokens(rolling_summary),
            "stm_turns": self.budget_manager.count_tokens(formatted_turns),
            "graph_context": self.budget_manager.count_tokens(graph_context_text),
        }
        allocation = self.budget_manager.allocate(model_name, actual_usage=fixed_usage)
        assembled = self.context_assembler.assemble(
            fused_chunks,
            token_budget=allocation.retrieved_chunks,
        )

        yield {
            "type": "retrieval",
            "data": {
                "vector_count": len(vector_chunks),
                "graph_count": len(graph_chunks),
                "fused_count": len(assembled.blocks),
                "skipped_due_to_cache": False,
                "top_citations": assembled.citations[:3],
            },
        }
        yield {"type": "cache", "data": {"hit": False}}

        user_prompt = self._build_user_prompt(
            question=question,
            rewritten_query=plan.rewritten_query if plan.was_rewritten else None,
            ltm_text=ltm_text,
            rolling_summary=rolling_summary,
            formatted_turns=formatted_turns,
            graph_context_text=graph_context_text,
            assembled_context_text=assembled.text,
        )

        # Pre-generation hooks (Phase 4 guardrails)
        hook_ctx: Dict[str, Any] = {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "source_id": source_id,
            "question": question,
            "system_prompt": SYSTEM_PROMPT,
            "user_prompt": user_prompt,
            "blocked": False,
        }
        for hook in self.pre_generation_hooks:
            hook_ctx = hook(hook_ctx)

        prompt_tokens = self.budget_manager.count_tokens(
            hook_ctx["system_prompt"] + "\n" + hook_ctx["user_prompt"]
        )

        # Stream answer tokens
        token_parts: List[str] = []
        if hook_ctx.get("blocked"):
            blocked_msg = str(hook_ctx.get("blocked_message") or "Request blocked by policy.")
            token_parts.append(blocked_msg)
            yield {"type": "token", "data": {"token": blocked_msg}}
        else:
            for tok in llm.stream_complete(hook_ctx["system_prompt"], hook_ctx["user_prompt"]):
                token_parts.append(tok)
                yield {"type": "token", "data": {"token": tok}}

        answer = "".join(token_parts).strip()

        # Post-generation hooks (Phase 4 redaction / citation verification)
        post_ctx: Dict[str, Any] = {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "source_id": source_id,
            "answer": answer,
            "citations": assembled.citations,
            "blocked": bool(hook_ctx.get("blocked")),
            "grounded": bool(assembled.citations) and bool(answer),
        }
        for hook in self.post_generation_hooks:
            post_ctx = hook(post_ctx)

        final_answer = str(post_ctx["answer"])
        final_citations = list(post_ctx["citations"])
        completion_tokens = self.budget_manager.count_tokens(final_answer)

        yield {"type": "citations", "data": {"citations": final_citations}}

        # Populate semantic cache only when grounded and not blocked
        self.semantic_cache.store(
            tenant_id=tenant_id,
            source_id=source_id,
            query=plan.rewritten_query,
            response_payload={
                "answer": final_answer,
                "citations": final_citations,
                "provider": provider_name,
                "intent": plan.intent,
                "strategy": plan.strategy,
            },
            grounded=bool(post_ctx.get("grounded")),
            blocked=bool(post_ctx.get("blocked")),
        )

        # Persist conversation turn & telemetry
        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        self.stm.record_turn(
            tenant_id,
            user_id,
            active_session_id,
            user_message=question,
            assistant_message=final_answer,
            citations=final_citations,
            metadata={
                "cache_hit": False,
                "intent": plan.intent,
                "strategy": plan.strategy,
                "provider": provider_name,
            },
            source_id=source_id,
        )
        self.metric_repo.create(
            tenant_id=tenant_id,
            user_id=user_id,
            source_id=source_id,
            intent=plan.intent,
            strategy=plan.strategy,
            provider=provider_name,
            cache_hit=False,
            grounding_score=1.0 if post_ctx.get("grounded") else 0.0,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=0.0,
            latency_ms=latency_ms,
        )

        yield {
            "type": "done",
            "data": {
                "status": "success",
                "session_id": active_session_id,
                "latency_ms": latency_ms,
                "cache_hit": False,
                "strategy": plan.strategy,
                "intent": plan.intent,
                "provider": provider_name,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    def query(
        self,
        *,
        tenant_id: str,
        user_id: str,
        source_id: str,
        question: str,
        session_id: Optional[str] = None,
        top_k: Optional[int] = None,
        strategy_override: Optional[StrategyType] = None,
    ) -> Dict[str, Any]:
        """Synchronous convenience wrapper around `stream(...)`."""
        tokens: List[str] = []
        citations: List[Dict[str, Any]] = []
        trace: Dict[str, Any] = {}
        done_meta: Dict[str, Any] = {}

        for event in self.stream(
            tenant_id=tenant_id,
            user_id=user_id,
            source_id=source_id,
            question=question,
            session_id=session_id,
            top_k=top_k,
            strategy_override=strategy_override,
        ):
            etype = event["type"]
            data = event["data"]
            if etype == "token":
                tokens.append(data["token"])
            elif etype == "citations":
                citations = data["citations"]
            elif etype == "done":
                done_meta = data
            else:
                trace[etype] = data

        return {
            "answer": "".join(tokens).strip(),
            "citations": citations,
            "trace": trace,
            "session_id": done_meta.get("session_id"),
            "intent": done_meta.get("intent"),
            "strategy": done_meta.get("strategy"),
            "provider": done_meta.get("provider"),
            "cache_hit": bool(done_meta.get("cache_hit", False)),
            "latency_ms": float(done_meta.get("latency_ms", 0.0)),
            "prompt_tokens": int(done_meta.get("prompt_tokens", 0)),
            "completion_tokens": int(done_meta.get("completion_tokens", 0)),
            "total_tokens": int(done_meta.get("total_tokens", 0)),
        }

    @staticmethod
    def _build_user_prompt(
        *,
        question: str,
        rewritten_query: Optional[str],
        ltm_text: str,
        rolling_summary: str,
        formatted_turns: str,
        graph_context_text: str,
        assembled_context_text: str,
    ) -> str:
        sections: List[str] = []
        if ltm_text:
            sections.append(f"### User Preferences & Long-Term Memory\n{ltm_text}")
        if rolling_summary:
            sections.append(f"### Conversation Summary\n{rolling_summary}")
        if formatted_turns:
            sections.append(f"### Recent Conversation Turns\n{formatted_turns}")
        if graph_context_text:
            sections.append(f"### Knowledge Graph Relationships\n{graph_context_text}")
        if assembled_context_text:
            sections.append(f"### Retrieved Source Context\n{assembled_context_text}")
        else:
            sections.append("### Retrieved Source Context\nNo matching chunks found.")

        q_block = f"### User Question\n{question}"
        if rewritten_query:
            q_block += f"\n(Standalone query: {rewritten_query})"
        sections.append(q_block)
        return "\n\n".join(sections)

    @staticmethod
    def _chunk_text_for_stream(text: str, words_per_chunk: int = 6) -> List[str]:
        if not text:
            return []
        words = text.split(" ")
        chunks = []
        for i in range(0, len(words), words_per_chunk):
            part = " ".join(words[i : i + words_per_chunk])
            chunks.append(part + (" " if i + words_per_chunk < len(words) else ""))
        return chunks
