"""
Retrieval Sub-Agents and cross-agent RRF fusion:
- `VectorSubAgent`: executes dense/hybrid retrieval via `HybridRetriever`.
- `GraphSubAgent`: traverses the Knowledge Graph via `GraphRetriever`, maps nodes back to
  indexed chunks via `ChunkRepository.list_by_file` + line-range overlap, and annotates each
  chunk with a human-readable `graph_path`.
- `fuse_sub_agent_results`: merges vector and graph results via weighted RRF + chunk-ID dedup.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from app.db.repositories import ChunkRepository
from app.services.rag_agent.intent_classifier import extract_candidate_entities
from app.services.rag_agent.retrieval_planner import RetrievalPlan
from app.services.retrieval.graph_retriever import GraphRetriever
from app.services.retrieval.hybrid_retriever import HybridRetriever

_CALLER_QUERY_RE = re.compile(r"\b(what\s+calls|who\s+calls|callers?\s+of|called\s+by|who\s+uses|used\s+by)\b", re.IGNORECASE)
_DEPENDENT_QUERY_RE = re.compile(r"\b(depends\s+on|dependents?\s+of|what\s+imports|who\s+imports)\b", re.IGNORECASE)


class VectorSubAgent:
    """Executes dense/BM25 hybrid retrieval according to the `RetrievalPlan`."""

    def __init__(self, hybrid_retriever: HybridRetriever):
        self.retriever = hybrid_retriever

    def run(
        self,
        tenant_id: str,
        source_id: str,
        plan: RetrievalPlan,
    ) -> List[Dict[str, Any]]:
        queries = plan.sub_queries if plan.sub_queries else [plan.rewritten_query]
        alpha = 1.0 if plan.strategy == "vector_only" else plan.alpha

        if len(queries) == 1:
            return self.retriever.search(
                tenant_id=tenant_id,
                source_id=source_id,
                query=queries[0],
                top_k=plan.top_k,
                alpha=alpha,
                use_reranker=plan.use_reranker,
            )

        # Multi-hop sub-query fan-out + RRF merge
        rrf_k = 60
        scores: Dict[str, float] = {}
        chunks_by_id: Dict[str, Dict[str, Any]] = {}
        per_q_k = max(plan.top_k, 6)
        for q in queries:
            hits = self.retriever.search(
                tenant_id=tenant_id,
                source_id=source_id,
                query=q,
                top_k=per_q_k,
                alpha=alpha,
                use_reranker=plan.use_reranker,
            )
            for rank, ch in enumerate(hits, start=1):
                cid = str(ch["id"])
                chunks_by_id.setdefault(cid, dict(ch))
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        ordered_ids = sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))
        results: List[Dict[str, Any]] = []
        for cid in ordered_ids[: max(plan.top_k * 2, 10)]:
            item = dict(chunks_by_id[cid])
            item["final_score"] = round(scores[cid], 6)
            results.append(item)
        return results


class GraphSubAgent:
    """
    Executes Knowledge Graph traversal and resolves graph nodes back to indexed chunks
    with explicit `graph_path` provenance.
    """

    def __init__(self, graph_retriever: GraphRetriever, chunk_repo: ChunkRepository):
        self.graph_retriever = graph_retriever
        self.chunk_repo = chunk_repo

    def run(
        self,
        tenant_id: str,
        source_id: str,
        query: str,
        *,
        entities: Optional[List[str]] = None,
        hops: int = 1,
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        refs = list(entities or []) or extract_candidate_entities(query)
        if not refs:
            return []

        want_callers = bool(_CALLER_QUERY_RE.search(query))
        want_dependents = bool(_DEPENDENT_QUERY_RE.search(query))

        # Collect (node_dict, score, graph_path) tuples
        scored_nodes: List[Tuple[Dict[str, Any], float, str]] = []
        seen_node_ids = set()

        def _add_node(node: Dict[str, Any], score: float, path: str) -> None:
            nid = node.get("id")
            if not nid or nid in seen_node_ids:
                return
            seen_node_ids.add(nid)
            scored_nodes.append((node, score, path))

        for ref in refs[:6]:
            if want_callers:
                res = self.graph_retriever.callers(tenant_id, source_id, ref, depth=max(1, hops))
                targets = res.get("targets") or []
                for caller in res.get("results") or []:
                    via = caller.get("via") or (targets[0]["id"] if targets else ref)
                    depth = max(1, int(caller.get("depth") or 1))
                    path = f"{caller['id']} -[CALLS]-> {via}"
                    _add_node(caller, 1.0 / depth, path)
                for target in targets:
                    _add_node(target, 0.65, f"target:{target['id']}")

            elif want_dependents:
                res = self.graph_retriever.dependents(tenant_id, source_id, ref, depth=max(1, hops))
                targets = res.get("targets") or []
                for dep in res.get("results") or []:
                    via = dep.get("via") or (targets[0]["id"] if targets else ref)
                    depth = max(1, int(dep.get("depth") or 1))
                    path = f"{dep['id']} -[IMPORTS]-> {via}"
                    _add_node(dep, 1.0 / depth, path)
                for target in targets:
                    _add_node(target, 0.65, f"target:{target['id']}")

            else:
                targets = self.graph_retriever.resolve(tenant_id, source_id, ref, limit=3)
                for target in targets:
                    _add_node(target, 0.95, f"node:{target['id']}")
                    if hops >= 1:
                        nb = self.graph_retriever.neighborhood(
                            tenant_id, source_id, target["id"], hops=hops, direction="both"
                        )
                        edge_lookup: Dict[str, str] = {}
                        for e in nb.get("edges") or []:
                            src, dst, etype = e["source"], e["target"], e["type"]
                            edge_lookup.setdefault(dst, f"{src} -[{etype}]-> {dst}")
                            edge_lookup.setdefault(src, f"{src} -[{etype}]-> {dst}")
                        for n in nb.get("nodes") or []:
                            if n["id"] == target["id"]:
                                continue
                            hop = max(1, int(n.get("hop") or 1))
                            path = edge_lookup.get(n["id"], f"{target['id']} --[{hop}-hop]--> {n['id']}")
                            _add_node(n, 0.75 / hop, path)

        # Map nodes to indexed chunks using file_path + line-range overlap
        file_chunk_cache: Dict[str, List[Dict[str, Any]]] = {}
        result_chunks: Dict[str, Dict[str, Any]] = {}

        for node, score, graph_path in sorted(scored_nodes, key=lambda x: -x[1]):
            file_path = node.get("file_path")
            if not file_path:
                continue
            if file_path not in file_chunk_cache:
                file_chunk_cache[file_path] = self.chunk_repo.list_by_file(
                    tenant_id=tenant_id,
                    source_id=source_id,
                    file_path=file_path,
                )
            file_chunks = file_chunk_cache[file_path]
            if not file_chunks:
                continue

            matched = self._match_chunks_for_node(node, file_chunks)
            for ch in matched:
                cid = str(ch["id"])
                existing = result_chunks.get(cid)
                if existing is None or score > float(existing.get("final_score", 0.0)):
                    enriched = dict(ch)
                    enriched["final_score"] = round(score, 6)
                    enriched["graph_score"] = round(score, 6)
                    enriched["retrieval_method"] = "graph"
                    enriched["graph_path"] = graph_path
                    enriched["graph_node_id"] = node["id"]
                    enriched["graph_node_name"] = node.get("properties", {}).get("qualname") or node.get("name")
                    result_chunks[cid] = enriched

        ranked = sorted(
            result_chunks.values(),
            key=lambda c: (-float(c.get("final_score", 0.0)), c.get("metadata", {}).get("file_path", ""), c["id"]),
        )
        return ranked[:top_k]

    @staticmethod
    def _match_chunks_for_node(
        node: Dict[str, Any],
        file_chunks: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        n_start = node.get("start_line")
        n_end = node.get("end_line") or n_start
        if n_start is None:
            return file_chunks[:2]

        n_start_i = int(n_start)
        n_end_i = int(n_end)
        overlapping = []
        for ch in file_chunks:
            meta = ch.get("metadata") or {}
            c_start = int(meta.get("start_line") or 1)
            c_end = int(meta.get("end_line") or c_start)
            if c_start <= n_end_i and c_end >= n_start_i:
                overlapping.append(ch)
        return overlapping if overlapping else file_chunks[:1]


def fuse_sub_agent_results(
    vector_chunks: List[Dict[str, Any]],
    graph_chunks: List[Dict[str, Any]],
    *,
    strategy: str,
    top_k: int = 5,
    rrf_k: int = 60,
) -> List[Dict[str, Any]]:
    """Fuse vector and graph sub-agent candidate lists via weighted RRF and deduplicate by chunk id."""
    if not vector_chunks and not graph_chunks:
        return []
    if not graph_chunks:
        return [dict(c) for c in vector_chunks[:top_k]]
    if not vector_chunks:
        return [dict(c) for c in graph_chunks[:top_k]]

    if strategy == "graph_first":
        w_graph, w_vec = 0.65, 0.35
    elif strategy == "hybrid_plus_graph":
        w_graph, w_vec = 0.50, 0.50
    else:
        w_graph, w_vec = 0.35, 0.65

    scores: Dict[str, float] = {}
    merged: Dict[str, Dict[str, Any]] = {}

    for rank, ch in enumerate(graph_chunks, start=1):
        cid = str(ch["id"])
        item = dict(ch)
        merged[cid] = item
        scores[cid] = scores.get(cid, 0.0) + w_graph * (1.0 / (rrf_k + rank))

    for rank, ch in enumerate(vector_chunks, start=1):
        cid = str(ch["id"])
        if cid in merged:
            # Preserve graph_path while retaining vector ranks
            if "dense_rank" in ch:
                merged[cid]["dense_rank"] = ch["dense_rank"]
            if "sparse_rank" in ch:
                merged[cid]["sparse_rank"] = ch["sparse_rank"]
            merged[cid]["retrieval_method"] = "hybrid_plus_graph"
        else:
            merged[cid] = dict(ch)
        scores[cid] = scores.get(cid, 0.0) + w_vec * (1.0 / (rrf_k + rank))

    ordered_ids = sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))
    out: List[Dict[str, Any]] = []
    for cid in ordered_ids[:top_k]:
        item = dict(merged[cid])
        item["final_score"] = round(scores[cid], 6)
        out.append(item)
    return out
