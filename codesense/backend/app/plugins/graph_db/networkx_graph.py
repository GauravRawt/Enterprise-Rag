"""
NetworkX knowledge-graph store (`IGraphStore`, default `GRAPH_BACKEND=networkx`).

Persistence vs. traversal are split deliberately:
- **Persistence:** `graph_nodes` / `graph_edges` tables in PostgreSQL (SQLite mirror in tests),
  partitioned by (tenant_id, source_id) with FK `ON DELETE CASCADE` to `data_sources` -> deleting a
  source removes its graph atomically with everything else, and graphs survive restarts.
- **Traversal:** each partition is loaded lazily into an in-memory `networkx.MultiDiGraph` (edge
  key = edge type) and cached; any write invalidates the cached partition.

Every method takes (tenant_id, source_id) and only ever touches that partition, so cross-tenant
traversal is structurally impossible. A Neo4j plugin can implement the same interface.
"""

from __future__ import annotations

import threading
from collections import Counter, deque
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx

from app.db.models import GraphEdge, GraphNode
from app.db.repositories import GraphRepository
from app.plugins.interfaces import IGraphStore

MAX_HOPS = 3


class NetworkXGraphStore(IGraphStore):
    def __init__(self, repo: GraphRepository):
        self.repo = repo
        self._graphs: Dict[Tuple[str, str], nx.MultiDiGraph] = {}
        self._lock = threading.RLock()

    @property
    def backend_name(self) -> str:
        return "networkx"

    # ------------------------------------------------------------------ persistence
    def _invalidate(self, tenant_id: str, source_id: str) -> None:
        with self._lock:
            self._graphs.pop((tenant_id, source_id), None)

    def upsert_nodes(self, tenant_id: str, source_id: str, nodes: List[GraphNode]) -> int:
        count = self.repo.upsert_nodes(tenant_id, source_id, nodes)
        self._invalidate(tenant_id, source_id)
        return count

    def upsert_edges(self, tenant_id: str, source_id: str, edges: List[GraphEdge]) -> int:
        count = self.repo.upsert_edges(tenant_id, source_id, edges)
        self._invalidate(tenant_id, source_id)
        return count

    def replace_source_graph(
        self, tenant_id: str, source_id: str, nodes: List[GraphNode], edges: List[GraphEdge]
    ) -> None:
        self.repo.replace_source_graph(tenant_id, source_id, nodes, edges)
        self._invalidate(tenant_id, source_id)

    def delete_by_source(self, tenant_id: str, source_id: str) -> None:
        self.repo.delete_by_source(tenant_id, source_id)
        self._invalidate(tenant_id, source_id)

    def _graph(self, tenant_id: str, source_id: str) -> nx.MultiDiGraph:
        key = (tenant_id, source_id)
        with self._lock:
            cached = self._graphs.get(key)
            if cached is not None:
                return cached
            nodes, edges = self.repo.load_source_graph(tenant_id, source_id)
            graph = nx.MultiDiGraph()
            for n in nodes:
                graph.add_node(
                    n.node_id,
                    node_type=n.node_type.value,
                    name=n.name,
                    file_path=n.file_path,
                    start_line=n.start_line,
                    end_line=n.end_line,
                    properties=n.properties,
                )
            for e in edges:
                if e.src in graph and e.dst in graph:
                    graph.add_edge(e.src, e.dst, key=e.edge_type.value, edge_type=e.edge_type.value,
                                   properties=e.properties)
            self._graphs[key] = graph
            return graph

    # ------------------------------------------------------------------ serialization
    @staticmethod
    def _node_dict(graph: nx.MultiDiGraph, node_id: str) -> Dict[str, Any]:
        data = graph.nodes[node_id]
        return {
            "id": node_id,
            "type": data.get("node_type"),
            "name": data.get("name"),
            "file_path": data.get("file_path"),
            "start_line": data.get("start_line"),
            "end_line": data.get("end_line"),
            "properties": data.get("properties") or {},
        }

    @staticmethod
    def _edge_dict(src: str, dst: str, data: Dict[str, Any]) -> Dict[str, Any]:
        return {"source": src, "target": dst, "type": data.get("edge_type"), "properties": data.get("properties") or {}}

    # ------------------------------------------------------------------ queries
    def get_node(self, tenant_id: str, source_id: str, node_id: str) -> Optional[Dict[str, Any]]:
        graph = self._graph(tenant_id, source_id)
        return self._node_dict(graph, node_id) if node_id in graph else None

    def find_nodes(
        self,
        tenant_id: str,
        source_id: str,
        query: str,
        node_types: Optional[List[str]] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        graph = self._graph(tenant_id, source_id)
        q = query.strip().lower()
        if not q:
            return []
        wanted = {t for t in node_types} if node_types else None
        ranked: List[Tuple[int, str]] = []
        for node_id, data in graph.nodes(data=True):
            if wanted and data.get("node_type") not in wanted:
                continue
            props = data.get("properties") or {}
            name = (data.get("name") or "").lower()
            qualname = (props.get("qualname") or "").lower()
            path = (data.get("file_path") or "").lower()
            module = (props.get("module") or "").lower()
            if q in (name, qualname, node_id.lower(), path, module):
                rank = 0
            elif qualname.endswith("." + q) or module.endswith("." + q) or path.endswith("/" + q):
                rank = 1
            elif q in name or q in qualname or q in path:
                rank = 2
            else:
                continue
            ranked.append((rank, node_id))
        ranked.sort(key=lambda item: (item[0], -graph.degree(item[1]), item[1]))
        return [self._node_dict(graph, nid) for _, nid in ranked[:limit]]

    def get_neighbors(
        self,
        tenant_id: str,
        source_id: str,
        node_id: str,
        hops: int = 1,
        edge_types: Optional[List[str]] = None,
        direction: str = "both",
    ) -> Dict[str, Any]:
        graph = self._graph(tenant_id, source_id)
        if node_id not in graph:
            return {"center": None, "nodes": [], "edges": []}
        hops = max(1, min(int(hops), MAX_HOPS))
        wanted = set(edge_types) if edge_types else None

        distances: Dict[str, int] = {node_id: 0}
        edge_keys: Set[Tuple[str, str, str]] = set()
        frontier = deque([node_id])
        while frontier:
            current = frontier.popleft()
            if distances[current] >= hops:
                continue
            steps = []
            if direction in ("out", "both"):
                steps += [(current, dst, k) for _, dst, k in graph.out_edges(current, keys=True)]
            if direction in ("in", "both"):
                steps += [(src, current, k) for src, _, k in graph.in_edges(current, keys=True)]
            for src, dst, key in steps:
                if wanted and key not in wanted:
                    continue
                edge_keys.add((src, dst, key))
                other = dst if src == current else src
                if other not in distances:
                    distances[other] = distances[current] + 1
                    frontier.append(other)

        nodes = []
        for nid, dist in sorted(distances.items(), key=lambda kv: (kv[1], kv[0])):
            item = self._node_dict(graph, nid)
            item["hop"] = dist
            nodes.append(item)
        edges = [self._edge_dict(s, d, graph.edges[s, d, k]) for s, d, k in sorted(edge_keys)]
        return {"center": self._node_dict(graph, node_id), "nodes": nodes, "edges": edges}

    def _reverse_walk(
        self, tenant_id: str, source_id: str, node_id: str, edge_type: str, depth: int
    ) -> List[Dict[str, Any]]:
        graph = self._graph(tenant_id, source_id)
        if node_id not in graph:
            return []
        depth = max(1, min(int(depth), MAX_HOPS))
        seen: Dict[str, int] = {node_id: 0}
        results: List[Dict[str, Any]] = []
        frontier = deque([node_id])
        while frontier:
            current = frontier.popleft()
            if seen[current] >= depth:
                continue
            for src, _, key, data in graph.in_edges(current, keys=True, data=True):
                if key != edge_type or src in seen:
                    continue
                seen[src] = seen[current] + 1
                frontier.append(src)
                item = self._node_dict(graph, src)
                item.update({"depth": seen[src], "via": current, "lines": (data.get("properties") or {}).get("lines", [])})
                results.append(item)
        return results

    def get_callers(self, tenant_id: str, source_id: str, node_id: str, depth: int = 1) -> List[Dict[str, Any]]:
        return self._reverse_walk(tenant_id, source_id, node_id, "CALLS", depth)

    def get_dependents(self, tenant_id: str, source_id: str, node_id: str, depth: int = 1) -> List[Dict[str, Any]]:
        return self._reverse_walk(tenant_id, source_id, node_id, "IMPORTS", depth)

    def get_subgraph(
        self,
        tenant_id: str,
        source_id: str,
        limit: int = 200,
        node_types: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        graph = self._graph(tenant_id, source_id)
        wanted = set(node_types) if node_types else None
        candidates = [n for n, d in graph.nodes(data=True) if not wanted or d.get("node_type") in wanted]
        # Most connected nodes first: the most informative view when the graph exceeds `limit`
        candidates.sort(key=lambda n: (-graph.degree(n), n))
        selected = set(candidates[: max(1, limit)])
        nodes = [self._node_dict(graph, n) for n in sorted(selected)]
        edges = [
            self._edge_dict(s, d, data)
            for s, d, data in graph.edges(data=True)
            if s in selected and d in selected
        ]
        return {
            "nodes": nodes,
            "edges": edges,
            "truncated": len(candidates) > len(selected),
            "total_nodes": graph.number_of_nodes(),
            "total_edges": graph.number_of_edges(),
        }

    def get_stats(self, tenant_id: str, source_id: str) -> Dict[str, Any]:
        graph = self._graph(tenant_id, source_id)
        return {
            "nodes": graph.number_of_nodes(),
            "edges": graph.number_of_edges(),
            "node_types": dict(Counter(d.get("node_type") for _, d in graph.nodes(data=True))),
            "edge_types": dict(Counter(k for _, _, k in graph.edges(keys=True))),
        }

    def health_check(self) -> Dict[str, Any]:
        with self._lock:
            cached = len(self._graphs)
        return {"status": "healthy", "backend": self.backend_name, "cached_partitions": cached}
