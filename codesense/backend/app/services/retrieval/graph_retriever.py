"""
GraphRetriever: dependency tracing and neighborhood traversal over the active `IGraphStore`.

Accepts human-friendly references (`format_name`, `User.greet`, `pkg/utils.py`, `pkg.utils`,
`numpy`) or exact node ids (`func:pkg/utils.py::format_name`) and answers:
- "what calls X?"            -> `callers()`   (reverse CALLS, optional transitive depth)
- "what depends on module Y?" -> `dependents()` (reverse IMPORTS)
- 1-hop / 2-hop context       -> `neighborhood()`
- visualization export        -> `export()`

Phase 3's GraphSubAgent builds on this to turn graph hits into retrievable chunks
(nodes carry `file_path` + `start_line`/`end_line`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.plugins.registry import PluginRegistry

NODE_ID_PREFIXES = ("file:", "func:", "class:", "module:", "section:", "source:")
SYMBOL_TYPES = ["Function", "Class"]
MODULE_TYPES = ["File", "Module"]


class GraphRetriever:
    def __init__(self, plugins: PluginRegistry):
        self.plugins = plugins

    @property
    def store(self):
        return self.plugins.get("graph_store")

    def resolve(
        self, tenant_id: str, source_id: str, reference: str, node_types: Optional[List[str]] = None, limit: int = 5
    ) -> List[Dict[str, Any]]:
        reference = (reference or "").strip()
        if not reference:
            return []
        if reference.startswith(NODE_ID_PREFIXES):
            node = self.store.get_node(tenant_id, source_id, reference)
            return [node] if node else []
        matches = self.store.find_nodes(tenant_id, source_id, reference, node_types=node_types, limit=50)
        exact = [
            m for m in matches
            if reference.lower() in (
                (m.get("name") or "").lower(),
                (m["properties"].get("qualname") or "").lower(),
                (m.get("file_path") or "").lower(),
                (m["properties"].get("module") or "").lower(),
            )
        ]
        return (exact or matches)[:limit]

    def callers(self, tenant_id: str, source_id: str, symbol: str, depth: int = 1) -> Dict[str, Any]:
        targets = self.resolve(tenant_id, source_id, symbol, SYMBOL_TYPES)
        callers: List[Dict[str, Any]] = []
        seen = set()
        for target in targets:
            for caller in self.store.get_callers(tenant_id, source_id, target["id"], depth=depth):
                if caller["id"] not in seen:
                    seen.add(caller["id"])
                    callers.append(caller)
        return {"query": symbol, "targets": targets, "results": callers}

    def dependents(self, tenant_id: str, source_id: str, module: str, depth: int = 1) -> Dict[str, Any]:
        targets = self.resolve(tenant_id, source_id, module, MODULE_TYPES)
        dependents: List[Dict[str, Any]] = []
        seen = set()
        for target in targets:
            for dep in self.store.get_dependents(tenant_id, source_id, target["id"], depth=depth):
                if dep["id"] not in seen:
                    seen.add(dep["id"])
                    dependents.append(dep)
        return {"query": module, "targets": targets, "results": dependents}

    def neighborhood(
        self,
        tenant_id: str,
        source_id: str,
        node_id: str,
        hops: int = 1,
        edge_types: Optional[List[str]] = None,
        direction: str = "both",
    ) -> Dict[str, Any]:
        return self.store.get_neighbors(tenant_id, source_id, node_id, hops=hops, edge_types=edge_types, direction=direction)

    def export(self, tenant_id: str, source_id: str, limit: int = 200, node_types: Optional[List[str]] = None) -> Dict[str, Any]:
        return self.store.get_subgraph(tenant_id, source_id, limit=limit, node_types=node_types)

    def search(self, tenant_id: str, source_id: str, query: str, node_types: Optional[List[str]] = None, limit: int = 20):
        return self.store.find_nodes(tenant_id, source_id, query, node_types=node_types, limit=limit)
