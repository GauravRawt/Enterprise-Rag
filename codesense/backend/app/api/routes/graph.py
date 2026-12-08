"""Knowledge graph exploration routes (GraphRAG): export, search, neighborhoods, dependency tracing."""

from __future__ import annotations

from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.api.middleware.auth import get_container
from app.api.middleware.tenant_context import TenantContext, get_tenant_context
from app.api.schemas.graph import (
    DependencyTraceResponse,
    NeighborhoodResponse,
    NodeSearchResponse,
    SubgraphResponse,
)
from app.db.models import GraphEdgeType, GraphNodeType

router = APIRouter(prefix="/graph", tags=["Knowledge Graph"])

_NOT_FOUND = {404: {"description": "Source (or node) not found in your workspace."}}


def _require_source(container, tenant_id: str, source_id: str) -> None:
    if container.source_repo.get_by_id(tenant_id, source_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Source not found in your workspace.")


def _values(items: Optional[List]) -> Optional[List[str]]:
    return [i.value for i in items] if items else None


@router.get(
    "/{source_id}",
    response_model=SubgraphResponse,
    summary="Export the source's knowledge graph for visualization",
    description="Returns up to `limit` most-connected nodes (optionally filtered by type) and the edges between them.",
    responses=_NOT_FOUND,
)
def export_graph(
    source_id: str,
    limit: int = Query(default=200, ge=1, le=2000),
    node_types: Optional[List[GraphNodeType]] = Query(default=None),
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    container=Depends(get_container),
) -> SubgraphResponse:
    _require_source(container, tenant_ctx.tenant_id, source_id)
    data = container.graph_retriever.export(tenant_ctx.tenant_id, source_id, limit=limit, node_types=_values(node_types))
    return SubgraphResponse(source_id=source_id, **data)


@router.get(
    "/{source_id}/search",
    response_model=NodeSearchResponse,
    summary="Search graph nodes by name, qualified name, path or module",
    responses=_NOT_FOUND,
)
def search_nodes(
    source_id: str,
    q: str = Query(..., min_length=1, max_length=200),
    node_types: Optional[List[GraphNodeType]] = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    container=Depends(get_container),
) -> NodeSearchResponse:
    _require_source(container, tenant_ctx.tenant_id, source_id)
    nodes = container.graph_retriever.search(tenant_ctx.tenant_id, source_id, q, node_types=_values(node_types), limit=limit)
    return NodeSearchResponse(source_id=source_id, query=q, nodes=nodes)


@router.get(
    "/{source_id}/neighbors",
    response_model=NeighborhoodResponse,
    summary="1-hop / 2-hop neighborhood of a node",
    description="`node_id` is an exact id from search/export, e.g. `func:pkg/utils.py::format_name`.",
    responses=_NOT_FOUND,
)
def node_neighbors(
    source_id: str,
    node_id: str = Query(..., min_length=3, max_length=1000),
    hops: int = Query(default=1, ge=1, le=3),
    edge_types: Optional[List[GraphEdgeType]] = Query(default=None),
    direction: Literal["in", "out", "both"] = Query(default="both"),
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    container=Depends(get_container),
) -> NeighborhoodResponse:
    _require_source(container, tenant_ctx.tenant_id, source_id)
    data = container.graph_retriever.neighborhood(
        tenant_ctx.tenant_id, source_id, node_id, hops=hops, edge_types=_values(edge_types), direction=direction
    )
    if data["center"] is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Node '{node_id}' not found.")
    return NeighborhoodResponse(source_id=source_id, hops=hops, **data)


@router.get(
    "/{source_id}/callers",
    response_model=DependencyTraceResponse,
    summary="What calls X? (reverse CALLS traversal)",
    description="`symbol` may be a name (`format_name`), qualified name (`User.greet`) or node id.",
    responses=_NOT_FOUND,
)
def symbol_callers(
    source_id: str,
    symbol: str = Query(..., min_length=1, max_length=500),
    depth: int = Query(default=1, ge=1, le=3),
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    container=Depends(get_container),
) -> DependencyTraceResponse:
    _require_source(container, tenant_ctx.tenant_id, source_id)
    data = container.graph_retriever.callers(tenant_ctx.tenant_id, source_id, symbol, depth=depth)
    return DependencyTraceResponse(source_id=source_id, **data)


@router.get(
    "/{source_id}/dependents",
    response_model=DependencyTraceResponse,
    summary="What depends on module Y? (reverse IMPORTS traversal)",
    description="`module` may be a file path (`pkg/utils.py`), dotted module (`pkg.utils`), external package (`numpy`) or node id.",
    responses=_NOT_FOUND,
)
def module_dependents(
    source_id: str,
    module: str = Query(..., min_length=1, max_length=500),
    depth: int = Query(default=1, ge=1, le=3),
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    container=Depends(get_container),
) -> DependencyTraceResponse:
    _require_source(container, tenant_ctx.tenant_id, source_id)
    data = container.graph_retriever.dependents(tenant_ctx.tenant_id, source_id, module, depth=depth)
    return DependencyTraceResponse(source_id=source_id, **data)
