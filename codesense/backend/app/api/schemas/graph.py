"""Pydantic v2 DTOs for knowledge graph endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class GraphNodeOut(BaseModel):
    id: str
    type: str
    name: str
    file_path: Optional[str] = None
    start_line: Optional[int] = None
    end_line: Optional[int] = None
    properties: Dict[str, Any] = Field(default_factory=dict)
    hop: Optional[int] = Field(default=None, description="Distance from the center node (neighborhood queries).")
    depth: Optional[int] = Field(default=None, description="Distance from the target (caller/dependent queries).")
    via: Optional[str] = Field(default=None, description="Node this result reaches the target through.")
    lines: Optional[List[int]] = Field(default=None, description="Call / import line numbers in the result node.")


class GraphEdgeOut(BaseModel):
    source: str
    target: str
    type: str
    properties: Dict[str, Any] = Field(default_factory=dict)


class SubgraphResponse(BaseModel):
    source_id: str
    nodes: List[GraphNodeOut]
    edges: List[GraphEdgeOut]
    truncated: bool
    total_nodes: int
    total_edges: int


class NeighborhoodResponse(BaseModel):
    source_id: str
    center: GraphNodeOut
    hops: int
    nodes: List[GraphNodeOut]
    edges: List[GraphEdgeOut]


class NodeSearchResponse(BaseModel):
    source_id: str
    query: str
    nodes: List[GraphNodeOut]


class DependencyTraceResponse(BaseModel):
    source_id: str
    query: str
    targets: List[GraphNodeOut] = Field(description="Graph nodes the query resolved to.")
    results: List[GraphNodeOut] = Field(description="Callers (for /callers) or importing files (for /dependents).")
