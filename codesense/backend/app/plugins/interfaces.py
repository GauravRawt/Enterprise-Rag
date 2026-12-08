"""Abstract Base Class (ABC) interfaces for all pluggable CodeSense Enterprise backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Dict, Generator, List, Optional, Tuple

if TYPE_CHECKING:  # pragma: no cover - typing only
    from app.db.models import GraphEdge, GraphNode, SourceFetchResult


class IVectorStore(ABC):
    """Contract for tenant-scoped dense vector storage (pgvector default, Qdrant optional)."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Identifier of this vector store backend (e.g. 'pgvector', 'qdrant')."""

    @abstractmethod
    def upsert_chunks(
        self,
        tenant_id: str,
        source_id: str,
        document_id: str,
        chunks: List[Dict[str, Any]],
    ) -> int:
        """Embed and store chunks scoped strictly to (tenant_id, source_id, document_id)."""

    @abstractmethod
    def search(
        self,
        tenant_id: str,
        query: str,
        source_id: Optional[str] = None,
        top_k: int = 10,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Semantic cosine similarity search strictly scoped to tenant_id (and optional source_id)."""

    @abstractmethod
    def delete_by_document(self, tenant_id: str, document_id: str) -> int:
        """Delete all vectors belonging to a specific document inside a tenant."""

    @abstractmethod
    def delete_by_source(self, tenant_id: str, source_id: str) -> int:
        """Delete all vectors belonging to a source inside a tenant."""

    @abstractmethod
    def health_check(self) -> Dict[str, Any]:
        """Return component readiness payload."""


class IKeywordSearch(ABC):
    """Contract for tenant-scoped sparse keyword search (BM25 / Postgres tsvector)."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Identifier of this keyword search backend."""

    @abstractmethod
    def index_chunks(
        self,
        tenant_id: str,
        source_id: str,
        chunks: List[Dict[str, Any]],
    ) -> int:
        """Build or update keyword index for a tenant's source."""

    @abstractmethod
    def search(
        self,
        tenant_id: str,
        source_id: str,
        query: str,
        top_k: int = 10,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Execute lexical search scoped to (tenant_id, source_id)."""

    @abstractmethod
    def invalidate(self, tenant_id: str, source_id: str) -> None:
        """Drop any cached index for a source so the next search sees freshly indexed chunks."""

    @abstractmethod
    def delete_by_source(self, tenant_id: str, source_id: str) -> None:
        """Remove keyword index for a source."""

    @abstractmethod
    def health_check(self) -> Dict[str, Any]:
        """Return component readiness payload."""


class IGraphStore(ABC):
    """Contract for tenant-scoped Knowledge Graph persistence (NetworkX default, Neo4j optional)."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Identifier of this graph backend."""

    @abstractmethod
    def upsert_nodes(self, tenant_id: str, source_id: str, nodes: List["GraphNode"]) -> int:
        """Insert or update graph nodes scoped to (tenant_id, source_id)."""

    @abstractmethod
    def upsert_edges(self, tenant_id: str, source_id: str, edges: List["GraphEdge"]) -> int:
        """Insert or update directed graph edges scoped to (tenant_id, source_id)."""

    @abstractmethod
    def replace_source_graph(
        self, tenant_id: str, source_id: str, nodes: List["GraphNode"], edges: List["GraphEdge"]
    ) -> None:
        """Atomically replace the whole graph partition of a source (used after each ingestion)."""

    @abstractmethod
    def get_node(self, tenant_id: str, source_id: str, node_id: str) -> Optional[Dict[str, Any]]:
        """Return one node as a JSON-able dict, or None."""

    @abstractmethod
    def find_nodes(
        self,
        tenant_id: str,
        source_id: str,
        query: str,
        node_types: Optional[List[str]] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Find nodes by name / qualname / path (exact matches first, then substring)."""

    @abstractmethod
    def get_neighbors(
        self,
        tenant_id: str,
        source_id: str,
        node_id: str,
        hops: int = 1,
        edge_types: Optional[List[str]] = None,
        direction: str = "both",
    ) -> Dict[str, Any]:
        """Traverse the 1-hop or multi-hop neighborhood around a node."""

    @abstractmethod
    def get_callers(self, tenant_id: str, source_id: str, node_id: str, depth: int = 1) -> List[Dict[str, Any]]:
        """Functions/files with CALLS edges into `node_id` (transitively up to `depth`)."""

    @abstractmethod
    def get_dependents(self, tenant_id: str, source_id: str, node_id: str, depth: int = 1) -> List[Dict[str, Any]]:
        """Files that IMPORT `node_id` (a File or Module node), transitively up to `depth`."""

    @abstractmethod
    def get_subgraph(
        self,
        tenant_id: str,
        source_id: str,
        limit: int = 200,
        node_types: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Export graph nodes and edges JSON for visualization."""

    @abstractmethod
    def get_stats(self, tenant_id: str, source_id: str) -> Dict[str, Any]:
        """Node / edge counts per type."""

    @abstractmethod
    def delete_by_source(self, tenant_id: str, source_id: str) -> None:
        """Delete graph partition for a source."""

    @abstractmethod
    def health_check(self) -> Dict[str, Any]:
        """Return component readiness payload."""


class ILLMProvider(ABC):
    """Contract for multi-provider LLM gateways."""

    @abstractmethod
    def get_active_provider(self) -> str:
        """Return the name of the primary configured provider."""

    @abstractmethod
    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> str:
        """Synchronous completion."""

    @abstractmethod
    def stream_complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> Generator[str, None, None]:
        """Token streaming completion."""

    @abstractmethod
    def health_check(self) -> Dict[str, Any]:
        """Return provider status and circuit breaker state."""


class ISourceAdapter(ABC):
    """Contract for multi-source ingestion adapters (GitHub, PDF/MD/TXT uploads, etc.)."""

    @property
    @abstractmethod
    def source_type(self) -> str:
        """Canonical source type identifier (e.g. 'github_repo', 'document_upload')."""

    @abstractmethod
    def validate_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate source configuration before queuing ingestion; raise `ValueError` with a
        user-facing message when invalid. Returns the normalized config to persist on the job.
        """

    @abstractmethod
    def fetch_documents(
        self,
        tenant_id: str,
        source_id: str,
        config: Dict[str, Any],
    ) -> "SourceFetchResult":
        """Fetch the source's *complete current* document set as `CanonicalDocument`s."""

    @abstractmethod
    def delete_artifacts(self, tenant_id: str, source_id: str) -> None:
        """Remove any local files (clones, uploads) kept for the source."""
