"""
Ingestion pipeline executed by `JobManager` workers for one job.

FETCHING        adapter.fetch_documents() -> complete current document set of the source
PARSING         SHA-256 diff vs. indexed `documents`; chunk only added/changed files
                (code -> SyntaxAwareChunker + symbol annotation, prose -> DocumentChunker)
INDEXING_VECTOR delete removed files; for each changed file replace its chunks in pgvector,
                then commit the new content hash (hash written last => a crash mid-file means the
                file is simply re-indexed on retry); invalidate BM25 cache + semantic cache
INDEXING_GRAPH  rebuild the source's knowledge graph from all current files (cross-file call
                resolution needs the full symbol table; extraction is cheap vs. embedding)
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

from app.config import Settings
from app.db.models import CanonicalDocument, IngestionJob, JobStatus, SourceStatus
from app.db.repositories import (
    ChunkRepository,
    DataSourceRepository,
    DocumentRepository,
    SemanticCacheRepository,
)
from app.plugins.registry import PluginRegistry
from app.services.ingestion.code_chunker import SyntaxAwareChunker
from app.services.ingestion.code_graph_extractor import CodeGraphExtractor
from app.services.ingestion.doc_chunker import DocumentChunker
from app.services.ingestion.incremental_hasher import PIPELINE_VERSION, diff_documents
from app.services.ingestion.job_manager import JobReporter
from app.services.ingestion.symbol_extractor import SymbolExtractor


def chunk_id_for(document_id: str, index: int, content: str) -> str:
    digest = hashlib.sha1(f"{document_id}:{index}:{content}".encode("utf-8", errors="replace")).hexdigest()
    return f"chk_{digest[:20]}"


class IngestionPipeline:
    def __init__(
        self,
        settings: Settings,
        plugins: PluginRegistry,
        source_repo: DataSourceRepository,
        document_repo: DocumentRepository,
        chunk_repo: ChunkRepository,
        semantic_cache_repo: SemanticCacheRepository,
    ):
        self.settings = settings
        self.plugins = plugins
        self.source_repo = source_repo
        self.document_repo = document_repo
        self.chunk_repo = chunk_repo
        self.semantic_cache_repo = semantic_cache_repo
        self.code_chunker = SyntaxAwareChunker(target_chunk_size=600, chunk_overlap=80)
        self.doc_chunker = DocumentChunker(target_chunk_size=1200, chunk_overlap=150)
        self.graph_extractor = CodeGraphExtractor(self.doc_chunker)

    # ------------------------------------------------------------------ chunking
    def chunk_document(self, doc: CanonicalDocument) -> List[Dict[str, Any]]:
        if doc.doc_type == "document":
            chunks = self.doc_chunker.chunk_document(doc.content, doc.path, doc.language)
            for c in chunks:
                c["metadata"]["doc_type"] = "document"
            return chunks

        chunks = [c.to_dict() for c in self.code_chunker.chunk_file(doc.content, doc.path, doc.language)]
        symbols = SymbolExtractor.extract_symbols(doc.content, doc.path, doc.language)
        for c in chunks:
            meta = c["metadata"]
            meta["doc_type"] = "code"
            defined = [
                s.get("qualname") or s["name"]
                for s in symbols
                if meta["start_line"] <= int(s.get("start_line", 0)) <= meta["end_line"]
            ]
            if defined:
                meta["symbols"] = defined[:25]
        return chunks

    # ------------------------------------------------------------------ run
    def run(self, job: IngestionJob, reporter: JobReporter) -> Dict[str, Any]:
        tenant_id, source_id = job.tenant_id, job.source_id or ""
        source = self.source_repo.get_by_id(tenant_id, source_id)
        if source is None:
            raise RuntimeError("Source was deleted before ingestion started.")

        adapter = self.plugins.get("source_adapter", job.source_type.value)
        vector_store = self.plugins.get("vector_store")
        keyword_store = self.plugins.get("keyword_search")
        graph_store = self.plugins.get("graph_store")

        self.source_repo.update_status(tenant_id, source_id, SourceStatus.INDEXING)

        # 1. FETCHING
        reporter.stage(JobStatus.FETCHING, 5, f"Fetching {job.target_uri}")
        fetched = adapter.fetch_documents(tenant_id, source_id, job.config)

        # 2. PARSING
        reporter.stage(JobStatus.PARSING, 20, f"Diffing and chunking {len(fetched.documents)} files")
        existing = self.document_repo.list_by_source(tenant_id, source_id)
        # Vectors from different embedding models are incomparable, so the model is part of the
        # version: switching EMBEDDING_PROVIDER/EMBEDDING_MODEL re-embeds every file.
        index_version = f"{PIPELINE_VERSION}+{getattr(vector_store, 'embedding_model', 'unknown')}"
        diff = diff_documents(fetched.documents, existing, pipeline_version=index_version)
        prepared: List[Tuple[CanonicalDocument, List[Dict[str, Any]]]] = [
            (doc, self.chunk_document(doc)) for doc in diff.to_index
        ]

        # 3. INDEXING_VECTOR
        reporter.stage(
            JobStatus.INDEXING_VECTOR,
            35,
            f"Embedding {sum(len(c) for _, c in prepared)} chunks from {len(prepared)} new/changed files",
        )
        for record in diff.removed:
            vector_store.delete_by_document(tenant_id, record.id)
            self.document_repo.delete(tenant_id, record.id)

        chunks_indexed = 0
        for position, (doc, chunks) in enumerate(prepared, start=1):
            record = self.document_repo.ensure(tenant_id, source_id, doc.path, doc.language)
            vector_store.delete_by_document(tenant_id, record.id)
            payload = []
            for idx, chunk in enumerate(chunks):
                meta = chunk["metadata"]
                payload.append(
                    {
                        "id": chunk_id_for(record.id, idx, chunk["content"]),
                        "file_path": doc.path,
                        "start_line": meta["start_line"],
                        "end_line": meta["end_line"],
                        "scope": meta.get("scope", "module"),
                        "language": doc.language,
                        "content": chunk["content"],
                        "contextualized_content": chunk["contextualized_content"],
                        "metadata": meta,
                    }
                )
            if payload:
                vector_store.upsert_chunks(tenant_id, source_id, record.id, payload)
            chunks_indexed += len(payload)
            self.document_repo.mark_indexed(
                tenant_id,
                record.id,
                content_hash=doc.content_hash,
                language=doc.language,
                char_count=len(doc.content),
                chunk_count=len(payload),
                metadata={**doc.metadata, "doc_type": doc.doc_type, "pipeline_version": index_version},
            )
            reporter.progress(35 + int(50 * position / max(1, len(prepared))), f"Indexed {position}/{len(prepared)} files")

        keyword_store.invalidate(tenant_id, source_id)
        cache_entries_invalidated = (
            self.semantic_cache_repo.delete_by_source(tenant_id, source_id) if diff.has_changes else 0
        )

        # 4. INDEXING_GRAPH
        reporter.stage(JobStatus.INDEXING_GRAPH, 85, "Building knowledge graph")
        graph = self.graph_extractor.extract(source_id, source.name, fetched.documents)
        graph_store.replace_source_graph(tenant_id, source_id, graph.nodes, graph.edges)

        chunks_total = self.chunk_repo.count_by_source(tenant_id, source_id)
        symbol_count = graph.stats["classes"] + graph.stats["functions"]
        file_stats = diff.summary()
        stats: Dict[str, Any] = {
            "files": {**file_stats, "total": len(fetched.documents), "skipped": len(fetched.skipped)},
            "chunks_indexed": chunks_indexed,
            "chunks_total": chunks_total,
            "symbols": symbol_count,
            "graph": {"nodes": len(graph.nodes), "edges": len(graph.edges), **graph.stats},
            "semantic_cache_invalidated": cache_entries_invalidated,
            "pipeline_version": index_version,
        }
        metadata = {
            **source.metadata,
            **fetched.metadata,
            "last_job_id": job.id,
            "last_indexed_at": datetime.now(timezone.utc).isoformat(),
            "skipped_files": fetched.skipped[:50],
            "graph": stats["graph"],
            "pipeline_version": index_version,
        }
        self.source_repo.update_index_stats(
            tenant_id,
            source_id,
            file_count=len(fetched.documents),
            chunk_count=chunks_total,
            symbol_count=symbol_count,
            status=SourceStatus.READY,
            metadata=metadata,
        )
        return stats
