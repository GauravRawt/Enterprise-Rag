"""
PostgreSQL + pgvector implementation of `IVectorStore`.

- In PostgreSQL mode (`db.dialect == "postgresql"`): stores normalized float32 vectors in
  `document_chunks.embedding vector(dim)` and queries using native pgvector HNSW cosine distance
  operator (`<=>`) with strict `WHERE tenant_id = %s` isolation.
- In SQLite test/fallback mode (`db.dialect == "sqlite"`): stores vectors as JSON float arrays in
  `document_chunks.embedding` and executes exact normalized cosine similarity in NumPy while
  preserving identical tenant isolation semantics.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from app.db.database import DatabaseManager
from app.plugins.interfaces import IVectorStore


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


def _format_pgvector_literal(vec: List[float]) -> str:
    return "[" + ",".join(f"{float(v):.8f}" for v in vec) + "]"


class PgVectorStore(IVectorStore):
    """Tenant-isolated vector store backed by PostgreSQL + pgvector."""

    def __init__(
        self,
        db: DatabaseManager,
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        embedding_dim: int = 384,
        embed_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
    ):
        self.db = db
        self.embedding_model = embedding_model
        self.embedding_dim = embedding_dim
        self._embed_fn = embed_fn
        self._fastembed_model: Any = None

    @property
    def backend_name(self) -> str:
        return "pgvector"

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        if self._embed_fn is not None:
            raw = np.asarray(self._embed_fn(texts), dtype=np.float32)
            return _normalize_vectors(raw)

        if self._fastembed_model is None:
            from fastembed import TextEmbedding

            self._fastembed_model = TextEmbedding(model_name=self.embedding_model)

        embeddings = np.array(list(self._fastembed_model.embed(texts)), dtype=np.float32)
        return _normalize_vectors(embeddings)

    def upsert_chunks(
        self,
        tenant_id: str,
        source_id: str,
        document_id: str,
        chunks: List[Dict[str, Any]],
    ) -> int:
        if not chunks:
            return 0

        texts = [
            c.get("contextualized_content") or c.get("content", "")
            for c in chunks
        ]
        # Allow callers (e.g., tests or pre-computed batches) to supply embeddings directly
        if all("embedding" in c and c["embedding"] is not None for c in chunks):
            vectors = _normalize_vectors(
                np.asarray([c["embedding"] for c in chunks], dtype=np.float32)
            )
        else:
            vectors = self.embed_texts(texts)

        now = datetime.now(timezone.utc).isoformat()
        inserted = 0
        with self.db.transaction() as conn:
            for idx, (chunk, vec) in enumerate(zip(chunks, vectors)):
                chunk_id = chunk.get("id") or f"chk_{uuid.uuid4().hex[:14]}"
                meta = chunk.get("metadata", {})
                file_path = chunk.get("file_path") or meta.get("file_path", "unknown")
                start_line = int(chunk.get("start_line") or meta.get("start_line", 1))
                end_line = int(chunk.get("end_line") or meta.get("end_line", start_line))
                scope = chunk.get("scope") or meta.get("scope", "module")
                language = chunk.get("language") or meta.get("language", "text")
                content = chunk.get("content", "")
                ctx_content = chunk.get("contextualized_content") or content
                vec_list = vec.tolist()

                if self.db.dialect == "postgresql":
                    vec_param: Any = _format_pgvector_literal(vec_list)
                    conn.execute(
                        """
                        INSERT INTO document_chunks (
                            id, tenant_id, source_id, document_id, file_path,
                            chunk_index, start_line, end_line, scope, language,
                            content, contextualized_content, embedding, metadata, created_at
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector, %s::jsonb, %s)
                        ON CONFLICT (id) DO UPDATE SET
                            content = EXCLUDED.content,
                            contextualized_content = EXCLUDED.contextualized_content,
                            embedding = EXCLUDED.embedding,
                            metadata = EXCLUDED.metadata
                        """,
                        (
                            chunk_id,
                            tenant_id,
                            source_id,
                            document_id,
                            file_path,
                            idx,
                            start_line,
                            end_line,
                            scope,
                            language,
                            content,
                            ctx_content,
                            vec_param,
                            json.dumps(meta, ensure_ascii=False),
                            now,
                        ),
                    )
                else:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO document_chunks (
                            id, tenant_id, source_id, document_id, file_path,
                            chunk_index, start_line, end_line, scope, language,
                            content, contextualized_content, embedding, metadata, created_at
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            chunk_id,
                            tenant_id,
                            source_id,
                            document_id,
                            file_path,
                            idx,
                            start_line,
                            end_line,
                            scope,
                            language,
                            content,
                            ctx_content,
                            json.dumps(vec_list),
                            json.dumps(meta, ensure_ascii=False),
                            now,
                        ),
                    )
                inserted += 1

        return inserted

    def search(
        self,
        tenant_id: str,
        query: str,
        source_id: Optional[str] = None,
        top_k: int = 10,
    ) -> List[Tuple[Dict[str, Any], float]]:
        query_vec = self.embed_texts([query])[0]
        return self.search_by_vector(
            tenant_id=tenant_id,
            query_vector=query_vec.tolist(),
            source_id=source_id,
            top_k=top_k,
        )

    def search_by_vector(
        self,
        tenant_id: str,
        query_vector: List[float],
        source_id: Optional[str] = None,
        top_k: int = 10,
    ) -> List[Tuple[Dict[str, Any], float]]:
        q_arr = _normalize_vectors(np.asarray([query_vector], dtype=np.float32))[0]

        if self.db.dialect == "postgresql":
            vec_literal = _format_pgvector_literal(q_arr.tolist())
            with self.db.connection() as conn:
                if source_id:
                    rows = conn.fetchall(
                        """
                        SELECT
                            id, tenant_id, source_id, document_id, file_path,
                            chunk_index, start_line, end_line, scope, language,
                            content, contextualized_content, metadata,
                            1 - (embedding <=> %s::vector) AS score
                        FROM document_chunks
                        WHERE tenant_id = %s AND source_id = %s AND embedding IS NOT NULL
                        ORDER BY embedding <=> %s::vector ASC
                        LIMIT %s
                        """,
                        (vec_literal, tenant_id, source_id, vec_literal, top_k),
                    )
                else:
                    rows = conn.fetchall(
                        """
                        SELECT
                            id, tenant_id, source_id, document_id, file_path,
                            chunk_index, start_line, end_line, scope, language,
                            content, contextualized_content, metadata,
                            1 - (embedding <=> %s::vector) AS score
                        FROM document_chunks
                        WHERE tenant_id = %s AND embedding IS NOT NULL
                        ORDER BY embedding <=> %s::vector ASC
                        LIMIT %s
                        """,
                        (vec_literal, tenant_id, vec_literal, top_k),
                    )
            return [(self._row_to_chunk_dict(r), float(r["score"])) for r in rows]

        # SQLite fallback cosine similarity strictly scoped by tenant_id
        with self.db.connection() as conn:
            if source_id:
                rows = conn.fetchall(
                    """
                    SELECT
                        id, tenant_id, source_id, document_id, file_path,
                        chunk_index, start_line, end_line, scope, language,
                        content, contextualized_content, embedding, metadata
                    FROM document_chunks
                    WHERE tenant_id = %s AND source_id = %s AND embedding IS NOT NULL
                    """,
                    (tenant_id, source_id),
                )
            else:
                rows = conn.fetchall(
                    """
                    SELECT
                        id, tenant_id, source_id, document_id, file_path,
                        chunk_index, start_line, end_line, scope, language,
                        content, contextualized_content, embedding, metadata
                    FROM document_chunks
                    WHERE tenant_id = %s AND embedding IS NOT NULL
                    """,
                    (tenant_id,),
                )

        scored: List[Tuple[Dict[str, Any], float]] = []
        for r in rows:
            raw_emb = r.get("embedding")
            if not raw_emb:
                continue
            vec = np.asarray(
                json.loads(raw_emb) if isinstance(raw_emb, str) else raw_emb,
                dtype=np.float32,
            )
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = vec / norm
            score = float(np.dot(q_arr, vec))
            scored.append((self._row_to_chunk_dict(r), round(score, 6)))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def delete_by_document(self, tenant_id: str, document_id: str) -> int:
        with self.db.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM document_chunks WHERE tenant_id = %s AND document_id = %s",
                (tenant_id, document_id),
            )
            return int(cur.rowcount)

    def delete_by_source(self, tenant_id: str, source_id: str) -> int:
        with self.db.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM document_chunks WHERE tenant_id = %s AND source_id = %s",
                (tenant_id, source_id),
            )
            return int(cur.rowcount)

    def health_check(self) -> Dict[str, Any]:
        db_health = self.db.health_check()
        mode = "pgvector_native" if self.db.dialect == "postgresql" else "sqlite_numpy_fallback"
        return {
            "status": db_health["status"],
            "backend": self.backend_name,
            "mode": mode,
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
        }

    @staticmethod
    def _row_to_chunk_dict(row: Dict[str, Any]) -> Dict[str, Any]:
        raw_meta = row.get("metadata", {})
        if isinstance(raw_meta, str):
            try:
                meta = json.loads(raw_meta)
            except Exception:
                meta = {}
        else:
            meta = dict(raw_meta or {})
        meta.setdefault("file_path", row["file_path"])
        meta.setdefault("start_line", row["start_line"])
        meta.setdefault("end_line", row["end_line"])
        meta.setdefault("scope", row["scope"])
        meta.setdefault("language", row["language"])
        return {
            "id": row["id"],
            "tenant_id": row["tenant_id"],
            "source_id": row["source_id"],
            "document_id": row["document_id"],
            "content": row["content"],
            "contextualized_content": row["contextualized_content"],
            "metadata": meta,
        }
