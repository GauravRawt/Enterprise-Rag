"""
Tenant-scoped BM25 keyword search (`IKeywordSearch`), refactored from v2.0 `BM25SearchEngine`.

Design:
- **No on-disk index.** v2 pickled indexes to disk (a code-execution risk if tampered with, and a
  second copy of the data to keep in sync). Here `document_chunks` in PostgreSQL is the single
  source of truth: an index is built lazily per (tenant_id, source_id) from the DB on first search,
  cached in memory, and invalidated after re-indexing or deletion. Deleting a source therefore
  needs no file cleanup and survives restarts for free.
- **Inverted index BM25 (Okapi, k1=1.2, b=0.75) with Lucene IDF** `log(1 + (N - df + 0.5)/(df + 0.5))`,
  which is always positive. (`rank_bm25.BM25Okapi` gives IDF 0 for a term present in exactly half
  of the documents, so small corpora silently return nothing.) Only documents containing at least
  one query term are scored.
- Scores are normalized to (0, 1] by the top hit, matching the v2 contract used by hybrid fusion.
"""

from __future__ import annotations

import math
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.plugins.interfaces import IKeywordSearch
from app.plugins.keyword_search.tokenizer import code_tokenize

ChunkLoader = Callable[[str, str], List[Dict[str, Any]]]


@dataclass
class _SourceIndex:
    chunks: List[Dict[str, Any]]
    postings: Dict[str, List[Tuple[int, int]]]  # term -> [(chunk_idx, tf)]
    doc_lens: List[int]
    avg_len: float


class BM25KeywordStore(IKeywordSearch):
    def __init__(self, chunk_loader: ChunkLoader, k1: float = 1.2, b: float = 0.75):
        self._load_chunks = chunk_loader
        self.k1 = k1
        self.b = b
        self._indexes: Dict[Tuple[str, str], _SourceIndex] = {}
        # Bumped on every invalidation so a lazy build that raced with re-indexing is not cached
        self._generation: Dict[Tuple[str, str], int] = defaultdict(int)
        self._lock = threading.RLock()

    @property
    def backend_name(self) -> str:
        return "bm25"

    @staticmethod
    def _build(chunks: List[Dict[str, Any]]) -> _SourceIndex:
        postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        doc_lens: List[int] = []
        for idx, chunk in enumerate(chunks):
            tokens = code_tokenize(chunk.get("contextualized_content") or chunk.get("content", ""))
            doc_lens.append(len(tokens))
            for term, tf in Counter(tokens).items():
                postings[term].append((idx, tf))
        avg = (sum(doc_lens) / len(doc_lens)) if doc_lens else 0.0
        return _SourceIndex(chunks=chunks, postings=dict(postings), doc_lens=doc_lens, avg_len=avg or 1.0)

    def index_chunks(self, tenant_id: str, source_id: str, chunks: List[Dict[str, Any]]) -> int:
        """Build the index from an explicit, complete chunk list for the source."""
        index = self._build(chunks)
        with self._lock:
            self._indexes[(tenant_id, source_id)] = index
        return len(chunks)

    def _get_index(self, tenant_id: str, source_id: str) -> _SourceIndex:
        key = (tenant_id, source_id)
        with self._lock:
            index = self._indexes.get(key)
            generation = self._generation[key]
        if index is None:
            index = self._build(self._load_chunks(tenant_id, source_id))
            with self._lock:
                if self._generation[key] == generation:
                    index = self._indexes.setdefault(key, index)
        return index

    def search(
        self,
        tenant_id: str,
        source_id: str,
        query: str,
        top_k: int = 10,
    ) -> List[Tuple[Dict[str, Any], float]]:
        index = self._get_index(tenant_id, source_id)
        n_docs = len(index.chunks)
        terms = set(code_tokenize(query))
        if not n_docs or not terms:
            return []

        scores: Dict[int, float] = defaultdict(float)
        for term in terms:
            posting = index.postings.get(term)
            if not posting:
                continue
            df = len(posting)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for doc_idx, tf in posting:
                norm = self.k1 * (1 - self.b + self.b * index.doc_lens[doc_idx] / index.avg_len)
                scores[doc_idx] += idf * (tf * (self.k1 + 1)) / (tf + norm)

        if not scores:
            return []
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        top = ranked[0][1] or 1.0
        return [(index.chunks[i], round(score / top, 6)) for i, score in ranked]

    def invalidate(self, tenant_id: str, source_id: str) -> None:
        with self._lock:
            self._indexes.pop((tenant_id, source_id), None)
            self._generation[(tenant_id, source_id)] += 1

    def delete_by_source(self, tenant_id: str, source_id: str) -> None:
        # Chunks themselves are removed from PostgreSQL by the FK cascade; only the cache remains.
        self.invalidate(tenant_id, source_id)

    def cached_sources(self, tenant_id: Optional[str] = None) -> List[Tuple[str, str]]:
        with self._lock:
            return [k for k in self._indexes if tenant_id is None or k[0] == tenant_id]

    def health_check(self) -> Dict[str, Any]:
        with self._lock:
            cached = len(self._indexes)
        return {"status": "healthy", "backend": self.backend_name, "cached_indexes": cached}
