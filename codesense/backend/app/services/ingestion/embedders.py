"""
Text embedding providers shared by ingestion (chunks) and, from Phase 3, the semantic cache.

- `FastEmbedEmbedder`: ONNX `BAAI/bge-small-en-v1.5` (384-d) via `fastembed`. Model is loaded
  lazily on first use (downloads ~130 MB once into the fastembed cache).
- `HashingEmbedder`: deterministic, dependency-free feature hashing of code-aware tokens and
  token bigrams into a fixed-dimension signed vector. No network, no model download, so tests and
  air-gapped demos work. Quality is lexical (similar to BM25), not semantic.

Both return L2-normalised float32 arrays of shape (n, dim).
"""

from __future__ import annotations

import hashlib
import math
import threading
from abc import ABC, abstractmethod
from typing import Any, List

import numpy as np

from app.config import Settings
from app.plugins.keyword_search.tokenizer import code_tokenize


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


class Embedder(ABC):
    dim: int
    name: str

    @abstractmethod
    def embed(self, texts: List[str]) -> np.ndarray:
        """Embed texts into an (n, dim) L2-normalised float32 matrix."""

    def __call__(self, texts: List[str]) -> np.ndarray:
        return self.embed(texts)


class HashingEmbedder(Embedder):
    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _bucket(self, feature: str) -> tuple:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        return value % self.dim, (1.0 if (value >> 63) & 1 else -1.0)

    def embed(self, texts: List[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = code_tokenize(text)
            counts: dict = {}
            for tok in tokens:
                counts[tok] = counts.get(tok, 0) + 1
            for a, b in zip(tokens, tokens[1:]):
                key = f"{a}␟{b}"
                counts[key] = counts.get(key, 0) + 0.5
            for feature, tf in counts.items():
                idx, sign = self._bucket(feature)
                out[row, idx] += sign * (1.0 + math.log(tf)) if tf >= 1 else sign * tf
        return _l2_normalize(out)


class FastEmbedEmbedder(Embedder):
    def __init__(self, model_name: str, dim: int):
        self.model_name = model_name
        self.dim = dim
        self.name = model_name
        self._model: Any = None
        self._lock = threading.Lock()

    def _get_model(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import TextEmbedding

                    self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = np.array(list(self._get_model().embed(texts)), dtype=np.float32)
        if vectors.shape[1] != self.dim:
            raise ValueError(
                f"Embedding model '{self.model_name}' produced {vectors.shape[1]}-d vectors but "
                f"EMBEDDING_DIM={self.dim}. Fix EMBEDDING_DIM (the pgvector column width)."
            )
        return _l2_normalize(vectors)


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "hash":
        return HashingEmbedder(dim=settings.embedding_dim)
    return FastEmbedEmbedder(model_name=settings.embedding_model, dim=settings.embedding_dim)
