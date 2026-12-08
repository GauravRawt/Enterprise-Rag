import os
import json
import numpy as np
import faiss
from pathlib import Path
from typing import List, Dict, Any, Tuple
from fastembed import TextEmbedding

class DenseVectorStore:
    """
    Dense semantic search engine utilizing FastEmbed (BGE / MiniLM ONNX) and FAISS.
    Runs locally on CPU with high throughput and low memory footprint.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self._embedder = None
        self.index: faiss.IndexFlatIP = None
        self.chunks: List[Dict[str, Any]] = []

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = TextEmbedding(model_name=self.model_name)
        return self._embedder

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        generator = self.embedder.embed(texts)
        embeddings = np.array(list(generator), dtype=np.float32)
        # Normalize vectors for cosine similarity via Inner Product
        faiss.normalize_L2(embeddings)
        return embeddings

    def build_index(self, chunks: List[Dict[str, Any]]):
        self.chunks = chunks
        if not chunks:
            return

        texts_to_embed = [
            chunk.get("contextualized_content", chunk.get("content", ""))
            for chunk in chunks
        ]
        
        embeddings = self.embed_texts(texts_to_embed)
        dim = embeddings.shape[1]

        # Use Inner Product (cosine similarity after L2 normalization)
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

    def search(self, query: str, top_k: int = 10) -> List[Tuple[Dict[str, Any], float]]:
        if self.index is None or not self.chunks:
            return []

        query_embedding = self.embed_texts([query])
        scores, indices = self.index.search(query_embedding, min(top_k, len(self.chunks)))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))
        return results

    def save(self, directory: str):
        dir_path = Path(directory)
        dir_path.mkdir(parents=True, exist_ok=True)

        if self.index is not None:
            faiss.write_index(self.index, str(dir_path / "index.faiss"))

        with open(dir_path / "chunks.json", "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, directory: str, model_name: str = "BAAI/bge-small-en-v1.5") -> "DenseVectorStore":
        store = cls(model_name=model_name)
        dir_path = Path(directory)

        index_file = dir_path / "index.faiss"
        chunks_file = dir_path / "chunks.json"

        if index_file.exists():
            store.index = faiss.read_index(str(index_file))

        if chunks_file.exists():
            with open(chunks_file, "r", encoding="utf-8") as f:
                store.chunks = json.load(f)

        return store
