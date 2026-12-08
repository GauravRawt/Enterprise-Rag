import re
import pickle
from pathlib import Path
from typing import List, Dict, Any, Tuple
from rank_bm25 import BM25Okapi

def code_tokenize(text: str) -> List[str]:
    """
    Code-aware tokenizer that splits camelCase, PascalCase, snake_case,
    symbols, and keywords to allow precise identifier matching in BM25.
    """
    # Lowercase & split on non-alphanumeric
    words = re.findall(r"[A-Za-z0-9_]+", text)
    tokens = []
    for word in words:
        tokens.append(word.lower())
        # Split camelCase / PascalCase
        sub_tokens = re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?=[A-Z][a-z0-9]|\b)", word)
        if len(sub_tokens) > 1:
            for st in sub_tokens:
                st_lower = st.lower()
                if len(st_lower) > 1 and st_lower not in tokens:
                    tokens.append(st_lower)
        # Split snake_case
        if "_" in word:
            parts = word.split("_")
            for p in parts:
                p_lower = p.lower()
                if len(p_lower) > 1 and p_lower not in tokens:
                    tokens.append(p_lower)
    return tokens

class BM25SearchEngine:
    """
    Sparse keyword search engine using BM25 with code-aware subtokenization.
    """

    def __init__(self):
        self.bm25: BM25Okapi = None
        self.chunks: List[Dict[str, Any]] = []

    def fit(self, chunks: List[Dict[str, Any]]):
        self.chunks = chunks
        corpus = [code_tokenize(chunk.get("contextualized_content", chunk.get("content", ""))) for chunk in chunks]
        self.bm25 = BM25Okapi(corpus)

    def search(self, query: str, top_k: int = 10) -> List[Tuple[Dict[str, Any], float]]:
        if not self.bm25 or not self.chunks:
            return []
        tokenized_query = code_tokenize(query)
        if not tokenized_query:
            return []
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        
        results = []
        max_score = max(scores) if max(scores) > 0 else 1.0
        for idx in top_indices:
            raw_score = float(scores[idx])
            normalized_score = raw_score / max_score if max_score > 0 else 0.0
            results.append((self.chunks[idx], normalized_score))
        return results

    def save(self, filepath: str):
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"chunks": self.chunks, "bm25": self.bm25}, f)

    @classmethod
    def load(cls, filepath: str) -> "BM25SearchEngine":
        engine = cls()
        with open(filepath, "rb") as f:
            data = pickle.load(f)
            engine.chunks = data["chunks"]
            engine.bm25 = data["bm25"]
        return engine
