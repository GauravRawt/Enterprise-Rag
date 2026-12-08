import re
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from retrieval.hybrid_retriever import HybridRetriever
from storage.repo_manager import RepoManager

class AgentTools:
    """
    Suite of deterministic tools for the Codebase RAG Agent:
    - Hybrid Search (Dense + BM25 + RRF + Neural Reranker)
    - AST Symbol Catalog Lookup
    - Line-bounded File Reader
    - Codebase-wide Grep / Regex Search
    - Repository Structure & Architecture Map
    """

    def __init__(self, repo_manager: RepoManager, active_retriever: Optional[HybridRetriever] = None):
        self.repo_manager = repo_manager
        self.retriever = active_retriever

    def set_retriever(self, retriever: HybridRetriever):
        self.retriever = retriever

    def hybrid_search_code(
        self,
        query: str,
        top_k: int = 5,
        alpha: float = 0.5,
        use_reranker: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Executes hybrid search (dense semantic + BM25 keyword + neural reranking).
        """
        if not self.retriever:
            return []
        return self.retriever.search(
            query=query,
            top_k=top_k,
            alpha=alpha,
            use_reranker=use_reranker
        )

    def lookup_symbol(self, symbol_name: str, repo_id: str) -> List[Dict[str, Any]]:
        """
        Searches the AST symbol catalog for classes, functions, or methods matching symbol_name.
        """
        index_dir = self.repo_manager.get_index_dir(repo_id)
        symbols_file = index_dir / "symbols.json"
        if not symbols_file.exists():
            return []

        try:
            with open(symbols_file, "r", encoding="utf-8") as f:
                all_symbols = json.load(f)

            pattern = re.compile(re.escape(symbol_name), re.IGNORECASE)
            matches = [
                sym for sym in all_symbols
                if pattern.search(sym.get("name", ""))
            ]
            return matches[:10]
        except Exception as e:
            print(f"Error looking up symbol: {e}")
            return []

    def read_file_lines(
        self,
        repo_id: str,
        file_path: str,
        start_line: int = 1,
        end_line: int = 100
    ) -> Dict[str, Any]:
        """
        Reads lines [start_line, end_line] of a file with line numbers.
        """
        repo_dir = self.repo_manager.get_repo_dir(repo_id)
        target_file = repo_dir / file_path

        if not target_file.exists():
            return {"error": f"File '{file_path}' does not exist in repository."}

        try:
            with open(target_file, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()

            total_lines = len(lines)
            s = max(1, start_line)
            e = min(total_lines, end_line)

            selected_lines = [
                f"{line_num:4d} | {lines[line_num - 1]}"
                for line_num in range(s, e + 1)
            ]

            return {
                "file_path": file_path,
                "start_line": s,
                "end_line": e,
                "total_lines": total_lines,
                "content": "".join(selected_lines)
            }
        except Exception as e:
            return {"error": f"Failed to read file '{file_path}': {str(e)}"}

    def grep_code(
        self,
        repo_id: str,
        pattern: str,
        file_extension: Optional[str] = None,
        max_matches: int = 15
    ) -> List[Dict[str, Any]]:
        """
        Performs regex / string search across the repository.
        """
        repo_dir = self.repo_manager.get_repo_dir(repo_id)
        if not repo_dir.exists():
            return []

        results = []
        try:
            regex = re.compile(pattern, re.IGNORECASE)
            for file_path in repo_dir.rglob("*"):
                if file_path.is_file():
                    if file_extension and not file_path.name.endswith(file_extension):
                        continue
                    if any(part in {".git", "node_modules", "__pycache__", "venv"} for part in file_path.parts):
                        continue

                    rel_path = str(file_path.relative_to(repo_dir)).replace("\\", "/")
                    try:
                        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                            for idx, line in enumerate(f, start=1):
                                if regex.search(line):
                                    results.append({
                                        "file_path": rel_path,
                                        "line_number": idx,
                                        "line_content": line.strip()
                                    })
                                    if len(results) >= max_matches:
                                        return results
                    except Exception:
                        continue
        except Exception as e:
            print(f"Grep error: {e}")
        return results

    def get_repo_map(self, repo_id: str) -> Dict[str, Any]:
        """
        Returns an architectural overview and file tree summary.
        """
        metadata = self.repo_manager.get_repo_metadata(repo_id)
        if metadata and "report" in metadata:
            return metadata["report"]
        return {}
