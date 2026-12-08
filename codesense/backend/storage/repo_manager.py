import os
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional

STORAGE_ROOT = Path("storage")

def sanitize_repo_id(repo_url: str) -> str:
    """
    Converts a repo URL (e.g. https://github.com/owner/my-repo.git)
    into a clean identifier: 'owner_my-repo'.
    """
    cleaned = repo_url.rstrip("/").removesuffix(".git")
    parts = cleaned.split("/")
    if len(parts) >= 2:
        return f"{parts[-2]}_{parts[-1]}".replace(".", "_").replace(":", "_")
    return re.sub(r"[^a-zA-Z0-9_-]", "_", cleaned)

class RepoManager:
    """
    Manages multi-repository storage, isolated vector and BM25 indices,
    AST symbol catalogs, and registry metadata.
    """

    def __init__(self, storage_root: Path = STORAGE_ROOT):
        self.storage_root = storage_root
        self.repos_dir = self.storage_root / "repos"
        self.indices_dir = self.storage_root / "indices"
        self.registry_file = self.storage_root / "registry.json"

        self.repos_dir.mkdir(parents=True, exist_ok=True)
        self.indices_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_registry()

    def _ensure_registry(self):
        if not self.registry_file.exists():
            self._save_registry({"active_repo_id": None, "repositories": {}})

    def _load_registry(self) -> Dict[str, Any]:
        try:
            with open(self.registry_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {"active_repo_id": None, "repositories": {}}

    def _save_registry(self, data: Dict[str, Any]):
        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def get_repo_dir(self, repo_id: str) -> Path:
        return self.repos_dir / repo_id

    def get_index_dir(self, repo_id: str) -> Path:
        return self.indices_dir / repo_id

    def is_indexed(self, repo_id: str) -> bool:
        index_dir = self.get_index_dir(repo_id)
        return (
            (index_dir / "index.faiss").exists() and
            (index_dir / "bm25.pkl").exists() and
            (index_dir / "chunks.json").exists()
        )

    def register_repo(self, repo_url: str, file_count: int, chunk_count: int, report: Dict[str, Any]) -> str:
        repo_id = sanitize_repo_id(repo_url)
        reg = self._load_registry()
        reg["active_repo_id"] = repo_id
        reg["repositories"][repo_id] = {
            "repo_id": repo_id,
            "repo_url": repo_url,
            "file_count": file_count,
            "chunk_count": chunk_count,
            "report": report
        }
        self._save_registry(reg)
        return repo_id

    def set_active_repo(self, repo_id: str) -> bool:
        reg = self._load_registry()
        if repo_id in reg["repositories"]:
            reg["active_repo_id"] = repo_id
            self._save_registry(reg)
            return True
        return False

    def get_active_repo_id(self) -> Optional[str]:
        reg = self._load_registry()
        return reg.get("active_repo_id")

    def list_repositories(self) -> List[Dict[str, Any]]:
        reg = self._load_registry()
        return list(reg.get("repositories", {}).values())

    def get_repo_metadata(self, repo_id: str) -> Optional[Dict[str, Any]]:
        reg = self._load_registry()
        return reg.get("repositories", {}).get(repo_id)
