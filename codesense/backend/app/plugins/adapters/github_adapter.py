"""
GitHub repository source adapter (`ISourceAdapter`, source_type = `github_repo`).

Clones (or fast-forwards) a repository into the tenant-isolated directory
`storage/tenants/{tenant_id}/repos/{source_id}` and normalizes every eligible file into a
`CanonicalDocument`. File filtering rules (ignored directories/extensions, language map, ecosystem
detection) are carried over from the v2.0 `ingestion.py` pipeline.

Security / robustness:
- Only `https://` URLs on `ALLOWED_GIT_HOSTS` (default github.com) of the form `/{owner}/{repo}`;
  URLs with embedded credentials are rejected so tokens are never persisted in the database.
- Local paths / `file://` URLs only when `ALLOW_LOCAL_REPO_PATHS=true` (tests, offline demos).
- Branch names are validated (no leading `-`) to prevent git option injection.
- Shallow clones (`GIT_CLONE_DEPTH`, default 1); git never prompts for credentials.
- Symlinks are skipped (no escaping the clone directory); binaries, oversized files, and files
  beyond `MAX_REPO_FILES` / `MAX_SOURCE_TOTAL_MB` are skipped and reported.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from app.config import Settings
from app.db.models import CanonicalDocument, SourceFetchResult
from app.plugins.adapters.fs_utils import looks_binary, normalize_newlines, remove_tree, source_dir
from app.plugins.interfaces import ISourceAdapter

IGNORE_DIRS = {
    ".git", "node_modules", "__pycache__", "dist", "build", "venv", ".venv", "env", ".next",
    ".turbo", "target", "vendor", ".idea", ".vscode", ".mypy_cache", ".pytest_cache", "coverage",
}
IGNORE_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".lock", ".pyc", ".pdf", ".zip",
    ".tar", ".gz", ".exe", ".dll", ".so", ".dylib", ".woff", ".woff2", ".ttf", ".eot", ".mp4",
    ".mp3", ".bin", ".jar", ".class", ".pkl", ".npy", ".parquet", ".sqlite", ".sqlite3", ".db",
}
IGNORE_SUFFIXES = (".min.js", ".min.css", ".map")
IGNORE_FILES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "Cargo.lock"}

EXTENSION_LANGUAGE_MAP = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript",
    ".cjs": "javascript", ".ts": "typescript", ".tsx": "typescript", ".html": "html",
    ".css": "css", ".cpp": "cpp", ".c": "c", ".h": "c", ".hpp": "cpp", ".java": "java",
    ".go": "go", ".rs": "rust", ".php": "php", ".rb": "ruby", ".md": "markdown",
    ".markdown": "markdown", ".rst": "text", ".txt": "text", ".json": "json", ".yaml": "yaml",
    ".yml": "yaml", ".toml": "toml", ".sql": "sql", ".sh": "bash", ".kt": "kotlin", ".cs": "csharp",
}
DOCUMENT_EXTS = {".md", ".markdown", ".rst", ".txt"}

_REPO_PATH_RE = re.compile(r"^/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?$")
_BRANCH_RE = re.compile(r"^(?!-)[A-Za-z0-9._/-]{1,200}$")


def detect_ecosystem(repo_dir: Path) -> List[str]:
    """Detect frameworks and technologies used in the repository (from v2.0)."""
    tags = []
    package_json = repo_dir / "package.json"
    if package_json.exists():
        try:
            pj = json.loads(package_json.read_text(encoding="utf-8", errors="ignore"))
            deps = {**pj.get("dependencies", {}), **pj.get("devDependencies", {})}
            for dep, tag in (("react", "React"), ("next", "Next.js"), ("vue", "Vue"),
                             ("express", "Express.js"), ("typescript", "TypeScript"),
                             ("tailwindcss", "Tailwind CSS")):
                if dep in deps:
                    tags.append(tag)
        except Exception:
            pass
    requirements = repo_dir / "requirements.txt"
    pyproject = repo_dir / "pyproject.toml"
    py_text = ""
    for f in (requirements, pyproject):
        if f.exists():
            py_text += f.read_text(encoding="utf-8", errors="ignore").lower()
    for dep, tag in (("fastapi", "FastAPI"), ("flask", "Flask"), ("django", "Django"),
                     ("torch", "PyTorch"), ("langchain", "LangChain"), ("streamlit", "Streamlit")):
        if dep in py_text:
            tags.append(tag)
    if (repo_dir / "Dockerfile").exists() or (repo_dir / "docker-compose.yml").exists():
        tags.append("Docker")
    if (repo_dir / "Cargo.toml").exists():
        tags.append("Rust Cargo")
    if (repo_dir / "go.mod").exists():
        tags.append("Go Modules")
    return sorted(set(tags))


class GitHubRepoAdapter(ISourceAdapter):
    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def source_type(self) -> str:
        return "github_repo"

    # ------------------------------------------------------------------ validation
    def normalize_url(self, repo_url: str) -> str:
        raw = (repo_url or "").strip()
        if not raw:
            raise ValueError("repo_url is required.")

        is_local = raw.startswith("file://") or (not re.match(r"^[a-z][a-z0-9+.-]*://", raw, re.I))
        if is_local:
            if not self.settings.allow_local_repo_paths:
                raise ValueError(
                    "Only https:// repository URLs are allowed (local paths are disabled; "
                    "set ALLOW_LOCAL_REPO_PATHS=true for offline demos)."
                )
            local = Path(raw[len("file://"):] if raw.startswith("file://") else raw).expanduser().resolve()
            if not (local / ".git").exists():
                raise ValueError(f"Local path is not a git repository: {local}")
            return local.as_posix()

        parsed = urlparse(raw)
        if parsed.scheme.lower() != "https":
            raise ValueError("Repository URL must use https://")
        if parsed.username or parsed.password:
            raise ValueError("Repository URL must not contain credentials.")
        host = (parsed.hostname or "").lower()
        if host not in self.settings.allowed_git_host_list:
            raise ValueError(
                f"Host '{host}' is not allowed. Allowed hosts: {', '.join(self.settings.allowed_git_host_list)}"
            )
        match = _REPO_PATH_RE.match(parsed.path or "")
        if not match or parsed.query or parsed.fragment:
            raise ValueError("Repository URL must look like https://github.com/{owner}/{repo}")
        return f"https://{host}/{match.group(1)}/{match.group(2)}"

    def validate_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        url = self.normalize_url(str(config.get("repo_url", "")))
        branch = config.get("branch")
        if branch is not None:
            branch = str(branch).strip() or None
        if branch and (not _BRANCH_RE.match(branch) or ".." in branch):
            raise ValueError("Invalid branch name.")
        return {"repo_url": url, "branch": branch}

    @staticmethod
    def default_name(normalized_url: str) -> str:
        parts = normalized_url.rstrip("/").split("/")
        return "/".join(parts[-2:]) if len(parts) >= 2 else normalized_url

    # ------------------------------------------------------------------ fetching
    def _sync_repo(self, url: str, branch: Optional[str], target: Path) -> Any:
        from git import GitCommandError, Repo

        env = {"GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never", "GIT_ASKPASS": "echo"}
        is_local = not url.startswith("https://")
        depth = self.settings.git_clone_depth
        try:
            if (target / ".git").exists():
                repo = Repo(target)
                with repo.git.custom_environment(**env):
                    args = ["origin", branch or "HEAD"]
                    if depth and not is_local:
                        args = ["--depth", str(depth)] + args
                    repo.git.fetch(*args)
                    repo.git.reset("--hard", "FETCH_HEAD")
                    repo.git.clean("-fdx")
                return repo
            remove_tree(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            kwargs: Dict[str, Any] = {"env": env}
            if depth and not is_local:
                kwargs["depth"] = depth
            if branch:
                kwargs["branch"] = branch
                kwargs["single_branch"] = True
            return Repo.clone_from(url, str(target), **kwargs)
        except GitCommandError as exc:
            detail = (exc.stderr or str(exc)).strip().replace("\n", " ")[:500]
            raise RuntimeError(f"git failed for {url}: {detail}") from exc

    def fetch_documents(self, tenant_id: str, source_id: str, config: Dict[str, Any]) -> SourceFetchResult:
        cfg = self.validate_config(config)
        target = source_dir(self.settings, tenant_id, "repos", source_id)
        repo = self._sync_repo(cfg["repo_url"], cfg["branch"], target)
        try:
            commit = repo.head.commit.hexsha
        except Exception:
            commit = None
        finally:
            # GitPython keeps `git cat-file` helper processes alive with cwd inside the clone; on
            # Windows they lock the directory (breaking later deletes) until the Repo is closed.
            repo.close()

        max_file_bytes = self.settings.max_file_kb * 1024
        max_total_bytes = self.settings.max_source_total_mb * 1024 * 1024
        documents: List[CanonicalDocument] = []
        skipped: List[Dict[str, str]] = []
        total_bytes = 0
        truncated = False

        for root, dirs, files in os.walk(target):
            root_path = Path(root)
            dirs[:] = sorted(d for d in dirs if d not in IGNORE_DIRS and not (root_path / d).is_symlink())
            for name in sorted(files):
                path = root_path / name
                rel = path.relative_to(target).as_posix()
                ext = path.suffix.lower()
                if ext in IGNORE_EXTS or name in IGNORE_FILES or name.endswith(IGNORE_SUFFIXES):
                    continue
                if path.is_symlink():
                    skipped.append({"path": rel, "reason": "symlink"})
                    continue
                size = path.stat().st_size
                if size == 0:
                    continue
                if size > max_file_bytes:
                    skipped.append({"path": rel, "reason": f"larger than {self.settings.max_file_kb} KB"})
                    continue
                if len(documents) >= self.settings.max_repo_files or total_bytes + size > max_total_bytes:
                    truncated = True
                    break
                raw = path.read_bytes()
                if looks_binary(raw):
                    skipped.append({"path": rel, "reason": "binary"})
                    continue
                text = normalize_newlines(raw.decode("utf-8", errors="replace"))
                if not text.strip():
                    continue
                total_bytes += size
                documents.append(
                    CanonicalDocument(
                        path=rel,
                        content=text,
                        language=EXTENSION_LANGUAGE_MAP.get(ext, ext.lstrip(".") or "text"),
                        doc_type="document" if ext in DOCUMENT_EXTS else "code",
                        metadata={"size_bytes": size},
                    )
                )
            if truncated:
                break

        languages = Counter(d.language for d in documents)
        return SourceFetchResult(
            documents=documents,
            skipped=skipped,
            metadata={
                "repo_url": cfg["repo_url"],
                "branch": cfg["branch"],
                "commit": commit,
                "ecosystem": detect_ecosystem(target),
                "languages": dict(languages.most_common()),
                "total_bytes": total_bytes,
                "truncated": truncated,
            },
        )

    def delete_artifacts(self, tenant_id: str, source_id: str) -> None:
        remove_tree(source_dir(self.settings, tenant_id, "repos", source_id))
