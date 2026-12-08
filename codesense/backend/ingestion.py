import os
import json
import shutil
from pathlib import Path
from typing import Dict, Any, List
from git import Repo

from parser.code_chunker import SyntaxAwareChunker, CodeChunk
from parser.symbol_extractor import SymbolExtractor
from retrieval.vector_store import DenseVectorStore
from retrieval.bm25_search import BM25SearchEngine
from storage.repo_manager import RepoManager, sanitize_repo_id

IGNORE_DIRS = {
    ".git", "node_modules", "__pycache__", "dist", "build", "venv", ".venv",
    "env", ".next", ".turbo", "target", "vendor", ".idea", ".vscode"
}
IGNORE_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".lock",
    ".pyc", ".pdf", ".zip", ".tar", ".gz", ".exe", ".dll", ".so",
    ".dylib", ".woff", ".woff2", ".ttf", ".eot", ".mp4", ".mp3"
}

EXTENSION_LANGUAGE_MAP = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".html": "html",
    ".css": "css",
    ".cpp": "cpp",
    ".c": "c",
    ".h": "c",
    ".hpp": "cpp",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".php": "php",
    ".rb": "ruby",
    ".md": "markdown",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".sql": "sql",
    ".sh": "bash"
}

def detect_ecosystem(repo_dir: Path) -> List[str]:
    """Detects frameworks and technologies used in the repository."""
    tags = []
    if (repo_dir / "package.json").exists():
        try:
            with open(repo_dir / "package.json", "r", encoding="utf-8") as f:
                pj = json.load(f)
                deps = {**pj.get("dependencies", {}), **pj.get("devDependencies", {})}
                if "react" in deps: tags.append("React")
                if "next" in deps: tags.append("Next.js")
                if "vue" in deps: tags.append("Vue")
                if "express" in deps: tags.append("Express.js")
                if "typescript" in deps: tags.append("TypeScript")
                if "tailwindcss" in deps: tags.append("Tailwind CSS")
        except Exception:
            pass

    if (repo_dir / "requirements.txt").exists() or (repo_dir / "pyproject.toml").exists():
        req_file = repo_dir / "requirements.txt"
        if req_file.exists():
            try:
                with open(req_file, "r", encoding="utf-8") as f:
                    content = f.read().lower()
                    if "fastapi" in content: tags.append("FastAPI")
                    if "flask" in content: tags.append("Flask")
                    if "django" in content: tags.append("Django")
                    if "torch" in content or "pytorch" in content: tags.append("PyTorch")
                    if "langchain" in content: tags.append("LangChain")
                    if "streamlit" in content: tags.append("Streamlit")
            except Exception:
                pass

    if (repo_dir / "Dockerfile").exists() or (repo_dir / "docker-compose.yml").exists():
        tags.append("Docker")
    if (repo_dir / "Cargo.toml").exists():
        tags.append("Rust Cargo")
    if (repo_dir / "go.mod").exists():
        tags.append("Go Modules")

    return list(set(tags))

def run_ingestion_pipeline(repo_url: str, repo_manager: RepoManager) -> Dict[str, Any]:
    """
    Complete Modern Ingestion Pipeline:
    1. Clone or pull repo into storage/repos/{repo_id}
    2. Contextual syntax chunking
    3. AST symbol table extraction
    4. Dense vector indexing (FAISS)
    5. Sparse BM25 indexing
    6. Architecture & intelligence report generation
    7. Registry update
    """
    repo_id = sanitize_repo_id(repo_url)
    repo_dir = repo_manager.get_repo_dir(repo_id)
    index_dir = repo_manager.get_index_dir(repo_id)

    # 1. Clone or update repository
    if repo_dir.exists() and (repo_dir / ".git").exists():
        print(f"Repository already cloned at {repo_dir}. Pulling latest changes...")
        try:
            repo = Repo(repo_dir)
            repo.remotes.origin.pull()
        except Exception as e:
            print(f"Notice: git pull failed ({e}). Proceeding with existing files.")
    else:
        print(f"Cloning {repo_url} into {repo_dir}...")
        shutil.rmtree(repo_dir, ignore_errors=True)
        repo_dir.mkdir(parents=True, exist_ok=True)
        Repo.clone_from(repo_url, str(repo_dir))

    # 2. Walk directory & process files
    chunker = SyntaxAwareChunker(target_chunk_size=600, chunk_overlap=80)
    all_chunks: List[Dict[str, Any]] = []
    all_symbols: List[Dict[str, Any]] = []
    file_count = 0
    total_loc = 0
    languages_counter: Dict[str, int] = {}
    file_chunk_counts: Dict[str, int] = {}

    for root, dirs, files in os.walk(repo_dir):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]

        for file in files:
            file_path = Path(root) / file
            ext = file_path.suffix.lower()

            if ext in IGNORE_EXTS:
                continue

            rel_path = str(file_path.relative_to(repo_dir)).replace("\\", "/")
            lang = EXTENSION_LANGUAGE_MAP.get(ext, ext.lstrip("."))

            try:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()

                if not content.strip():
                    continue

                file_count += 1
                lines = content.splitlines()
                total_loc += len(lines)
                languages_counter[lang] = languages_counter.get(lang, 0) + 1

                # Chunking with contextual header
                chunks = chunker.chunk_file(content, rel_path, lang)
                chunk_dicts = [c.to_dict() for c in chunks]
                all_chunks.extend(chunk_dicts)
                file_chunk_counts[rel_path] = len(chunks)

                # AST Symbol Extraction
                symbols = SymbolExtractor.extract_symbols(content, rel_path, lang)
                all_symbols.extend(symbols)

            except Exception as e:
                print(f"Skipping {rel_path} due to error: {e}")

    # 3. Dense Embeddings & FAISS Index
    index_dir.mkdir(parents=True, exist_ok=True)
    print(f"Building dense vector store for {len(all_chunks)} chunks...")
    vector_store = DenseVectorStore()
    vector_store.build_index(all_chunks)
    vector_store.save(str(index_dir))

    # 4. Sparse BM25 Index
    print("Building BM25 keyword index...")
    bm25_engine = BM25SearchEngine()
    bm25_engine.fit(all_chunks)
    bm25_engine.save(str(index_dir / "bm25.pkl"))

    # 5. Save AST Symbols
    with open(index_dir / "symbols.json", "w", encoding="utf-8") as f:
        json.dump(all_symbols, f, indent=2)

    # 6. Generate Intelligence Report
    top_complex_files = [
        {"file_path": k, "chunk_count": v}
        for k, v in sorted(file_chunk_counts.items(), key=lambda item: item[1], reverse=True)[:10]
    ]

    entry_point_candidates = {
        "main.py", "app.py", "index.js", "index.ts", "server.js", "app.js",
        "manage.py", "setup.py", "wsgi.py", "asgi.py", "main.go", "src/main.rs"
    }
    entry_points = [
        path for path in file_chunk_counts.keys()
        if Path(path).name.lower() in entry_point_candidates or path in entry_point_candidates
    ]

    ecosystem = detect_ecosystem(repo_dir)

    readme_path = repo_dir / "README.md"
    readme_snippet = "No README provided."
    if readme_path.exists():
        try:
            with open(readme_path, "r", encoding="utf-8", errors="ignore") as f:
                readme_snippet = f.read()[:600].strip()
        except Exception:
            pass

    report = {
        "repo_id": repo_id,
        "repo_url": repo_url,
        "file_count": file_count,
        "total_loc": total_loc,
        "chunk_count": len(all_chunks),
        "symbol_count": len(all_symbols),
        "languages": languages_counter,
        "ecosystem": ecosystem,
        "top_complex_files": top_complex_files,
        "entry_points": entry_points,
        "readme_snippet": readme_snippet
    }

    with open(index_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # 7. Register in RepoManager
    repo_manager.register_repo(repo_url, file_count, len(all_chunks), report)

    return {
        "status": "success",
        "repo_id": repo_id,
        "file_count": file_count,
        "chunk_count": len(all_chunks),
        "symbol_count": len(all_symbols),
        "report": report
    }