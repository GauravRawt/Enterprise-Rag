"""
Document upload source adapter (`ISourceAdapter`, source_type = `document_upload`).

Uploaded `.pdf`, `.md`/`.markdown` and `.txt` files are stored under
`storage/tenants/{tenant_id}/uploads/{source_id}/` and the *whole folder* is the source's current
document set, so uploading more files into an existing source (or re-uploading a changed file)
is incrementally indexed by the same SHA-256 diff used for repositories.

PDF text is extracted page by page with `pypdf`; pages are joined with a form-feed line so the
document chunker can attach page numbers to every chunk (for page-level citations). Scanned PDFs
without a text layer are reported as skipped rather than failing the whole job.
"""

from __future__ import annotations

import io
import re
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Tuple

from app.config import Settings
from app.db.models import CanonicalDocument, SourceFetchResult
from app.plugins.adapters.fs_utils import looks_binary, normalize_newlines, remove_tree, source_dir
from app.plugins.interfaces import ISourceAdapter
from app.services.ingestion.doc_chunker import PAGE_BREAK

ALLOWED_EXTENSIONS = {".pdf": "pdf", ".md": "markdown", ".markdown": "markdown", ".txt": "text"}
MAX_PDF_PAGES = 2000


def sanitize_filename(filename: str) -> str:
    """Reduce an uploaded filename to a safe basename with an allowed extension."""
    base = PurePosixPath((filename or "").replace("\\", "/")).name
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).lstrip(".")
    if not base or len(base) > 150:
        raise ValueError(f"Invalid file name: {filename!r}")
    ext = Path(base).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext or filename}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )
    return base


def extract_pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ValueError("PDF is password protected") from exc
    pages = []
    for idx, page in enumerate(reader.pages):
        if idx >= MAX_PDF_PAGES:
            break
        pages.append((page.extract_text() or "").strip())
    return f"\n{PAGE_BREAK}\n".join(pages)


class DocumentUploadAdapter(ISourceAdapter):
    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def source_type(self) -> str:
        return "document_upload"

    def upload_dir(self, tenant_id: str, source_id: str) -> Path:
        return source_dir(self.settings, tenant_id, "uploads", source_id)

    def validate_uploads(self, files: List[Tuple[str, bytes]]) -> List[Tuple[str, bytes]]:
        """Validate every file before anything is written (all-or-nothing)."""
        if not files:
            raise ValueError("At least one file is required.")
        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        cleaned: List[Tuple[str, bytes]] = []
        seen = set()
        for name, data in files:
            safe = sanitize_filename(name)
            if safe in seen:
                raise ValueError(f"Duplicate file name in upload: {safe}")
            seen.add(safe)
            if not data:
                raise ValueError(f"File '{safe}' is empty.")
            if len(data) > max_bytes:
                raise ValueError(f"File '{safe}' exceeds the {self.settings.max_upload_mb} MB limit.")
            if ALLOWED_EXTENSIONS[Path(safe).suffix.lower()] == "pdf":
                if not data.startswith(b"%PDF"):
                    raise ValueError(f"File '{safe}' is not a valid PDF.")
            elif looks_binary(data):
                raise ValueError(f"File '{safe}' looks binary, expected text.")
            cleaned.append((safe, data))
        return cleaned

    def save_uploads(self, tenant_id: str, source_id: str, files: List[Tuple[str, bytes]]) -> List[str]:
        cleaned = self.validate_uploads(files)
        target = self.upload_dir(tenant_id, source_id)
        target.mkdir(parents=True, exist_ok=True)
        for name, data in cleaned:
            (target / name).write_bytes(data)
        return [name for name, _ in cleaned]

    def validate_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        files = [sanitize_filename(f) for f in config.get("files", [])]
        if not files:
            raise ValueError("Upload ingestion requires at least one file.")
        return {"files": files}

    def fetch_documents(self, tenant_id: str, source_id: str, config: Dict[str, Any]) -> SourceFetchResult:
        folder = self.upload_dir(tenant_id, source_id)
        if not folder.exists():
            raise FileNotFoundError("Uploaded files are no longer available for this source.")

        documents: List[CanonicalDocument] = []
        skipped: List[Dict[str, str]] = []
        for path in sorted(p for p in folder.iterdir() if p.is_file() and not p.is_symlink()):
            ext = path.suffix.lower()
            kind = ALLOWED_EXTENSIONS.get(ext)
            if kind is None:
                continue
            data = path.read_bytes()
            try:
                if kind == "pdf":
                    text = normalize_newlines(extract_pdf_text(data))
                    language = "pdf"
                else:
                    text = normalize_newlines(data.decode("utf-8", errors="replace"))
                    language = kind
            except Exception as exc:
                skipped.append({"path": path.name, "reason": f"unreadable: {exc}"[:200]})
                continue
            if not text.replace(PAGE_BREAK, "").strip():
                skipped.append({"path": path.name, "reason": "no extractable text (scanned PDF?)"})
                continue
            documents.append(
                CanonicalDocument(
                    path=path.name,
                    content=text,
                    language=language,
                    doc_type="document",
                    metadata={"size_bytes": len(data), "file_type": kind},
                )
            )

        if not documents:
            reasons = "; ".join(f"{s['path']}: {s['reason']}" for s in skipped) or "no files"
            raise ValueError(f"No readable documents in upload ({reasons}).")
        return SourceFetchResult(
            documents=documents,
            skipped=skipped,
            metadata={"file_count": len(documents), "file_types": sorted({d.language for d in documents})},
        )

    def delete_artifacts(self, tenant_id: str, source_id: str) -> None:
        remove_tree(self.upload_dir(tenant_id, source_id))
