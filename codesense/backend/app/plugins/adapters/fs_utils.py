"""Filesystem helpers shared by source adapters (tenant-isolated storage layout)."""

from __future__ import annotations

import os
import re
import shutil
import stat
import sys
from pathlib import Path

from app.config import Settings

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
BOM, CRLF, CR, LF = chr(0xFEFF), chr(13) + chr(10), chr(13), chr(10)


def safe_component(value: str) -> str:
    """Server-generated ids only; refuse anything that could escape the tenant directory."""
    if not _SAFE_ID.match(value or ""):
        raise ValueError(f"Unsafe storage path component: {value!r}")
    return value


def source_dir(settings: Settings, tenant_id: str, kind: str, source_id: str) -> Path:
    """`storage/tenants/{tenant_id}/{kind}/{source_id}` (kind = repos | uploads)."""
    return settings.get_tenant_storage_dir(safe_component(tenant_id)) / kind / safe_component(source_id)


def _make_writable_and_retry(func, path, *_args) -> None:
    # Git marks object files read-only; on Windows rmtree cannot delete them without this.
    os.chmod(path, stat.S_IWRITE)
    func(path)


def remove_tree(path: Path) -> bool:
    if not path.exists():
        return False
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_make_writable_and_retry)
    else:  # pragma: no cover - Python 3.10/3.11
        shutil.rmtree(path, onerror=_make_writable_and_retry)
    return True


def looks_binary(sample: bytes) -> bool:
    return b"\x00" in sample[:8192]


def normalize_newlines(text: str) -> str:
    """
    CRLF/CR -> LF and strip a UTF-8 BOM. Keeps content hashes and line numbers identical across
    platforms (git on Windows checks files out with CRLF when core.autocrlf=true).
    """
    return text.lstrip(BOM).replace(CRLF, LF).replace(CR, LF)
