"""
SHA-256 incremental re-indexing.

Each `documents` row stores the SHA-256 of the file content that is *currently indexed* plus the
`pipeline_version` that produced its chunks. On re-ingestion, the freshly fetched documents are
diffed against those rows:

- added:     path not indexed before                -> chunk + embed
- changed:   hash differs, or chunking pipeline changed, or a previous run never finished
             (placeholder row with empty hash)       -> re-chunk + re-embed
- unchanged: same hash and same pipeline version     -> skipped (no embedding cost)
- removed:   indexed path no longer in the source    -> document + chunks deleted

Bump `PIPELINE_VERSION` whenever chunking/embedding output changes so existing sources re-index.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List

from app.db.models import CanonicalDocument, DocumentRecord

PIPELINE_VERSION = "3.0-p2"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


@dataclass
class DocumentDiff:
    added: List[CanonicalDocument] = field(default_factory=list)
    changed: List[CanonicalDocument] = field(default_factory=list)
    unchanged: List[CanonicalDocument] = field(default_factory=list)
    removed: List[DocumentRecord] = field(default_factory=list)

    @property
    def to_index(self) -> List[CanonicalDocument]:
        return self.added + self.changed

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.changed or self.removed)

    def summary(self) -> Dict[str, int]:
        return {
            "added": len(self.added),
            "changed": len(self.changed),
            "unchanged": len(self.unchanged),
            "removed": len(self.removed),
        }


def diff_documents(
    current: List[CanonicalDocument],
    existing: List[DocumentRecord],
    pipeline_version: str = PIPELINE_VERSION,
) -> DocumentDiff:
    by_path = {rec.path: rec for rec in existing}
    result = DocumentDiff()
    seen = set()
    for doc in current:
        seen.add(doc.path)
        rec = by_path.get(doc.path)
        if rec is None:
            result.added.append(doc)
        elif (
            not rec.content_hash
            or rec.content_hash != doc.content_hash
            or rec.metadata.get("pipeline_version") != pipeline_version
        ):
            result.changed.append(doc)
        else:
            result.unchanged.append(doc)
    result.removed = [rec for path, rec in by_path.items() if path not in seen]
    return result
