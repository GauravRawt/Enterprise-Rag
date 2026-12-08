"""Backward-compatibility shim: the chunker now lives in `app.services.ingestion.code_chunker`."""

from app.services.ingestion.code_chunker import CodeChunk, SyntaxAwareChunker  # noqa: F401

__all__ = ["CodeChunk", "SyntaxAwareChunker"]
