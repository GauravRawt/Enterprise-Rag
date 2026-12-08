"""Backward-compatibility shim: the extractor now lives in `app.services.ingestion.symbol_extractor`."""

from app.services.ingestion.symbol_extractor import SymbolExtractor  # noqa: F401

__all__ = ["SymbolExtractor"]
