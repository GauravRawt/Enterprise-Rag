"""
Idempotent, additive schema migrations.

`schema.py` uses `CREATE TABLE IF NOT EXISTS`, which never alters a table that already exists.
Databases created before a column was introduced (e.g. a Phase 1 dev database) are upgraded here
by adding any missing columns. Migrations are strictly additive so they are always safe to re-run.
"""

from __future__ import annotations

from typing import List, Tuple

from app.db.database import DBConnectionWrapper
from app.monitoring.structured_logger import get_logger

logger = get_logger(__name__)

# (table, column, postgres column definition, sqlite column definition)
ADDITIVE_COLUMNS: List[Tuple[str, str, str, str]] = [
    ("ingestion_jobs", "config", "JSONB NOT NULL DEFAULT '{}'::jsonb", "TEXT NOT NULL DEFAULT '{}'"),
    ("ingestion_jobs", "stats", "JSONB NOT NULL DEFAULT '{}'::jsonb", "TEXT NOT NULL DEFAULT '{}'"),
    ("ingestion_jobs", "retry_count", "INTEGER NOT NULL DEFAULT 0", "INTEGER NOT NULL DEFAULT 0"),
    ("ingestion_jobs", "started_at", "TIMESTAMPTZ", "TEXT"),
    ("ingestion_jobs", "finished_at", "TIMESTAMPTZ", "TEXT"),
]


def apply_migrations(conn: DBConnectionWrapper) -> int:
    """Add missing columns. Returns the number of columns added."""
    added = 0
    for table, column, pg_def, sqlite_def in ADDITIVE_COLUMNS:
        if conn.dialect == "postgresql":
            exists = conn.fetchone(
                """
                SELECT 1 AS present FROM information_schema.columns
                WHERE table_schema = current_schema() AND table_name = %s AND column_name = %s
                """,
                (table, column),
            )
            if not exists:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {pg_def}")
                added += 1
        else:
            columns = {row["name"] for row in conn.fetchall(f"PRAGMA table_info({table})")}
            if column not in columns:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {sqlite_def}")
                added += 1
    if added:
        logger.info("Applied additive schema migrations", extra={"columns_added": added})
    return added
