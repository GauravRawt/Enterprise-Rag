"""
PostgreSQL + pgvector DatabaseManager (direct psycopg v3 connection pooling, zero SQLAlchemy).

Supports:
- Primary mode: PostgreSQL 16+ with `pgvector` extension (`postgresql://...`).
- Laptop/test mode: stdlib `sqlite3` when `DATABASE_URL` starts with `sqlite://`, or when
  `auto_sqlite_fallback=True` and PostgreSQL is unreachable during local development.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

from app.config import Settings
from app.db.schema import get_postgres_schema_statements, get_sqlite_schema_statements
from app.monitoring.structured_logger import get_logger

logger = get_logger(__name__)


def _serialize_param_sqlite(value: Any) -> Any:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return value


class DBConnectionWrapper:
    """Uniform parameterized SQL wrapper over psycopg3 or sqlite3 connections."""

    def __init__(self, raw_conn: Any, dialect: str):
        self._conn = raw_conn
        self.dialect = dialect

    def _prepare(self, sql: str, params: Optional[Sequence[Any]] = None):
        if self.dialect == "sqlite":
            converted_sql = sql.replace("%s", "?")
            converted_params = (
                tuple(_serialize_param_sqlite(p) for p in params) if params is not None else ()
            )
            return converted_sql, converted_params
        return sql, params

    def execute(self, sql: str, params: Optional[Sequence[Any]] = None) -> Any:
        q, p = self._prepare(sql, params)
        if self.dialect == "sqlite":
            return self._conn.execute(q, p)
        cur = self._conn.cursor()
        cur.execute(q, p)
        return cur

    def executemany(self, sql: str, param_rows: Sequence[Sequence[Any]]) -> None:
        """Execute one parameterized statement for many rows (bulk inserts)."""
        if not param_rows:
            return
        if self.dialect == "sqlite":
            converted_sql = sql.replace("%s", "?")
            rows = [tuple(_serialize_param_sqlite(p) for p in row) for row in param_rows]
            self._conn.executemany(converted_sql, rows)
            return
        with self._conn.cursor() as cur:
            cur.executemany(sql, param_rows)

    def fetchone(self, sql: str, params: Optional[Sequence[Any]] = None) -> Optional[Dict[str, Any]]:
        cur = self.execute(sql, params)
        row = cur.fetchone()
        if row is None:
            return None
        return dict(row)

    def fetchall(self, sql: str, params: Optional[Sequence[Any]] = None) -> List[Dict[str, Any]]:
        cur = self.execute(sql, params)
        rows = cur.fetchall()
        return [dict(r) for r in rows]


class DatabaseManager:
    """Manages PostgreSQL (+ pgvector) connection pool with optional SQLite fallback."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.dialect: str = "postgresql"
        self.pgvector_enabled: bool = False
        self._pool: Any = None
        self._sqlite_conn: Optional[sqlite3.Connection] = None
        self._sqlite_lock = threading.RLock()
        self._is_closed = False

    def connect(self) -> None:
        """Open connection pool (PostgreSQL) or SQLite connection."""
        url = self.settings.database_url.strip()

        if url.startswith("sqlite://"):
            self._connect_sqlite(url)
            return

        if url.startswith(("postgresql://", "postgres://")):
            try:
                self._connect_postgres(url)
                return
            except Exception as exc:
                if self.settings.auto_sqlite_fallback and self.settings.environment != "production":
                    logger.warning(
                        "PostgreSQL unreachable; falling back to local SQLite dev database",
                        extra={"error": str(exc), "fallback_path": self.settings.sqlite_fallback_path},
                    )
                    fallback_url = f"sqlite:///{self.settings.sqlite_fallback_path}"
                    self._connect_sqlite(fallback_url)
                    return
                raise

        raise ValueError(
            f"Unsupported DATABASE_URL scheme: '{url}'. Expected 'postgresql://' or 'sqlite://'."
        )

    def _connect_postgres(self, url: str) -> None:
        import psycopg
        from pgvector.psycopg import register_vector
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        def _configure_conn(conn: psycopg.Connection) -> None:
            conn.row_factory = dict_row
            try:
                register_vector(conn)
            except Exception:
                # Extension may not exist yet prior to init_schema(); re-registered after DDL
                pass

        pool = ConnectionPool(
            conninfo=url,
            min_size=self.settings.db_pool_min_size,
            max_size=self.settings.db_pool_max_size,
            configure=_configure_conn,
            open=True,
            timeout=5.0,
        )
        # Verify connectivity eagerly. On failure close the pool, otherwise its background workers
        # keep retrying (and logging) forever even after we fall back to SQLite.
        try:
            with pool.connection(timeout=5.0) as conn:
                conn.execute("SELECT 1")
        except Exception:
            pool.close()
            raise

        self._pool = pool
        self.dialect = "postgresql"
        logger.info("Connected to PostgreSQL connection pool")

    def _connect_sqlite(self, url: str) -> None:
        raw_path = url[len("sqlite:///") :] if url.startswith("sqlite:///") else url[len("sqlite://") :]
        if raw_path != ":memory:":
            db_file = Path(raw_path)
            db_file.parent.mkdir(parents=True, exist_ok=True)
            target = str(db_file)
        else:
            target = ":memory:"

        conn = sqlite3.connect(target, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        self._sqlite_conn = conn
        self.dialect = "sqlite"
        self.pgvector_enabled = False
        logger.info("Connected to SQLite fallback/test database", extra={"path": target})

    def init_schema(self) -> None:
        """Create pgvector extension and all tables idempotently, then apply additive migrations."""
        from app.db.migrations import apply_migrations

        if self.dialect == "postgresql":
            from pgvector.psycopg import register_vector

            statements = get_postgres_schema_statements(self.settings.embedding_dim)
            with self.transaction() as db:
                for stmt in statements:
                    db.execute(stmt)
                apply_migrations(db)
                # Ensure pgvector adapter is registered on active connection after extension creation
                register_vector(db._conn)
            self.pgvector_enabled = True
            logger.info(
                "Initialized PostgreSQL + pgvector schema",
                extra={"embedding_dim": self.settings.embedding_dim},
            )
        else:
            statements = get_sqlite_schema_statements()
            with self.transaction() as db:
                for stmt in statements:
                    db.execute(stmt)
                apply_migrations(db)
            logger.info("Initialized SQLite mirror schema")

    @contextmanager
    def connection(self) -> Iterator[DBConnectionWrapper]:
        """Yield a connection wrapper for read queries."""
        if self.dialect == "postgresql":
            if self._pool is None:
                raise RuntimeError("DatabaseManager is not connected.")
            with self._pool.connection() as conn:
                yield DBConnectionWrapper(conn, "postgresql")
        else:
            if self._sqlite_conn is None:
                raise RuntimeError("DatabaseManager is not connected.")
            with self._sqlite_lock:
                yield DBConnectionWrapper(self._sqlite_conn, "sqlite")

    @contextmanager
    def transaction(self) -> Iterator[DBConnectionWrapper]:
        """Yield a transactional connection wrapper (auto-commit / rollback)."""
        if self.dialect == "postgresql":
            if self._pool is None:
                raise RuntimeError("DatabaseManager is not connected.")
            with self._pool.connection() as conn:
                try:
                    yield DBConnectionWrapper(conn, "postgresql")
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise
        else:
            if self._sqlite_conn is None:
                raise RuntimeError("DatabaseManager is not connected.")
            with self._sqlite_lock:
                try:
                    yield DBConnectionWrapper(self._sqlite_conn, "sqlite")
                    self._sqlite_conn.commit()
                except Exception:
                    self._sqlite_conn.rollback()
                    raise

    def health_check(self) -> Dict[str, Any]:
        """Execute a lightweight DB readiness probe."""
        start = time.perf_counter()
        try:
            with self.connection() as db:
                db.fetchone("SELECT 1 AS ok")
                pgvec = False
                if self.dialect == "postgresql":
                    ext = db.fetchone(
                        "SELECT extname FROM pg_extension WHERE extname = %s",
                        ("vector",),
                    )
                    pgvec = ext is not None
                    self.pgvector_enabled = pgvec
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return {
                "status": "healthy",
                "backend": self.dialect,
                "pgvector_enabled": self.pgvector_enabled,
                "latency_ms": elapsed_ms,
            }
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return {
                "status": "unhealthy",
                "backend": self.dialect,
                "pgvector_enabled": False,
                "latency_ms": elapsed_ms,
                "error": str(exc),
            }

    def close(self) -> None:
        """Close connection pool or SQLite connection cleanly."""
        if self._is_closed:
            return
        self._is_closed = True
        if self._pool is not None:
            self._pool.close()
            self._pool = None
        if self._sqlite_conn is not None:
            with self._sqlite_lock:
                self._sqlite_conn.close()
                self._sqlite_conn = None
