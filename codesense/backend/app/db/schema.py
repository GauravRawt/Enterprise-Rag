"""PostgreSQL + pgvector DDL statements (plus SQLite mirror for zero-daemon local tests).

Tables are created idempotently with `CREATE TABLE IF NOT EXISTS`; columns added after a table
first shipped are back-filled on existing databases by `app.db.migrations.apply_migrations`.
"""

from __future__ import annotations

from typing import List


def get_postgres_schema_statements(embedding_dim: int = 384) -> List[str]:
    """
    Return idempotent PostgreSQL + pgvector DDL statements.
    Creates the `vector` extension, all relational tables, tenant-scoped indexes,
    and HNSW cosine vector indexes for both `document_chunks` and `semantic_cache`.
    """
    return [
        "CREATE EXTENSION IF NOT EXISTS vector;",
        """
        CREATE TABLE IF NOT EXISTS tenants (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            slug TEXT NOT NULL UNIQUE,
            is_active BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            email TEXT NOT NULL UNIQUE,
            full_name TEXT NOT NULL,
            role TEXT NOT NULL CHECK (role IN ('admin', 'developer', 'viewer')),
            password_hash TEXT NOT NULL,
            is_active BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_users_tenant_id ON users(tenant_id);",
        """
        CREATE TABLE IF NOT EXISTS data_sources (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            name TEXT NOT NULL,
            source_type TEXT NOT NULL,
            uri TEXT NOT NULL,
            metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
            file_count INTEGER NOT NULL DEFAULT 0,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            symbol_count INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'ready',
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_data_sources_tenant_id ON data_sources(tenant_id);",
        """
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            source_id TEXT NOT NULL REFERENCES data_sources(id) ON DELETE CASCADE,
            path TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            language TEXT NOT NULL DEFAULT 'text',
            char_count INTEGER NOT NULL DEFAULT 0,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE (tenant_id, source_id, path)
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_documents_tenant_source ON documents(tenant_id, source_id);",
        f"""
        CREATE TABLE IF NOT EXISTS document_chunks (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            source_id TEXT NOT NULL REFERENCES data_sources(id) ON DELETE CASCADE,
            document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            file_path TEXT NOT NULL,
            chunk_index INTEGER NOT NULL DEFAULT 0,
            start_line INTEGER NOT NULL DEFAULT 1,
            end_line INTEGER NOT NULL DEFAULT 1,
            scope TEXT NOT NULL DEFAULT 'module',
            language TEXT NOT NULL DEFAULT 'text',
            content TEXT NOT NULL,
            contextualized_content TEXT NOT NULL,
            embedding vector({embedding_dim}),
            metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_document_chunks_tenant_source ON document_chunks(tenant_id, source_id);",
        "CREATE INDEX IF NOT EXISTS idx_document_chunks_document ON document_chunks(tenant_id, document_id);",
        """
        CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
        ON document_chunks USING hnsw (embedding vector_cosine_ops);
        """,
        """
        CREATE TABLE IF NOT EXISTS ingestion_jobs (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            source_id TEXT,
            source_type TEXT NOT NULL,
            target_uri TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'QUEUED',
            progress INTEGER NOT NULL DEFAULT 0,
            message TEXT NOT NULL DEFAULT '',
            error_detail TEXT,
            created_by TEXT,
            config JSONB NOT NULL DEFAULT '{}'::jsonb,
            stats JSONB NOT NULL DEFAULT '{}'::jsonb,
            retry_count INTEGER NOT NULL DEFAULT 0,
            started_at TIMESTAMPTZ,
            finished_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_tenant ON ingestion_jobs(tenant_id, created_at DESC);",
        """
        CREATE TABLE IF NOT EXISTS graph_nodes (
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            source_id TEXT NOT NULL REFERENCES data_sources(id) ON DELETE CASCADE,
            node_id TEXT NOT NULL,
            node_type TEXT NOT NULL,
            name TEXT NOT NULL,
            file_path TEXT,
            start_line INTEGER,
            end_line INTEGER,
            properties JSONB NOT NULL DEFAULT '{}'::jsonb,
            PRIMARY KEY (tenant_id, source_id, node_id)
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_graph_nodes_name ON graph_nodes(tenant_id, source_id, name);",
        """
        CREATE TABLE IF NOT EXISTS graph_edges (
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            source_id TEXT NOT NULL REFERENCES data_sources(id) ON DELETE CASCADE,
            src_node_id TEXT NOT NULL,
            dst_node_id TEXT NOT NULL,
            edge_type TEXT NOT NULL,
            properties JSONB NOT NULL DEFAULT '{}'::jsonb,
            PRIMARY KEY (tenant_id, source_id, src_node_id, dst_node_id, edge_type)
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_graph_edges_dst ON graph_edges(tenant_id, source_id, dst_node_id);",
        """
        CREATE TABLE IF NOT EXISTS chat_sessions (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            source_id TEXT,
            title TEXT NOT NULL DEFAULT 'New Chat',
            rolling_summary TEXT NOT NULL DEFAULT '',
            turn_count INTEGER NOT NULL DEFAULT 0,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_chat_sessions_tenant_user ON chat_sessions(tenant_id, user_id);",
        """
        CREATE TABLE IF NOT EXISTS chat_messages (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            session_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            citations JSONB NOT NULL DEFAULT '[]'::jsonb,
            metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_chat_messages_tenant_session ON chat_messages(tenant_id, session_id, created_at ASC);",
        """
        CREATE TABLE IF NOT EXISTS long_term_memories (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            memory_key TEXT NOT NULL,
            memory_value TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'preference',
            confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE (tenant_id, user_id, memory_key)
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_ltm_tenant_user ON long_term_memories(tenant_id, user_id);",
        f"""
        CREATE TABLE IF NOT EXISTS semantic_cache (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            source_id TEXT NOT NULL REFERENCES data_sources(id) ON DELETE CASCADE,
            query_text TEXT NOT NULL,
            query_embedding vector({embedding_dim}) NOT NULL,
            response_payload JSONB NOT NULL,
            hit_count INTEGER NOT NULL DEFAULT 0,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_semantic_cache_tenant_source ON semantic_cache(tenant_id, source_id);",
        """
        CREATE INDEX IF NOT EXISTS idx_semantic_cache_embedding_hnsw
        ON semantic_cache USING hnsw (query_embedding vector_cosine_ops);
        """,
        """
        CREATE TABLE IF NOT EXISTS audit_logs (
            id TEXT PRIMARY KEY,
            tenant_id TEXT,
            user_id TEXT,
            action TEXT NOT NULL,
            resource_type TEXT,
            resource_id TEXT,
            status TEXT NOT NULL DEFAULT 'success',
            correlation_id TEXT,
            ip_address TEXT,
            details JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_audit_logs_tenant_created ON audit_logs(tenant_id, created_at DESC);",
        """
        CREATE TABLE IF NOT EXISTS query_metrics (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            user_id TEXT,
            source_id TEXT,
            intent TEXT,
            strategy TEXT,
            provider TEXT,
            cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
            grounding_score DOUBLE PRECISION,
            prompt_tokens INTEGER NOT NULL DEFAULT 0,
            completion_tokens INTEGER NOT NULL DEFAULT 0,
            estimated_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_query_metrics_tenant_created ON query_metrics(tenant_id, created_at DESC);",
    ]


def get_sqlite_schema_statements() -> List[str]:
    """
    Mirror DDL for zero-dependency SQLite test/fallback mode.
    Vectors and JSONB columns are stored as JSON TEXT so identical repository code works.
    """
    return [
        "PRAGMA foreign_keys = ON;",
        """
        CREATE TABLE IF NOT EXISTS tenants (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            slug TEXT NOT NULL UNIQUE,
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            email TEXT NOT NULL UNIQUE,
            full_name TEXT NOT NULL,
            role TEXT NOT NULL CHECK (role IN ('admin', 'developer', 'viewer')),
            password_hash TEXT NOT NULL,
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_users_tenant_id ON users(tenant_id);",
        """
        CREATE TABLE IF NOT EXISTS data_sources (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            name TEXT NOT NULL,
            source_type TEXT NOT NULL,
            uri TEXT NOT NULL,
            metadata TEXT NOT NULL DEFAULT '{}',
            file_count INTEGER NOT NULL DEFAULT 0,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            symbol_count INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'ready',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_data_sources_tenant_id ON data_sources(tenant_id);",
        """
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            source_id TEXT NOT NULL REFERENCES data_sources(id) ON DELETE CASCADE,
            path TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            language TEXT NOT NULL DEFAULT 'text',
            char_count INTEGER NOT NULL DEFAULT 0,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            metadata TEXT NOT NULL DEFAULT '{}',
            updated_at TEXT NOT NULL,
            UNIQUE (tenant_id, source_id, path)
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_documents_tenant_source ON documents(tenant_id, source_id);",
        """
        CREATE TABLE IF NOT EXISTS document_chunks (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            source_id TEXT NOT NULL REFERENCES data_sources(id) ON DELETE CASCADE,
            document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            file_path TEXT NOT NULL,
            chunk_index INTEGER NOT NULL DEFAULT 0,
            start_line INTEGER NOT NULL DEFAULT 1,
            end_line INTEGER NOT NULL DEFAULT 1,
            scope TEXT NOT NULL DEFAULT 'module',
            language TEXT NOT NULL DEFAULT 'text',
            content TEXT NOT NULL,
            contextualized_content TEXT NOT NULL,
            embedding TEXT,
            metadata TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_document_chunks_tenant_source ON document_chunks(tenant_id, source_id);",
        "CREATE INDEX IF NOT EXISTS idx_document_chunks_document ON document_chunks(tenant_id, document_id);",
        """
        CREATE TABLE IF NOT EXISTS ingestion_jobs (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            source_id TEXT,
            source_type TEXT NOT NULL,
            target_uri TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'QUEUED',
            progress INTEGER NOT NULL DEFAULT 0,
            message TEXT NOT NULL DEFAULT '',
            error_detail TEXT,
            created_by TEXT,
            config TEXT NOT NULL DEFAULT '{}',
            stats TEXT NOT NULL DEFAULT '{}',
            retry_count INTEGER NOT NULL DEFAULT 0,
            started_at TEXT,
            finished_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_tenant ON ingestion_jobs(tenant_id, created_at DESC);",
        """
        CREATE TABLE IF NOT EXISTS graph_nodes (
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            source_id TEXT NOT NULL REFERENCES data_sources(id) ON DELETE CASCADE,
            node_id TEXT NOT NULL,
            node_type TEXT NOT NULL,
            name TEXT NOT NULL,
            file_path TEXT,
            start_line INTEGER,
            end_line INTEGER,
            properties TEXT NOT NULL DEFAULT '{}',
            PRIMARY KEY (tenant_id, source_id, node_id)
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_graph_nodes_name ON graph_nodes(tenant_id, source_id, name);",
        """
        CREATE TABLE IF NOT EXISTS graph_edges (
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            source_id TEXT NOT NULL REFERENCES data_sources(id) ON DELETE CASCADE,
            src_node_id TEXT NOT NULL,
            dst_node_id TEXT NOT NULL,
            edge_type TEXT NOT NULL,
            properties TEXT NOT NULL DEFAULT '{}',
            PRIMARY KEY (tenant_id, source_id, src_node_id, dst_node_id, edge_type)
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_graph_edges_dst ON graph_edges(tenant_id, source_id, dst_node_id);",
        """
        CREATE TABLE IF NOT EXISTS chat_sessions (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            source_id TEXT,
            title TEXT NOT NULL DEFAULT 'New Chat',
            rolling_summary TEXT NOT NULL DEFAULT '',
            turn_count INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_chat_sessions_tenant_user ON chat_sessions(tenant_id, user_id);",
        """
        CREATE TABLE IF NOT EXISTS chat_messages (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            session_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            citations TEXT NOT NULL DEFAULT '[]',
            metadata TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_chat_messages_tenant_session ON chat_messages(tenant_id, session_id, created_at ASC);",
        """
        CREATE TABLE IF NOT EXISTS long_term_memories (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            memory_key TEXT NOT NULL,
            memory_value TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'preference',
            confidence REAL NOT NULL DEFAULT 1.0,
            updated_at TEXT NOT NULL,
            UNIQUE (tenant_id, user_id, memory_key)
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_ltm_tenant_user ON long_term_memories(tenant_id, user_id);",
        """
        CREATE TABLE IF NOT EXISTS semantic_cache (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            source_id TEXT NOT NULL REFERENCES data_sources(id) ON DELETE CASCADE,
            query_text TEXT NOT NULL,
            query_embedding TEXT NOT NULL,
            response_payload TEXT NOT NULL,
            hit_count INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_semantic_cache_tenant_source ON semantic_cache(tenant_id, source_id);",
        """
        CREATE TABLE IF NOT EXISTS audit_logs (
            id TEXT PRIMARY KEY,
            tenant_id TEXT,
            user_id TEXT,
            action TEXT NOT NULL,
            resource_type TEXT,
            resource_id TEXT,
            status TEXT NOT NULL DEFAULT 'success',
            correlation_id TEXT,
            ip_address TEXT,
            details TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_audit_logs_tenant_created ON audit_logs(tenant_id, created_at DESC);",
        """
        CREATE TABLE IF NOT EXISTS query_metrics (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            user_id TEXT,
            source_id TEXT,
            intent TEXT,
            strategy TEXT,
            provider TEXT,
            cache_hit INTEGER NOT NULL DEFAULT 0,
            grounding_score REAL,
            prompt_tokens INTEGER NOT NULL DEFAULT 0,
            completion_tokens INTEGER NOT NULL DEFAULT 0,
            estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
            latency_ms REAL NOT NULL DEFAULT 0.0,
            created_at TEXT NOT NULL
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_query_metrics_tenant_created ON query_metrics(tenant_id, created_at DESC);",
    ]
