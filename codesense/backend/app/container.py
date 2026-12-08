"""Central Dependency Injection Container initialized during FastAPI lifespan."""

from __future__ import annotations

from typing import Optional

from app.api.middleware.rate_limit import SlidingWindowRateLimiter
from app.config import Settings, get_settings
from app.db.database import DatabaseManager
from app.db.repositories import (
    AuditLogRepository,
    DataSourceRepository,
    TenantRepository,
    UserRepository,
)
from app.monitoring.structured_logger import configure_logging, get_logger
from app.plugins.registry import PluginRegistry
from app.plugins.vector_db.pgvector_store import PgVectorStore
from app.services.audit_service import AuditService
from app.services.auth_service import AuthService

logger = get_logger(__name__)


class Container:
    """Wires all database pools, repositories, plugins, and application services."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        configure_logging(self.settings.log_level)

        self.db = DatabaseManager(self.settings)
        self.tenant_repo = TenantRepository(self.db)
        self.user_repo = UserRepository(self.db)
        self.audit_repo = AuditLogRepository(self.db)
        self.source_repo = DataSourceRepository(self.db)

        self.audit_service = AuditService(self.audit_repo)
        self.auth_service = AuthService(
            settings=self.settings,
            tenant_repo=self.tenant_repo,
            user_repo=self.user_repo,
            audit_service=self.audit_service,
        )
        self.rate_limiter = SlidingWindowRateLimiter(
            max_requests=self.settings.rate_limit_requests,
            window_seconds=self.settings.rate_limit_window_seconds,
        )
        self.plugins = PluginRegistry()
        self._started = False

    def startup(self) -> None:
        """Connect database, initialize PostgreSQL+pgvector schema, register plugins, and seed demo data."""
        if self._started:
            return

        self.settings.storage_path.mkdir(parents=True, exist_ok=True)
        self.db.connect()
        self.db.init_schema()

        self._register_default_plugins()

        if self.settings.seed_demo_data:
            seed_info = self.auth_service.seed_demo_workspace()
            logger.info("Demo workspace ensured", extra=seed_info)

        self._started = True
        logger.info(
            "CodeSense Enterprise container initialized",
            extra={
                "db_dialect": self.db.dialect,
                "pgvector_enabled": self.db.pgvector_enabled,
                "vector_backend": self.settings.vector_backend,
                "graph_backend": self.settings.graph_backend,
            },
        )

    def _register_default_plugins(self) -> None:
        self.plugins.register(
            "vector_store",
            "pgvector",
            lambda: PgVectorStore(
                db=self.db,
                embedding_model=self.settings.embedding_model,
                embedding_dim=self.settings.embedding_dim,
            ),
            set_active=(self.settings.vector_backend == "pgvector"),
        )

        # Ensure configured vector backend is activated if registered
        if self.settings.vector_backend == "pgvector":
            self.plugins.set_active("vector_store", "pgvector")

    def shutdown(self) -> None:
        """Gracefully close database pools and resources."""
        if not self._started:
            return
        self.db.close()
        self._started = False
        logger.info("CodeSense Enterprise container shut down cleanly")
