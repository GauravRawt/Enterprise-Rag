"""Application configuration driven by environment variables and `.env`."""

from functools import lru_cache
from pathlib import Path
from typing import List, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central Pydantic v2 settings for CodeSense Enterprise v3.0."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "CodeSense Enterprise"
    app_version: str = "3.0.0"
    environment: Literal["development", "testing", "staging", "production"] = "development"
    log_level: str = "INFO"

    # Server & CORS
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"

    # PostgreSQL + pgvector Database Configuration
    database_url: str = "postgresql://codesense:codesense@localhost:5432/codesense"
    auto_sqlite_fallback: bool = True
    sqlite_fallback_path: str = "storage/codesense_dev.sqlite3"
    db_pool_min_size: int = Field(default=2, ge=1, le=50)
    db_pool_max_size: int = Field(default=10, ge=1, le=100)

    # Plugin Backends
    vector_backend: Literal["pgvector", "qdrant"] = "pgvector"
    graph_backend: Literal["networkx", "neo4j"] = "networkx"
    keyword_backend: Literal["bm25", "pg_tsvector"] = "bm25"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = Field(default=384, ge=32, le=4096)

    # JWT Authentication & Demo Seeding
    jwt_secret_key: str = "codesense-enterprise-dev-secret-key-change-in-prod-32bytes"
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = Field(default=60, ge=5, le=10080)
    seed_demo_data: bool = True
    demo_tenant_slug: str = "default"
    demo_tenant_name: str = "CodeSense Default Workspace"
    demo_admin_email: str = "admin@codesense.dev"
    demo_admin_password: str = "admin123"

    # Sliding-Window Rate Limiter
    rate_limit_enabled: bool = True
    rate_limit_requests: int = Field(default=60, ge=1, le=10000)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)

    # Local tenant artifact storage (for cloned repos / uploaded files / graph snapshots)
    storage_root: str = "storage"

    # Optional LLM Provider Credentials
    groq_api_key: str = ""
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    huggingfacehub_api_token: str = ""
    ollama_base_url: str = "http://localhost:11434"

    @field_validator("log_level")
    @classmethod
    def _normalize_log_level(cls, value: str) -> str:
        return value.upper()

    @property
    def cors_origin_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def storage_path(self) -> Path:
        return Path(self.storage_root)

    def get_tenant_storage_dir(self, tenant_id: str) -> Path:
        """Return isolated filesystem directory for a given tenant."""
        return self.storage_path / "tenants" / tenant_id


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
