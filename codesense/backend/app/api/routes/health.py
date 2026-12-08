"""Health and readiness probe routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status

from app.api.middleware.auth import get_container
from app.api.schemas.health import HealthResponse

router = APIRouter(tags=["Health"])


@router.get(
    "/",
    summary="Service banner",
    description="Returns basic CodeSense Enterprise v3.0 service metadata.",
)
def root(container=Depends(get_container)):
    return {
        "name": container.settings.app_name,
        "version": container.settings.app_version,
        "environment": container.settings.environment,
        "database_dialect": container.db.dialect,
        "vector_backend": container.settings.vector_backend,
        "graph_backend": container.settings.graph_backend,
        "docs_url": "/docs",
    }


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Liveness & component readiness probe",
    description="Checks PostgreSQL/pgvector connectivity, vector store plugin readiness, and active plugin registry.",
)
def health_check(container=Depends(get_container)) -> HealthResponse:
    db_health = container.db.health_check()
    vector_store = container.plugins.get("vector_store")
    vs_health = vector_store.health_check()

    overall = (
        "healthy"
        if db_health.get("status") == "healthy" and vs_health.get("status") == "healthy"
        else "degraded"
    )
    return HealthResponse(
        status=overall,
        app_name=container.settings.app_name,
        version=container.settings.app_version,
        environment=container.settings.environment,
        database=db_health,
        vector_store=vs_health,
        plugins=container.plugins.list_plugins(),
    )
