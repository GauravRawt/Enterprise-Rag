"""
Asynchronous ingestion job manager.

- `enqueue()` persists a QUEUED job and returns immediately (HTTP 202); the pipeline runs on a
  bounded `ThreadPoolExecutor` (ingestion is blocking work: git, parsing, ONNX embedding), or
  synchronously when `INGESTION_EXECUTOR=inline` (tests / debugging).
- Lifecycle is enforced by `JobReporter`: QUEUED -> FETCHING -> PARSING -> INDEXING_VECTOR ->
  INDEXING_GRAPH -> COMPLETED, or FAILED from any running stage. Stages only move forward and
  progress never decreases, so pollers see a monotonic progress bar.
- One active job per source (409 otherwise), guarded by a process lock shared with source deletion.
- FAILED jobs can be retried (same job id, `retry_count` incremented). Jobs left running by a
  crashed/restarted process are marked FAILED at startup so they become retryable.
- Request context (correlation id, tenant, user) is propagated into worker threads for logs/audit.

Swapping to Redis/Celery later only requires replacing `_dispatch`; job state already lives in the DB.
"""

from __future__ import annotations

import contextvars
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import Dict, Optional

from app.config import Settings
from app.db.models import DataSource, IngestionJob, JobStatus, SourceStatus
from app.db.repositories import DataSourceRepository, IngestionJobRepository
from app.monitoring.structured_logger import get_logger
from app.services.audit_service import AuditService

logger = get_logger(__name__)

STAGE_ORDER = [
    JobStatus.QUEUED,
    JobStatus.FETCHING,
    JobStatus.PARSING,
    JobStatus.INDEXING_VECTOR,
    JobStatus.INDEXING_GRAPH,
    JobStatus.COMPLETED,
]


class JobConflictError(Exception):
    """Another job is already active for the source (or the source is being deleted)."""

    def __init__(self, message: str, active_job_id: Optional[str] = None):
        super().__init__(message)
        self.active_job_id = active_job_id


class JobStateError(Exception):
    """Requested transition is not allowed in the job's current state."""


class JobReporter:
    """Persists forward-only stage transitions and monotonic progress for one running job."""

    def __init__(self, repo: IngestionJobRepository, job: IngestionJob):
        self.repo = repo
        self.tenant_id = job.tenant_id
        self.job_id = job.id
        self.status = job.status
        self.progress_value = job.progress

    def stage(self, status: JobStatus, progress: int, message: str) -> None:
        if status in (JobStatus.COMPLETED, JobStatus.FAILED):
            raise JobStateError("Terminal states are set by the JobManager, not the pipeline.")
        if STAGE_ORDER.index(status) < STAGE_ORDER.index(self.status):
            raise JobStateError(f"Illegal job transition {self.status.value} -> {status.value}")
        self.status = status
        self.progress(progress, message)

    def progress(self, progress: int, message: str) -> None:
        self.progress_value = max(self.progress_value, min(int(progress), 99))
        self.repo.update_progress(self.tenant_id, self.job_id, self.status, self.progress_value, message)


class JobManager:
    def __init__(
        self,
        settings: Settings,
        job_repo: IngestionJobRepository,
        source_repo: DataSourceRepository,
        pipeline,  # IngestionPipeline (untyped to avoid an import cycle)
        audit_service: AuditService,
    ):
        self.settings = settings
        self.job_repo = job_repo
        self.source_repo = source_repo
        self.pipeline = pipeline
        self.audit_service = audit_service
        self.mode = settings.ingestion_executor
        self._executor: Optional[ThreadPoolExecutor] = None
        self._futures: Dict[str, Future] = {}
        # Serializes "is a job active / is the source being deleted?" checks with their writes
        self.lock = threading.RLock()

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        recovered = self.job_repo.fail_interrupted_jobs()
        if recovered:
            logger.warning("Marked interrupted ingestion jobs as FAILED", extra={"jobs": recovered})
        if self.mode == "thread" and self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=self.settings.ingestion_max_workers, thread_name_prefix="ingest"
            )

    def shutdown(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    def wait_idle(self, timeout: float = 60.0) -> bool:
        """Block until all in-flight jobs finish (tests / graceful shutdown)."""
        with self.lock:
            futures = list(self._futures.values())
        if not futures:
            return True
        _, not_done = wait(futures, timeout=timeout)
        return not not_done

    # ------------------------------------------------------------------ commands
    def enqueue(
        self,
        *,
        source: DataSource,
        config: Dict,
        created_by: Optional[str],
    ) -> IngestionJob:
        with self.lock:
            current = self.source_repo.get_by_id(source.tenant_id, source.id)
            if current is None:
                raise JobStateError("Source no longer exists.")
            if current.status == SourceStatus.DELETING.value:
                raise JobConflictError("Source is being deleted.")
            active = self.job_repo.get_active_for_source(source.tenant_id, source.id)
            if active:
                raise JobConflictError(
                    f"Job {active.id} is already {active.status.value} for this source.", active.id
                )
            job = self.job_repo.create(
                tenant_id=source.tenant_id,
                source_id=source.id,
                source_type=source.source_type,
                target_uri=source.uri,
                config=config,
                created_by=created_by,
            )
        self._dispatch(job)
        return self.job_repo.get(job.tenant_id, job.id) or job

    def retry(self, tenant_id: str, job_id: str) -> IngestionJob:
        with self.lock:
            job = self.job_repo.get(tenant_id, job_id)
            if job is None:
                raise KeyError(job_id)
            if job.status != JobStatus.FAILED:
                raise JobStateError(f"Only FAILED jobs can be retried (job is {job.status.value}).")
            source = self.source_repo.get_by_id(tenant_id, job.source_id or "")
            if source is None or source.status == SourceStatus.DELETING.value:
                raise JobStateError("The job's source no longer exists.")
            active = self.job_repo.get_active_for_source(tenant_id, source.id)
            if active:
                raise JobConflictError(f"Job {active.id} is already running for this source.", active.id)
            self.job_repo.reset_for_retry(tenant_id, job_id)
            job = self.job_repo.get(tenant_id, job_id)
        self.audit_service.record(
            "ingestion.retried",
            tenant_id=tenant_id,
            user_id=job.created_by,
            resource_type="ingestion_job",
            resource_id=job_id,
            details={"retry_count": job.retry_count},
        )
        self._dispatch(job)
        return self.job_repo.get(tenant_id, job_id) or job

    # ------------------------------------------------------------------ execution
    def _dispatch(self, job: IngestionJob) -> None:
        if self.mode == "inline" or self._executor is None:
            self._execute(job.tenant_id, job.id)
            return
        ctx = contextvars.copy_context()
        future = self._executor.submit(ctx.run, self._execute, job.tenant_id, job.id)
        with self.lock:
            self._futures[job.id] = future

        def _forget(_f: Future, job_id: str = job.id) -> None:
            with self.lock:
                self._futures.pop(job_id, None)

        future.add_done_callback(_forget)

    def _execute(self, tenant_id: str, job_id: str) -> None:
        job = self.job_repo.get(tenant_id, job_id)
        if job is None:
            return
        reporter = JobReporter(self.job_repo, job)
        started = time.perf_counter()
        try:
            stats = self.pipeline.run(job, reporter)
            stats["duration_ms"] = round((time.perf_counter() - started) * 1000.0, 1)
            files = stats.get("files", {})
            message = (
                f"Indexed {files.get('added', 0)} new, {files.get('changed', 0)} changed, "
                f"skipped {files.get('unchanged', 0)} unchanged, removed {files.get('removed', 0)} files"
            )
            self.job_repo.mark_completed(tenant_id, job_id, stats, message)
            self.audit_service.record(
                "ingestion.completed",
                tenant_id=tenant_id,
                user_id=job.created_by,
                resource_type="data_source",
                resource_id=job.source_id,
                details={"job_id": job_id, "files": files, "chunks_total": stats.get("chunks_total")},
            )
            logger.info("Ingestion job completed", extra={"job_id": job_id, "duration_ms": stats["duration_ms"]})
        except Exception as exc:  # noqa: BLE001 - every failure must land in the job record
            logger.exception("Ingestion job failed", extra={"job_id": job_id, "stage": reporter.status.value})
            detail = f"{type(exc).__name__}: {exc}"[:2000]
            self.job_repo.mark_failed(tenant_id, job_id, detail, f"Failed during {reporter.status.value}")
            if job.source_id and self.source_repo.get_by_id(tenant_id, job.source_id):
                self.source_repo.update_status(tenant_id, job.source_id, SourceStatus.FAILED)
            self.audit_service.record(
                "ingestion.failed",
                tenant_id=tenant_id,
                user_id=job.created_by,
                resource_type="data_source",
                resource_id=job.source_id,
                status="failure",
                details={"job_id": job_id, "stage": reporter.status.value, "error": detail[:500]},
            )
