"""Job Orchestration and Persistent State Management Service (Section 6.2 & 6.3).

Tracks asynchronous tasks (sync jobs, scoring jobs) with progress reporting,
execution telemetry, and PostgreSQL persistence with restart recovery.
"""

import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional, Dict, List, Any

from sqlalchemy.orm import Session

from app.db.session import SessionLocal
from app.models.operational import Job
from app.models.team import Team
from app.schemas.job import JobResponse

logger = logging.getLogger("fairshare.jobs")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)


def _normalize_progress_to_db(progress: Optional[float]) -> int:
    """Convert float progress (0.0 - 1.0) or int (0 - 100) to int percentage (0 - 100)."""
    if progress is None:
        return 0
    if progress <= 1.0:
        return max(0, min(100, int(round(progress * 100))))
    return max(0, min(100, int(round(progress))))


def _normalize_progress_to_schema(progress: Optional[int]) -> float:
    """Convert DB integer percentage (0 - 100) to float (0.0 - 1.0)."""
    if progress is None:
        return 0.0
    return max(0.0, min(1.0, float(progress) / 100.0))


def _job_model_to_response(job: Job) -> JobResponse:
    """Convert SQLAlchemy Job model to Pydantic JobResponse schema."""
    return JobResponse(
        id=job.id,
        team_id=job.team_id,
        kind=job.kind,
        status=job.status,
        progress=_normalize_progress_to_schema(job.progress),
        error=job.error,
        started_at=job.started_at,
        finished_at=job.finished_at,
        details=dict(job.details or {}),
    )


class JobService:
    """Manages background job tracking, progress calculation, and PostgreSQL state updates."""

    def __init__(self, db: Optional[Session] = None):
        # In-memory store: {job_id: JobResponse}
        self._jobs: Dict[str, JobResponse] = {}
        # Recover jobs from database if available
        self.recover_interrupted_jobs(db=db)

    def _get_session(self, passed_db: Optional[Session] = None):
        """Provide a session context manager or reuse passed session."""
        class SessionContext:
            def __init__(self, s: Optional[Session]):
                self.passed = s
                self.session = None
                self.should_close = False

            def __enter__(self) -> Optional[Session]:
                if self.passed is not None:
                    return self.passed
                try:
                    self.session = SessionLocal()
                    self.should_close = True
                    return self.session
                except Exception as exc:
                    logger.debug(f"[JobService] SessionLocal unavailable: {exc}")
                    return None

            def __exit__(self, exc_type, exc_val, exc_tb):
                if self.should_close and self.session is not None:
                    try:
                        if exc_type is not None:
                            self.session.rollback()
                        self.session.close()
                    except Exception:
                        pass

        return SessionContext(passed_db)

    def recover_interrupted_jobs(
        self,
        db: Optional[Session] = None,
        stale_pending_seconds: int = 300,
    ) -> int:
        """Mark interrupted active jobs as 'failed' after restart and load jobs into cache.

        - 'in_progress' / 'running' jobs are marked failed immediately.
        - 'pending' / 'queued' jobs are marked failed only if older than
          `stale_pending_seconds` to avoid interrupting freshly queued jobs
          on another running instance.
        - 'completed' and 'failed' jobs are never modified.
        """
        recovered_count = 0
        now = datetime.now(timezone.utc)
        pending_cutoff = now - timedelta(seconds=max(0, stale_pending_seconds))

        with self._get_session(db) as session:
            if session is None:
                return 0
            try:
                db_jobs = session.query(Job).all()
                for j in db_jobs:
                    is_interrupted = False
                    if j.status in ("in_progress", "running"):
                        is_interrupted = True
                    elif j.status in ("pending", "queued"):
                        ref_time = j.started_at or j.created_at
                        if ref_time is not None:
                            if ref_time.tzinfo is None:
                                ref_time = ref_time.replace(tzinfo=timezone.utc)
                            if ref_time <= pending_cutoff:
                                is_interrupted = True
                        elif stale_pending_seconds == 0:
                            is_interrupted = True

                    if is_interrupted:
                        if j.kind == "sync":
                            from app.services.github.sync_lock import TeamSyncAdvisoryLock

                            lock = TeamSyncAdvisoryLock(j.team_id, engine=session.get_bind())
                            if not lock.acquire():
                                logger.info(
                                    f"[JobService] Skipping recovery for active locked sync job '{j.id}' (team '{j.team_id}')."
                                )
                            else:
                                try:
                                    session.refresh(j)
                                    if j.status in ("in_progress", "running", "pending", "queued"):
                                        j.status = "failed"
                                        j.error = "Job interrupted by service restart."
                                        j.finished_at = now
                                        session.commit()
                                        recovered_count += 1
                                finally:
                                    lock.release()
                        else:
                            j.status = "failed"
                            j.error = "Job interrupted by service restart."
                            j.finished_at = now
                            recovered_count += 1
                    resp = _job_model_to_response(j)
                    self._jobs[j.id] = resp
                if recovered_count > 0:
                    session.commit()
                    logger.info(f"[JobService] Recovered and marked {recovered_count} interrupted jobs as failed.")
            except Exception as exc:
                logger.debug(f"[JobService] Error during job recovery: {exc}")
                try:
                    session.rollback()
                except Exception:
                    pass
        return recovered_count

    def create_job(
        self,
        team_id: str,
        kind: str = "sync",
        db: Optional[Session] = None,
    ) -> JobResponse:
        """Create a new job in 'pending' status, persisting to PostgreSQL and cache."""
        job_id = f"job_{kind}_{team_id}_{uuid.uuid4().hex[:8]}"
        now = datetime.now(timezone.utc)
        initial_details = {"step": "queued"}

        job_resp = JobResponse(
            id=job_id,
            team_id=team_id,
            kind=kind,
            status="pending",
            progress=0.0,
            started_at=now,
            details=initial_details,
        )
        self._jobs[job_id] = job_resp

        with self._get_session(db) as session:
            if session is not None:
                try:
                    db_job = Job(
                        id=job_id,
                        team_id=team_id,
                        kind=kind,
                        status="pending",
                        progress=0,
                        error=None,
                        started_at=now,
                        details=initial_details,
                    )
                    session.add(db_job)
                    session.commit()
                    logger.debug(f"[JobService] Persisted new job '{job_id}' for team '{team_id}'")
                except Exception as exc:
                    logger.warning(f"[JobService] Could not persist job '{job_id}' to DB: {exc}")
                    try:
                        session.rollback()
                    except Exception:
                        pass

        return job_resp

    def acquire_sync_job(
        self,
        team_id: str,
        details: Optional[Dict[str, Any]] = None,
        db: Optional[Session] = None,
    ) -> Optional[JobResponse]:
        """Atomically create a sync job only if no active sync job exists for team_id.

        Uses PostgreSQL row-level locking (SELECT ... FOR UPDATE on teams) to
        serialize concurrent manual, webhook, and daily sync requests.
        Returns None if an active sync job is already running for the team.
        """
        active_statuses = ("pending", "queued", "running", "in_progress")
        job_id = f"job_sync_{team_id}_{uuid.uuid4().hex[:8]}"
        now = datetime.now(timezone.utc)
        initial_details = dict(details or {"step": "queued"})

        with self._get_session(db) as session:
            if session is not None:
                try:
                    team_row = (
                        session.query(Team)
                        .filter(Team.id == team_id)
                        .with_for_update()
                        .first()
                    )
                    if team_row is not None:
                        existing_active = (
                            session.query(Job.id)
                            .filter(
                                Job.team_id == team_id,
                                Job.kind == "sync",
                                Job.status.in_(active_statuses),
                            )
                            .first()
                        )
                        if existing_active is not None:
                            session.rollback()
                            return None

                        db_job = Job(
                            id=job_id,
                            team_id=team_id,
                            kind="sync",
                            status="pending",
                            progress=0,
                            error=None,
                            started_at=now,
                            details=initial_details,
                        )
                        session.add(db_job)
                        session.commit()
                        job_resp = _job_model_to_response(db_job)
                        self._jobs[job_id] = job_resp
                        return job_resp
                except Exception as exc:
                    logger.warning(f"[JobService] Atomic sync acquisition failed for '{team_id}': {exc}")
                    try:
                        session.rollback()
                    except Exception:
                        pass
                    raise

        # Fallback for synthetic non-DB teams
        for existing in self._jobs.values():
            if (
                existing.team_id == team_id
                and existing.kind == "sync"
                and existing.status in active_statuses
            ):
                return None

        job_resp = JobResponse(
            id=job_id,
            team_id=team_id,
            kind="sync",
            status="pending",
            progress=0.0,
            started_at=now,
            details=initial_details,
        )
        self._jobs[job_id] = job_resp
        return job_resp

    def get_job(
        self,
        job_id: str,
        db: Optional[Session] = None,
    ) -> Optional[JobResponse]:
        """Retrieve job by unique identifier, checking database then in-memory cache."""
        with self._get_session(db) as session:
            if session is not None:
                try:
                    db_job = session.get(Job, job_id)
                    if db_job is not None:
                        resp = _job_model_to_response(db_job)
                        self._jobs[job_id] = resp
                        return resp
                except Exception as exc:
                    logger.debug(f"[JobService] DB lookup for job '{job_id}' failed: {exc}")

        return self._jobs.get(job_id)

    def list_team_jobs(
        self,
        team_id: str,
        db: Optional[Session] = None,
    ) -> List[JobResponse]:
        """List all jobs for a specific team."""
        with self._get_session(db) as session:
            if session is not None:
                try:
                    db_jobs = session.query(Job).filter(Job.team_id == team_id).all()
                    if db_jobs:
                        results = []
                        for j in db_jobs:
                            resp = _job_model_to_response(j)
                            self._jobs[j.id] = resp
                            results.append(resp)
                        return results
                except Exception as exc:
                    logger.debug(f"[JobService] DB list jobs for team '{team_id}' failed: {exc}")

        return [job for job in self._jobs.values() if job.team_id == team_id]

    def update_job(
        self,
        job_id: str,
        status: Optional[str] = None,
        progress: Optional[float] = None,
        error: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        db: Optional[Session] = None,
    ) -> Optional[JobResponse]:
        """Update job status, progress percentage, error, and details in PostgreSQL and cache."""
        cached_job = self._jobs.get(job_id)
        now = datetime.now(timezone.utc)

        with self._get_session(db) as session:
            if session is not None:
                try:
                    db_job = session.get(Job, job_id)
                    if db_job is not None:
                        if status is not None:
                            db_job.status = status
                            if status in {"completed", "failed"}:
                                db_job.finished_at = now
                        if progress is not None:
                            db_job.progress = _normalize_progress_to_db(progress)
                        if error is not None:
                            db_job.error = error
                        if details:
                            merged = dict(db_job.details or {})
                            merged.update(details)
                            db_job.details = merged

                        session.commit()
                        resp = _job_model_to_response(db_job)
                        self._jobs[job_id] = resp
                        return resp
                except Exception as exc:
                    logger.warning(f"[JobService] DB update for job '{job_id}' failed: {exc}")
                    try:
                        session.rollback()
                    except Exception:
                        pass

        # Fallback to in-memory if DB update was not performed
        if not cached_job:
            return None

        if status is not None:
            cached_job.status = status
            if status in {"completed", "failed"}:
                cached_job.finished_at = now
        if progress is not None:
            cached_job.progress = max(0.0, min(1.0, progress))
        if error is not None:
            cached_job.error = error
        if details:
            cached_job.details.update(details)

        return cached_job

    def purge_team_cache(self, team_id: str) -> None:
        """Evict cached jobs for a deleted team from in-memory state."""
        stale_ids = [jid for jid, job in self._jobs.items() if job.team_id == team_id]
        for jid in stale_ids:
            self._jobs.pop(jid, None)


_job_service_instance: Optional[JobService] = None


def get_job_service() -> JobService:
    global _job_service_instance
    if _job_service_instance is None:
        _job_service_instance = JobService()
    return _job_service_instance
