"""Automatic Daily GitHub Synchronization Service & Scheduler (Task 7)."""

import asyncio
import contextlib
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import SessionLocal
from app.models.operational import Job
from app.models.team import Team
from app.services.consent_service import ConsentService, get_consent_service
from app.services.github.client import parse_repo_url
from app.services.github.exceptions import GitHubAuthError, GitHubRepoNotFoundError
from app.services.github.ingestion import IngestionOrchestrator, get_ingestion_orchestrator
from app.services.job_service import JobService, get_job_service

logger = logging.getLogger("fairshare.github.daily_sync")

_PLACEHOLDER_REPO_MARKERS = ("sample/repo", "placeholder", "example.com")


def is_valid_sync_repo_url(repo_url: Optional[str]) -> bool:
    """Return True if repo_url is a valid, non-placeholder GitHub repository URL."""
    if not repo_url or not isinstance(repo_url, str):
        return False
    cleaned = repo_url.strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    if any(marker in lowered for marker in _PLACEHOLDER_REPO_MARKERS):
        return False
    try:
        owner, repo = parse_repo_url(cleaned)
        return bool(owner and repo)
    except Exception:
        return False


@dataclass
class DailySyncSummary:
    """Summary of a single daily sync cycle across all teams."""

    processed: int = 0
    succeeded: int = 0
    skipped: int = 0
    failed: int = 0
    outcomes: Dict[str, str] = field(default_factory=dict)


class DailySyncService:
    """Selects eligible consented teams and runs bounded-retry daily GitHub syncs."""

    def __init__(
        self,
        job_service: Optional[JobService] = None,
        consent_service: Optional[ConsentService] = None,
        orchestrator: Optional[IngestionOrchestrator] = None,
        interval_seconds: Optional[int] = None,
        max_retries: Optional[int] = None,
    ):
        self.jobs = job_service or get_job_service()
        self.consent = consent_service or get_consent_service()
        self.orchestrator = orchestrator or get_ingestion_orchestrator()
        self.interval_seconds = (
            settings.DAILY_SYNC_INTERVAL_SECONDS
            if interval_seconds is None
            else interval_seconds
        )
        self.max_retries = (
            settings.DAILY_SYNC_MAX_RETRIES
            if max_retries is None
            else max_retries
        )

    def _was_recently_synced(self, team_id: str, db: Session) -> bool:
        """Return True if the team has a completed sync job within interval_seconds."""
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=self.interval_seconds)
        recent = (
            db.query(Job.id)
            .filter(
                Job.team_id == team_id,
                Job.kind == "sync",
                Job.status == "completed",
                Job.finished_at.isnot(None),
                Job.finished_at >= cutoff,
            )
            .first()
        )
        return recent is not None

    async def _sync_team_with_retries(
        self,
        team_id: str,
        job_id: str,
        repo_url: str,
        db: Optional[Session] = None,
    ) -> bool:
        """Execute IngestionOrchestrator.execute_sync with bounded retries for transient errors."""
        attempts = 0
        total_attempts = 1 + max(0, self.max_retries)
        while attempts < total_attempts:
            attempts += 1
            try:
                await self.orchestrator.execute_sync(
                    job_id=job_id,
                    team_id=team_id,
                    repo_url=repo_url,
                    resume=True,
                )
                return True
            except asyncio.CancelledError:
                logger.warning(
                    f"[DailySync] Cancelled for team '{team_id}' (job '{job_id}'); marking failed."
                )
                self.jobs.update_job(
                    job_id,
                    status="failed",
                    error="Daily sync cancelled during shutdown.",
                    details={"source": "daily_sync", "attempts": attempts, "cancelled": True},
                    db=db,
                )
                raise
            except (GitHubAuthError, GitHubRepoNotFoundError) as perm_err:
                logger.warning(
                    f"[DailySync] Permanent error for team '{team_id}' (job '{job_id}'): {perm_err}"
                )
                self.jobs.update_job(
                    job_id,
                    status="failed",
                    error=str(perm_err),
                    details={"source": "daily_sync", "attempts": attempts},
                    db=db,
                )
                return False
            except Exception as exc:
                logger.warning(
                    f"[DailySync] Attempt {attempts}/{total_attempts} failed for team '{team_id}' "
                    f"(job '{job_id}'): {exc}"
                )
                if attempts >= total_attempts:
                    self.jobs.update_job(
                        job_id,
                        status="failed",
                        error=str(exc),
                        details={"source": "daily_sync", "attempts": attempts},
                        db=db,
                    )
                    return False
                await asyncio.sleep(0.05 * attempts)
        return False

    async def run_daily_sync_cycle(self, db: Optional[Session] = None) -> DailySyncSummary:
        """Run one daily sync sweep across all PostgreSQL teams with per-team isolation."""
        summary = DailySyncSummary()
        owns_session = db is None
        session = SessionLocal() if owns_session else db
        assert session is not None

        try:
            teams: List[Team] = session.query(Team).order_by(Team.created_at.asc()).all()
            team_snapshots = [(t.id, t.repo_url) for t in teams]
        finally:
            if owns_session:
                session.close()

        for team_id, repo_url in team_snapshots:
            summary.processed += 1
            team_session = SessionLocal() if owns_session else session
            try:
                if not is_valid_sync_repo_url(repo_url):
                    summary.skipped += 1
                    summary.outcomes[team_id] = "skipped_invalid_repo"
                    continue

                if not self.consent.is_team_consented(team_id, db=team_session):
                    summary.skipped += 1
                    summary.outcomes[team_id] = "skipped_no_consent"
                    continue

                if self._was_recently_synced(team_id, db=team_session):
                    summary.skipped += 1
                    summary.outcomes[team_id] = "skipped_recent_sync"
                    continue

                job = self.jobs.acquire_sync_job(
                    team_id=team_id,
                    details={"step": "queued", "source": "daily_sync"},
                    db=team_session,
                )
                if job is None:
                    summary.skipped += 1
                    summary.outcomes[team_id] = "skipped_active_job"
                    continue
            except Exception as exc:
                logger.warning(f"[DailySync] Eligibility/lock error for team '{team_id}': {exc}")
                summary.failed += 1
                summary.outcomes[team_id] = "failed_eligibility"
                continue
            finally:
                if owns_session:
                    team_session.close()

            ok = await self._sync_team_with_retries(
                team_id=team_id,
                job_id=job.id,
                repo_url=repo_url,
                db=None if owns_session else session,
            )
            if ok:
                summary.succeeded += 1
                summary.outcomes[team_id] = "succeeded"
            else:
                summary.failed += 1
                summary.outcomes[team_id] = "failed"

        return summary


class DailySyncScheduler:
    """Background asyncio scheduler that triggers DailySyncService on a fixed interval."""

    def __init__(self, service: Optional[DailySyncService] = None):
        self.service = service or DailySyncService()
        self._task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def _loop(self) -> None:
        interval = max(1, settings.DAILY_SYNC_INTERVAL_SECONDS)
        while not self._stop_event.is_set():
            try:
                await self.service.run_daily_sync_cycle()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(f"[DailySyncScheduler] Cycle error: {exc}")

            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._loop(), name="fairshare-daily-sync")
        logger.info(
            f"[DailySyncScheduler] Started (interval={settings.DAILY_SYNC_INTERVAL_SECONDS}s)."
        )

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
            logger.info("[DailySyncScheduler] Stopped.")


_daily_sync_scheduler: Optional[DailySyncScheduler] = None


def get_daily_sync_scheduler() -> DailySyncScheduler:
    """Retrieve singleton DailySyncScheduler instance."""
    global _daily_sync_scheduler
    if _daily_sync_scheduler is None:
        _daily_sync_scheduler = DailySyncScheduler()
    return _daily_sync_scheduler
