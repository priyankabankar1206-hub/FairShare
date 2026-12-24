"""Tests for Task 7: Daily Sync Service, Scheduler, and PostgreSQL Sync Concurrency Protection."""

import concurrent.futures
import hashlib
import hmac
import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Dict, Generator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, settings
from app.core.security import create_access_token
from app.db.session import get_db
from app.main import app
from app.models.operational import Job, WebhookDelivery
from app.models.team import Team, TeamMember, User
from app.services.consent_service import get_consent_service
from app.services.github.daily_sync_service import (
    DailySyncScheduler,
    DailySyncService,
    is_valid_sync_repo_url,
)
from app.services.job_service import JobService


def _test_db_url() -> str:
    return settings.DATABASE_URL.rsplit("/", 1)[0] + "/fairshare_test_db"


_test_engine = create_engine(_test_db_url(), pool_pre_ping=True)
TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=_test_engine)


def _override_get_db() -> Generator[Session, None, None]:
    db = TestSessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture()
def daily_sync_env() -> Generator[Dict[str, str], None, None]:
    suffix = uuid.uuid4().hex[:8]
    inst_id = f"u_ds_i_{suffix}"
    u1_id = f"u_ds_1_{suffix}"
    u2_id = f"u_ds_2_{suffix}"
    u3_id = f"u_ds_3_{suffix}"

    team_ok = f"t_ds_ok_{suffix}"
    team_fail = f"t_ds_fail_{suffix}"
    team_noconsent = f"t_ds_nc_{suffix}"
    team_badrepo = f"t_ds_bad_{suffix}"
    now = datetime.now(timezone.utc)

    db = TestSessionLocal()
    try:
        db.add_all([
            User(id=inst_id, github_login=f"ds_inst_{suffix}", role="instructor"),
            User(id=u1_id, github_login=f"ds_u1_{suffix}", role="student"),
            User(id=u2_id, github_login=f"ds_u2_{suffix}", role="student"),
            User(id=u3_id, github_login=f"ds_u3_{suffix}", role="student"),
        ])
        db.flush()
        db.add_all([
            Team(
                id=team_ok,
                name=f"DS OK {suffix}",
                course="CS401",
                repo_url=f"https://github.com/org/ds-ok-{suffix}",
                created_by=inst_id,
            ),
            Team(
                id=team_fail,
                name=f"DS Fail {suffix}",
                course="CS401",
                repo_url=f"https://github.com/org/ds-fail-{suffix}",
                created_by=inst_id,
            ),
            Team(
                id=team_noconsent,
                name=f"DS NoConsent {suffix}",
                course="CS401",
                repo_url=f"https://github.com/org/ds-nc-{suffix}",
                created_by=inst_id,
            ),
            Team(
                id=team_badrepo,
                name=f"DS BadRepo {suffix}",
                course="CS401",
                repo_url="https://github.com/sample/repo",
                created_by=inst_id,
            ),
        ])
        db.flush()
        db.add_all([
            TeamMember(id=f"tm_ds_1_{suffix}", team_id=team_ok, user_id=u1_id, consent_at=now),
            TeamMember(id=f"tm_ds_2_{suffix}", team_id=team_fail, user_id=u2_id, consent_at=now),
            TeamMember(id=f"tm_ds_3_{suffix}", team_id=team_noconsent, user_id=u3_id, consent_at=None),
        ])
        db.commit()

        yield {
            "suffix": suffix,
            "inst_id": inst_id,
            "u1_id": u1_id,
            "u1_login": f"ds_u1_{suffix}",
            "team_ok": team_ok,
            "team_fail": team_fail,
            "team_noconsent": team_noconsent,
            "team_badrepo": team_badrepo,
        }
    finally:
        db.rollback()
        try:
            db.query(WebhookDelivery).filter(
                WebhookDelivery.delivery_id.like(f"del_ds_{suffix}_%")
            ).delete(synchronize_session=False)
            db.query(Team).filter(
                Team.id.in_([team_ok, team_fail, team_noconsent, team_badrepo])
            ).delete(synchronize_session=False)
            db.query(User).filter(
                User.id.in_([inst_id, u1_id, u2_id, u3_id])
            ).delete(synchronize_session=False)
            db.commit()
        except Exception:
            db.rollback()
        finally:
            db.close()

        for tid in (team_ok, team_fail, team_noconsent, team_badrepo):
            get_consent_service().delete_team_consent(tid)


def test_daily_sync_config_defaults_and_validation() -> None:
    assert settings.ENABLE_DAILY_SYNC is False
    assert settings.DAILY_SYNC_INTERVAL_SECONDS == 86400
    assert settings.DAILY_SYNC_MAX_RETRIES == 2

    with pytest.raises(ValidationError):
        Settings(DAILY_SYNC_INTERVAL_SECONDS=0)
    with pytest.raises(ValidationError):
        Settings(DAILY_SYNC_MAX_RETRIES=-1)


def test_repo_url_validation() -> None:
    assert is_valid_sync_repo_url("https://github.com/org/fairshare") is True
    assert is_valid_sync_repo_url("https://github.com/sample/repo") is False
    assert is_valid_sync_repo_url("https://github.com/org/placeholder") is False
    assert is_valid_sync_repo_url("") is False
    assert is_valid_sync_repo_url("not-a-url") is False


@pytest.mark.anyio
async def test_daily_sync_cycle_eligibility_retries_and_isolation(
    daily_sync_env: Dict[str, str],
) -> None:
    db = TestSessionLocal()
    try:
        team_ok = daily_sync_env["team_ok"]
        team_fail = daily_sync_env["team_fail"]
        team_nc = daily_sync_env["team_noconsent"]
        team_bad = daily_sync_env["team_badrepo"]

        # Simulate: team_ok succeeds on 2nd attempt (1 transient retry); team_fail always fails
        call_counts: Dict[str, int] = {}

        async def _fake_execute_sync(job_id: str, team_id: str, repo_url: str, resume: bool = True) -> None:
            call_counts[team_id] = call_counts.get(team_id, 0) + 1
            if team_id == team_ok and call_counts[team_id] == 1:
                raise TimeoutError("transient github timeout")
            if team_id == team_fail:
                raise RuntimeError("persistent failure")

        mock_orch = MagicMock()
        mock_orch.execute_sync = AsyncMock(side_effect=_fake_execute_sync)

        job_service = JobService(db=db)
        service = DailySyncService(
            job_service=job_service,
            orchestrator=mock_orch,
            interval_seconds=86400,
            max_retries=1,
        )

        # Restrict query to our 4 test teams so unrelated rows in fairshare_test_db don't interfere
        original_query = db.query

        def _filtered_query(*entities, **kwargs):
            q = original_query(*entities, **kwargs)
            if entities and entities[0] is Team:
                return q.filter(Team.id.in_([team_ok, team_fail, team_nc, team_bad]))
            return q

        with patch.object(db, "query", side_effect=_filtered_query):
            summary = await service.run_daily_sync_cycle(db=db)

        assert summary.processed == 4
        assert summary.succeeded == 1
        assert summary.failed == 1
        assert summary.skipped == 2
        assert summary.outcomes[team_ok] == "succeeded"
        assert summary.outcomes[team_fail] == "failed"
        assert summary.outcomes[team_nc] == "skipped_no_consent"
        assert summary.outcomes[team_bad] == "skipped_invalid_repo"
        assert call_counts[team_ok] == 2
        assert call_counts[team_fail] == 2

        # Verify persisted Job records
        ok_job = db.query(Job).filter(Job.team_id == team_ok, Job.kind == "sync").first()
        fail_job = db.query(Job).filter(Job.team_id == team_fail, Job.kind == "sync").first()
        assert ok_job is not None and ok_job.details.get("source") == "daily_sync"
        assert fail_job is not None and fail_job.status == "failed"

        # Mark ok_job completed recently -> next cycle skips team_ok as recently synced
        ok_job.status = "completed"
        ok_job.finished_at = datetime.now(timezone.utc) - timedelta(minutes=5)
        db.commit()

        with patch.object(db, "query", side_effect=_filtered_query):
            summary2 = await service.run_daily_sync_cycle(db=db)
        assert summary2.outcomes[team_ok] == "skipped_recent_sync"
    finally:
        db.close()


def test_atomic_sync_lock_prevents_concurrent_and_cross_path_duplicates(
    daily_sync_env: Dict[str, str],
) -> None:
    team_ok = daily_sync_env["team_ok"]
    suffix = daily_sync_env["suffix"]
    job_service = JobService()

    # 1. Simultaneous acquire_sync_job calls across two independent PostgreSQL sessions
    def _try_acquire(_: int) -> str | None:
        s = TestSessionLocal()
        try:
            job = job_service.acquire_sync_job(
                team_id=team_ok,
                details={"source": "concurrent_test"},
                db=s,
            )
            return job.id if job is not None else None
        finally:
            s.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_try_acquire, range(2)))

    acquired_ids = [r for r in results if r is not None]
    assert len(acquired_ids) == 1
    assert results.count(None) == 1

    # 2. Manual sync endpoint returns 409 Conflict while active job exists
    token = create_access_token(
        subject=daily_sync_env["u1_id"],
        github_login=daily_sync_env["u1_login"],
        role="student",
        team_ids=[team_ok],
    )
    app.dependency_overrides[get_db] = _override_get_db
    try:
        with TestClient(app) as client:
            manual_resp = client.post(
                f"/api/v1/teams/{team_ok}/sync",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert manual_resp.status_code == 409

            # 3. Webhook endpoint skips with skipped_sync_in_progress while active job exists
            wh_body = json.dumps({
                "repository": {
                    "full_name": f"org/ds-ok-{suffix}",
                    "html_url": f"https://github.com/org/ds-ok-{suffix}",
                }
            }).encode("utf-8")
            secret = "whsec_daily_sync_test_secret_123456"
            sig = "sha256=" + hmac.new(secret.encode("utf-8"), wh_body, hashlib.sha256).hexdigest()
            with patch.object(settings, "GITHUB_WEBHOOK_SECRET", secret):
                wh_resp = client.post(
                    "/api/v1/webhooks/github",
                    content=wh_body,
                    headers={
                        "X-Hub-Signature-256": sig,
                        "X-GitHub-Event": "push",
                        "X-GitHub-Delivery": f"del_ds_{suffix}_lock",
                    },
                )
            assert wh_resp.status_code == 200
            assert wh_resp.json()["status"] == "skipped_sync_in_progress"
    finally:
        app.dependency_overrides.clear()


def test_lifespan_scheduler_respects_enable_daily_sync_flag() -> None:
    # Disabled by default
    with patch.object(settings, "ENABLE_DAILY_SYNC", False):
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200

    # Enabled starts and stops cleanly
    scheduler = DailySyncScheduler(service=MagicMock())
    scheduler.service.run_daily_sync_cycle = AsyncMock()
    with (
        patch.object(settings, "ENABLE_DAILY_SYNC", True),
        patch("app.main.get_daily_sync_scheduler", return_value=scheduler),
    ):
        with TestClient(app):
            assert scheduler.is_running is True
        assert scheduler.is_running is False


def test_recover_interrupted_jobs_handles_stale_pending_queued_and_running(
    daily_sync_env: Dict[str, str],
) -> None:
    """Recover stale pending/queued and running/in_progress jobs without touching fresh/completed/failed."""
    team_ok = daily_sync_env["team_ok"]
    now = datetime.now(timezone.utc)
    old_ts = now - timedelta(minutes=10)
    fresh_ts = now - timedelta(seconds=10)

    db = TestSessionLocal()
    try:
        jobs = [
            Job(id=f"j_pend_old_{uuid.uuid4().hex[:6]}", team_id=team_ok, kind="sync", status="pending", started_at=old_ts),
            Job(id=f"j_que_old_{uuid.uuid4().hex[:6]}", team_id=team_ok, kind="sync", status="queued", started_at=old_ts),
            Job(id=f"j_pend_fresh_{uuid.uuid4().hex[:6]}", team_id=team_ok, kind="sync", status="pending", started_at=fresh_ts),
            Job(id=f"j_run_{uuid.uuid4().hex[:6]}", team_id=team_ok, kind="sync", status="running", started_at=fresh_ts),
            Job(id=f"j_inp_{uuid.uuid4().hex[:6]}", team_id=team_ok, kind="sync", status="in_progress", started_at=fresh_ts),
            Job(id=f"j_done_{uuid.uuid4().hex[:6]}", team_id=team_ok, kind="sync", status="completed", started_at=old_ts, finished_at=old_ts),
            Job(id=f"j_fail_{uuid.uuid4().hex[:6]}", team_id=team_ok, kind="sync", status="failed", error="original error", started_at=old_ts, finished_at=old_ts),
        ]
        db.add_all(jobs)
        db.commit()

        svc = JobService(db=db)
        # Re-running is idempotent
        assert svc.recover_interrupted_jobs(db=db) == 0

        for j in jobs:
            db.refresh(j)

        assert jobs[0].status == "failed" and jobs[0].finished_at is not None
        assert jobs[1].status == "failed" and jobs[1].finished_at is not None
        assert jobs[2].status == "pending"  # Freshly queued job preserved
        assert jobs[3].status == "failed" and jobs[3].finished_at is not None
        assert jobs[4].status == "failed" and jobs[4].finished_at is not None
        assert jobs[5].status == "completed"
        assert jobs[6].status == "failed" and jobs[6].error == "original error"
    finally:
        db.close()


@pytest.mark.anyio
async def test_cancellation_during_daily_sync_marks_failed_and_releases_reservation(
    daily_sync_env: Dict[str, str],
) -> None:
    """Cancelling an active daily sync marks the job failed, propagates CancelledError, and allows subsequent syncs."""
    import asyncio

    team_ok = daily_sync_env["team_ok"]
    db = TestSessionLocal()
    try:
        job_service = JobService(db=db)
        job = job_service.acquire_sync_job(
            team_id=team_ok,
            details={"source": "daily_sync"},
            db=db,
        )
        assert job is not None

        started = asyncio.Event()

        async def _slow_sync(**kwargs):
            started.set()
            await asyncio.sleep(10)

        mock_orch = MagicMock()
        mock_orch.execute_sync = AsyncMock(side_effect=_slow_sync)
        service = DailySyncService(job_service=job_service, orchestrator=mock_orch)

        task = asyncio.create_task(
            service._sync_team_with_retries(
                team_id=team_ok,
                job_id=job.id,
                repo_url="https://github.com/org/repo",
                db=db,
            )
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        persisted = db.query(Job).filter_by(id=job.id).first()
        assert persisted is not None
        assert persisted.status == "failed"
        assert persisted.finished_at is not None
        assert persisted.details.get("cancelled") is True

        # Subsequent sync can acquire reservation immediately
        next_job = job_service.acquire_sync_job(team_id=team_ok, details={"source": "daily_sync"}, db=db)
        assert next_job is not None
    finally:
        db.close()


@pytest.mark.anyio
async def test_scheduler_stop_during_active_sync_cleans_up_job(
    daily_sync_env: Dict[str, str],
) -> None:
    """Scheduler.stop() cancels active sync cleanly and leaves job in terminal failed state."""
    import asyncio

    team_ok = daily_sync_env["team_ok"]
    db = TestSessionLocal()
    try:
        job_service = JobService(db=db)
        started = asyncio.Event()

        async def _blocking_sync(job_id: str, team_id: str, repo_url: str, resume: bool = True):
            started.set()
            await asyncio.sleep(10)

        mock_orch = MagicMock()
        mock_orch.execute_sync = AsyncMock(side_effect=_blocking_sync)
        service = DailySyncService(job_service=job_service, orchestrator=mock_orch)

        original_query = db.query

        def _filtered_query(*entities, **kwargs):
            q = original_query(*entities, **kwargs)
            if entities and entities[0] is Team:
                return q.filter(Team.id == team_ok)
            return q

        scheduler = DailySyncScheduler(service=service)
        with patch.object(db, "query", side_effect=_filtered_query):
            # Run cycle directly inside scheduler task using test db
            scheduler._task = asyncio.create_task(service.run_daily_sync_cycle(db=db))
            await started.wait()
            await scheduler.stop()

        assert scheduler.is_running is False
        job_row = db.query(Job).filter(Job.team_id == team_ok, Job.kind == "sync").first()
        assert job_row is not None
        assert job_row.status == "failed"
        assert job_row.finished_at is not None
    finally:
        db.close()


def test_advisory_lock_prevents_recovery_of_healthy_multi_instance_job(
    daily_sync_env: Dict[str, str],
) -> None:
    """When another instance holds the PostgreSQL advisory lock, recover_interrupted_jobs skips that job."""
    from app.services.github.sync_lock import TeamSyncAdvisoryLock, is_team_sync_locked

    team_ok = daily_sync_env["team_ok"]
    lock1 = TeamSyncAdvisoryLock(team_ok, engine=_test_engine)
    lock2 = TeamSyncAdvisoryLock(team_ok, engine=_test_engine)

    assert lock1.acquire() is True
    try:
        # Competing instance cannot acquire and is_team_sync_locked reports True
        assert lock2.acquire() is False
        assert is_team_sync_locked(team_ok, engine=_test_engine) is True

        db = TestSessionLocal()
        try:
            running_job = Job(
                id=f"j_locked_{uuid.uuid4().hex[:6]}",
                team_id=team_ok,
                kind="sync",
                status="in_progress",
                started_at=datetime.now(timezone.utc),
            )
            db.add(running_job)
            db.commit()

            svc = JobService(db=db)
            assert svc.recover_interrupted_jobs(db=db) == 0
            db.refresh(running_job)
            assert running_job.status == "in_progress"
        finally:
            db.close()
    finally:
        lock1.release()

    # Once released, lock2 can acquire and is_team_sync_locked is False
    assert is_team_sync_locked(team_ok, engine=_test_engine) is False
    assert lock2.acquire() is True
    lock2.release()


def test_advisory_lock_invalidation_and_multi_team_isolation(
    daily_sync_env: Dict[str, str],
) -> None:
    """Invalidating/terminating a pinned connection releases its lock; different teams lock independently."""
    from app.services.github.sync_lock import TeamSyncAdvisoryLock

    team_a = daily_sync_env["team_ok"]
    team_b = daily_sync_env["team_fail"]

    lock_a1 = TeamSyncAdvisoryLock(team_a, engine=_test_engine)
    lock_b1 = TeamSyncAdvisoryLock(team_b, engine=_test_engine)
    lock_a2 = TeamSyncAdvisoryLock(team_a, engine=_test_engine)

    # Two different teams can hold advisory locks simultaneously
    assert lock_a1.acquire() is True
    assert lock_b1.acquire() is True
    try:
        assert lock_a2.acquire() is False
        # Simulate abrupt connection termination / invalidation
        assert lock_a1._conn is not None
        lock_a1._conn.invalidate()
        lock_a1._conn.close()
        lock_a1._conn = None
        lock_a1._acquired = False

        # Another independent connection can now acquire team_a's lock
        assert lock_a2.acquire() is True
        lock_a2.release()
    finally:
        lock_a1.release()
        lock_b1.release()


@pytest.mark.anyio
async def test_execute_sync_skips_already_failed_or_completed_job(
    daily_sync_env: Dict[str, str],
) -> None:
    """execute_sync must not run a job already marked failed/completed (recovery-vs-execution race)."""
    from app.services.github.ingestion import IngestionOrchestrator

    team_ok = daily_sync_env["team_ok"]
    db = TestSessionLocal()
    try:
        job_service = JobService(db=db)
        job = job_service.acquire_sync_job(team_id=team_ok, details={"source": "race_test"}, db=db)
        assert job is not None

        # Simulate startup recovery marking the job failed before execute_sync runs
        job_service.update_job(job.id, status="failed", error="Job interrupted by service restart.", db=db)

        mock_gh = MagicMock()
        orch = IngestionOrchestrator(github_service=mock_gh, job_service=job_service)
        with patch("app.services.github.sync_lock.get_engine", return_value=_test_engine):
            await orch.execute_sync(
                job_id=job.id,
                team_id=team_ok,
                repo_url=f"https://github.com/org/ds-ok-{daily_sync_env['suffix']}",
                resume=False,
            )

        # Repository clone was never invoked
        mock_gh.clone_repository_temporarily.assert_not_called()
        persisted = db.query(Job).filter_by(id=job.id).first()
        assert persisted is not None
        assert persisted.status == "failed"
    finally:
        db.close()


def test_advisory_lock_release_invalidates_connection_on_unlock_failure() -> None:
    """When pg_advisory_unlock raises, release() invalidates then closes the connection and clears state."""
    from app.services.github.sync_lock import TeamSyncAdvisoryLock

    call_order: list[str] = []
    mock_conn = MagicMock()

    def _execute(stmt, params=None):
        if "pg_try_advisory_lock" in str(stmt):
            result = MagicMock()
            result.scalar.return_value = True
            return result
        raise RuntimeError("unlock failed")

    mock_conn.execute.side_effect = _execute
    mock_conn.invalidate.side_effect = lambda: call_order.append("invalidate")
    mock_conn.close.side_effect = lambda: call_order.append("close")

    mock_engine = MagicMock()
    mock_engine.connect.return_value = mock_conn

    lock = TeamSyncAdvisoryLock("t_unlock_fail", engine=mock_engine)
    assert lock.acquire() is True
    assert lock.is_acquired is True

    lock.release()
    assert call_order == ["invalidate", "close"]
    assert lock._conn is None
    assert lock.is_acquired is False

    # Second release() is a safe no-op
    lock.release()
    assert call_order == ["invalidate", "close"]
