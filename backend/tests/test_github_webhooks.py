"""Tests for Task 6: GitHub Webhooks (signature, idempotency, consent, dispatch, migration 0005)."""

import concurrent.futures
import hashlib
import hmac
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Generator, List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings
from app.db.session import get_db
from app.main import app
from app.models.operational import Job, WebhookDelivery
from app.models.team import Team, TeamMember, User
from app.services.consent_service import get_consent_service
from app.services.github.ingestion import IngestionOrchestrator
from app.services.github.webhook_service import (
    GitHubWebhookService,
    is_webhook_secret_configured,
    normalize_repo_full_name,
    verify_github_signature,
)

TEST_WEBHOOK_SECRET = "whsec_test_secret_value_for_unit_tests_only_987654"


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


def _sign(body: bytes, secret: str = TEST_WEBHOOK_SECRET) -> str:
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def _repo_payload(full_name: str, html_url: str | None = None) -> Dict[str, Any]:
    return {
        "repository": {
            "full_name": full_name,
            "html_url": html_url or f"https://github.com/{full_name}",
        }
    }


@pytest.fixture()
def webhook_env() -> Generator[Dict[str, str], None, None]:
    suffix = uuid.uuid4().hex[:8]
    repo_full = f"org/wh-{suffix}"
    team_id = f"t_wh_{suffix}"
    team2_id = f"t_wh2_{suffix}"
    inst_id = f"u_wh_i_{suffix}"
    user1_id = f"u_wh_1_{suffix}"
    user2_id = f"u_wh_2_{suffix}"
    tm1_id = f"tm_wh_1_{suffix}"
    tm2_id = f"tm_wh_2_{suffix}"
    now = datetime.now(timezone.utc)

    db = TestSessionLocal()
    try:
        db.add_all([
            User(id=inst_id, github_login=f"wh_inst_{suffix}", role="instructor"),
            User(id=user1_id, github_login=f"wh_u1_{suffix}", role="student"),
            User(id=user2_id, github_login=f"wh_u2_{suffix}", role="student"),
        ])
        db.flush()
        db.add_all([
            Team(
                id=team_id,
                name=f"Webhook Team {suffix}",
                course="CS401",
                repo_url=f"https://github.com/{repo_full}",
                created_by=inst_id,
            ),
            Team(
                id=team2_id,
                name=f"Webhook Team 2 {suffix}",
                course="CS401",
                repo_url=f"https://github.com/org/wh-other-{suffix}",
                created_by=inst_id,
            ),
        ])
        db.flush()
        db.add_all([
            TeamMember(id=tm1_id, team_id=team_id, user_id=user1_id, consent_at=now),
            TeamMember(id=tm2_id, team_id=team2_id, user_id=user2_id, consent_at=None),
        ])
        db.commit()

        yield {
            "suffix": suffix,
            "repo_full": repo_full,
            "team_id": team_id,
            "team2_id": team2_id,
            "inst_id": inst_id,
            "user1_id": user1_id,
            "user2_id": user2_id,
            "tm1_id": tm1_id,
            "tm2_id": tm2_id,
        }
    finally:
        db.rollback()
        try:
            db.query(WebhookDelivery).filter(
                (WebhookDelivery.repo_full_name == repo_full.lower())
                | (WebhookDelivery.team_id.in_([team_id, team2_id]))
                | (WebhookDelivery.delivery_id.like(f"del_{suffix}_%"))
            ).delete(synchronize_session=False)
            db.query(Team).filter(Team.id.in_([team_id, team2_id])).delete(synchronize_session=False)
            db.query(User).filter(User.id.in_([inst_id, user1_id, user2_id])).delete(synchronize_session=False)
            db.commit()
        except Exception:
            db.rollback()
        finally:
            db.close()
        get_consent_service().delete_team_consent(team_id)
        get_consent_service().delete_team_consent(team2_id)


@pytest.fixture()
def client() -> Generator[TestClient, None, None]:
    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as tc:
        yield tc
    app.dependency_overrides.clear()


def test_signature_and_secret_helpers() -> None:
    body = b'{"hello":"world"}'
    assert is_webhook_secret_configured(TEST_WEBHOOK_SECRET) is True
    for bad_secret in ["", "   ", "placeholder_secret", "change_me", "insecure_dev"]:
        assert is_webhook_secret_configured(bad_secret) is False

    valid_sig = _sign(body)
    assert verify_github_signature(body, valid_sig, TEST_WEBHOOK_SECRET) is True
    assert verify_github_signature(body, None, TEST_WEBHOOK_SECRET) is False
    assert verify_github_signature(body, "sha1=deadbeef", TEST_WEBHOOK_SECRET) is False
    assert verify_github_signature(body, "sha256=nothex", TEST_WEBHOOK_SECRET) is False
    assert verify_github_signature(body, _sign(b'{"tampered":true}'), TEST_WEBHOOK_SECRET) is False
    assert verify_github_signature(body, valid_sig, "wrong_secret") is False

    assert normalize_repo_full_name("https://github.com/Org/Repo.git/") == "org/repo"
    assert normalize_repo_full_name("Org/Repo") == "org/repo"
    assert normalize_repo_full_name("invalid") is None


def test_missing_secret_and_invalid_signature_and_headers(
    client: TestClient, webhook_env: Dict[str, str]
) -> None:
    body = json.dumps(_repo_payload(webhook_env["repo_full"])).encode("utf-8")

    # Missing/placeholder secret -> 503 fail closed
    with patch.object(settings, "GITHUB_WEBHOOK_SECRET", ""):
        resp = client.post(
            "/api/v1/webhooks/github",
            content=body,
            headers={
                "X-Hub-Signature-256": _sign(body),
                "X-GitHub-Event": "push",
                "X-GitHub-Delivery": f"del_{webhook_env['suffix']}_nosec",
            },
        )
    assert resp.status_code == 503

    with patch.object(settings, "GITHUB_WEBHOOK_SECRET", TEST_WEBHOOK_SECRET):
        # Missing signature -> 401
        r_missing = client.post(
            "/api/v1/webhooks/github",
            content=body,
            headers={"X-GitHub-Event": "push", "X-GitHub-Delivery": f"del_{webhook_env['suffix']}_nosig"},
        )
        assert r_missing.status_code == 401

        # Wrong signature -> 401
        r_wrong = client.post(
            "/api/v1/webhooks/github",
            content=body,
            headers={
                "X-Hub-Signature-256": _sign(body, "wrong"),
                "X-GitHub-Event": "push",
                "X-GitHub-Delivery": f"del_{webhook_env['suffix']}_badsig",
            },
        )
        assert r_wrong.status_code == 401

        # Missing event header -> 400
        r_no_event = client.post(
            "/api/v1/webhooks/github",
            content=body,
            headers={
                "X-Hub-Signature-256": _sign(body),
                "X-GitHub-Delivery": f"del_{webhook_env['suffix']}_noev",
            },
        )
        assert r_no_event.status_code == 400

        # Missing delivery header -> 400
        r_no_del = client.post(
            "/api/v1/webhooks/github",
            content=body,
            headers={
                "X-Hub-Signature-256": _sign(body),
                "X-GitHub-Event": "push",
            },
        )
        assert r_no_del.status_code == 400

        # Invalid JSON -> 400
        bad_body = b"{invalid json"
        r_bad_json = client.post(
            "/api/v1/webhooks/github",
            content=bad_body,
            headers={
                "X-Hub-Signature-256": _sign(bad_body),
                "X-GitHub-Event": "push",
                "X-GitHub-Delivery": f"del_{webhook_env['suffix']}_badjson",
            },
        )
        assert r_bad_json.status_code == 400


def test_ping_and_unsupported_events(
    client: TestClient, webhook_env: Dict[str, str]
) -> None:
    suffix = webhook_env["suffix"]
    ping_body = json.dumps({"zen": "Keep it logically awesome."}).encode("utf-8")
    unsup_body = json.dumps(_repo_payload(webhook_env["repo_full"])).encode("utf-8")

    mock_orch = MagicMock()
    mock_orch.execute_sync = AsyncMock()

    with (
        patch.object(settings, "GITHUB_WEBHOOK_SECRET", TEST_WEBHOOK_SECRET),
        patch("app.api.v1.endpoints.webhooks.get_ingestion_orchestrator", return_value=mock_orch),
    ):
        r_ping = client.post(
            "/api/v1/webhooks/github",
            content=ping_body,
            headers={
                "X-Hub-Signature-256": _sign(ping_body),
                "X-GitHub-Event": "ping",
                "X-GitHub-Delivery": f"del_{suffix}_ping",
            },
        )
        r_unsup = client.post(
            "/api/v1/webhooks/github",
            content=unsup_body,
            headers={
                "X-Hub-Signature-256": _sign(unsup_body),
                "X-GitHub-Event": "star",
                "X-GitHub-Delivery": f"del_{suffix}_star",
            },
        )

    assert r_ping.status_code == 200
    assert r_ping.json()["status"] == "ping"
    assert r_unsup.status_code == 200
    assert r_unsup.json()["status"] == "ignored"
    assert mock_orch.execute_sync.await_count == 0

    db = TestSessionLocal()
    try:
        ping_row = db.query(WebhookDelivery).filter_by(delivery_id=f"del_{suffix}_ping").first()
        star_row = db.query(WebhookDelivery).filter_by(delivery_id=f"del_{suffix}_star").first()
        assert ping_row is not None and ping_row.status == "ping" and ping_row.job_id is None
        assert star_row is not None and star_row.status == "ignored" and star_row.job_id is None
    finally:
        db.close()


@pytest.mark.parametrize(
    "event_name",
    [
        "push",
        "pull_request",
        "pull_request_review",
        "pull_request_review_comment",
        "issues",
    ],
)
def test_supported_events_dispatch_sync_and_skip_unconsented_team(
    client: TestClient, webhook_env: Dict[str, str], event_name: str
) -> None:
    suffix = webhook_env["suffix"]
    delivery_id = f"del_{suffix}_{event_name}"
    body = json.dumps(_repo_payload(webhook_env["repo_full"])).encode("utf-8")

    mock_orch = MagicMock()
    mock_orch.execute_sync = AsyncMock()

    with (
        patch.object(settings, "GITHUB_WEBHOOK_SECRET", TEST_WEBHOOK_SECRET),
        patch("app.api.v1.endpoints.webhooks.get_ingestion_orchestrator", return_value=mock_orch),
    ):
        resp = client.post(
            "/api/v1/webhooks/github",
            content=body,
            headers={
                "X-Hub-Signature-256": _sign(body),
                "X-GitHub-Event": event_name,
                "X-GitHub-Delivery": delivery_id,
            },
        )

    assert resp.status_code == 202
    data = resp.json()
    assert data["status"] == "accepted"
    # Multiple matching teams exist; only team_id (consented) receives a job, team2_id does not
    assert len(data["jobs"]) == 1
    assert data["jobs"][0]["team_id"] == webhook_env["team_id"]
    job_id = data["jobs"][0]["job_id"]
    mock_orch.execute_sync.assert_awaited_once_with(
        job_id=job_id,
        team_id=webhook_env["team_id"],
        repo_url=f"https://github.com/{webhook_env['repo_full']}",
        resume=True,
    )

    db = TestSessionLocal()
    try:
        delivery = db.query(WebhookDelivery).filter_by(delivery_id=delivery_id).first()
        assert delivery is not None
        assert delivery.status == "accepted"
        assert delivery.team_id == webhook_env["team_id"]
        assert delivery.job_id == job_id

        job = db.query(Job).filter_by(id=job_id).first()
        assert job is not None
        assert job.details["source"] == "github_webhook"
        assert job.details["delivery_id"] == delivery_id
        assert job.details["event"] == event_name
    finally:
        db.close()


def test_duplicate_delivery_across_sessions_and_concurrently(
    client: TestClient, webhook_env: Dict[str, str]
) -> None:
    suffix = webhook_env["suffix"]
    delivery_id = f"del_{suffix}_dup"
    body = json.dumps(_repo_payload(webhook_env["repo_full"])).encode("utf-8")

    mock_orch = MagicMock()
    mock_orch.execute_sync = AsyncMock()

    with (
        patch.object(settings, "GITHUB_WEBHOOK_SECRET", TEST_WEBHOOK_SECRET),
        patch("app.api.v1.endpoints.webhooks.get_ingestion_orchestrator", return_value=mock_orch),
    ):
        headers = {
            "X-Hub-Signature-256": _sign(body),
            "X-GitHub-Event": "push",
            "X-GitHub-Delivery": delivery_id,
        }
        r1 = client.post("/api/v1/webhooks/github", content=body, headers=headers)
        r2 = client.post("/api/v1/webhooks/github", content=body, headers=headers)

    assert r1.status_code == 202
    assert r2.status_code == 200
    assert r2.json()["status"] == "duplicate"
    assert mock_orch.execute_sync.await_count == 1

    # Mark first job completed so concurrent duplicate delivery test can acquire a new sync job
    db_done = TestSessionLocal()
    try:
        j1 = db_done.query(Job).filter_by(id=r1.json()["jobs"][0]["job_id"]).first()
        assert j1 is not None
        j1.status = "completed"
        db_done.commit()
    finally:
        db_done.close()

    # Concurrent duplicate delivery using two independent DB sessions
    concurrent_del_id = f"del_{suffix}_conc"
    payload = _repo_payload(webhook_env["repo_full"])
    service = GitHubWebhookService()

    def _run_once() -> str:
        session = TestSessionLocal()
        try:
            res = service.process_delivery(
                delivery_id=concurrent_del_id,
                event_type="push",
                payload=payload,
                db=session,
            )
            return res.status
        finally:
            session.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: _run_once(), range(2)))

    assert sorted(results) == ["accepted", "duplicate"]


def test_multiple_matching_teams_records_ambiguous_repository_and_creates_no_jobs(
    client: TestClient, webhook_env: Dict[str, str]
) -> None:
    """When multiple teams share the same repo_url, no jobs are created and status is ambiguous_repository."""
    suffix = webhook_env["suffix"]
    delivery_id = f"del_{suffix}_ambig"

    # Point team2_id to the same repository as team_id
    db = TestSessionLocal()
    try:
        team2 = db.query(Team).filter_by(id=webhook_env["team2_id"]).first()
        assert team2 is not None
        team2.repo_url = f"https://github.com/{webhook_env['repo_full']}.git"
        db.commit()
    finally:
        db.close()

    body = json.dumps(_repo_payload(webhook_env["repo_full"])).encode("utf-8")
    mock_orch = MagicMock()
    mock_orch.execute_sync = AsyncMock()

    with (
        patch.object(settings, "GITHUB_WEBHOOK_SECRET", TEST_WEBHOOK_SECRET),
        patch("app.api.v1.endpoints.webhooks.get_ingestion_orchestrator", return_value=mock_orch),
    ):
        resp = client.post(
            "/api/v1/webhooks/github",
            content=body,
            headers={
                "X-Hub-Signature-256": _sign(body),
                "X-GitHub-Event": "push",
                "X-GitHub-Delivery": delivery_id,
            },
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ambiguous_repository"
    assert "jobs" not in data
    assert mock_orch.execute_sync.await_count == 0

    db = TestSessionLocal()
    try:
        delivery = db.query(WebhookDelivery).filter_by(delivery_id=delivery_id).first()
        assert delivery is not None
        assert delivery.status == "ambiguous_repository"
        assert delivery.team_id is None
        assert delivery.job_id is None
        assert db.query(Job).filter(Job.team_id.in_([webhook_env["team_id"], webhook_env["team2_id"]])).count() == 0
    finally:
        db.close()


def test_unknown_repo_and_missing_consent_and_db_unavailable(
    client: TestClient, webhook_env: Dict[str, str]
) -> None:
    suffix = webhook_env["suffix"]
    unknown_body = json.dumps(_repo_payload(f"org/missing-{suffix}")).encode("utf-8")

    with patch.object(settings, "GITHUB_WEBHOOK_SECRET", TEST_WEBHOOK_SECRET):
        r_unknown = client.post(
            "/api/v1/webhooks/github",
            content=unknown_body,
            headers={
                "X-Hub-Signature-256": _sign(unknown_body),
                "X-GitHub-Event": "push",
                "X-GitHub-Delivery": f"del_{suffix}_unknown",
            },
        )
    assert r_unknown.status_code == 200
    assert r_unknown.json()["status"] == "skipped_no_team"

    # Revoke consent on team_id so no matching team has consent
    db = TestSessionLocal()
    try:
        tm1 = db.query(TeamMember).filter_by(id=webhook_env["tm1_id"]).first()
        assert tm1 is not None
        tm1.consent_at = None
        db.commit()
    finally:
        db.close()
    get_consent_service().delete_team_consent(webhook_env["team_id"])

    body = json.dumps(_repo_payload(webhook_env["repo_full"])).encode("utf-8")
    with patch.object(settings, "GITHUB_WEBHOOK_SECRET", TEST_WEBHOOK_SECRET):
        r_noconsent = client.post(
            "/api/v1/webhooks/github",
            content=body,
            headers={
                "X-Hub-Signature-256": _sign(body),
                "X-GitHub-Event": "push",
                "X-GitHub-Delivery": f"del_{suffix}_noconsent",
            },
        )
    assert r_noconsent.status_code == 200
    assert r_noconsent.json()["status"] == "skipped_no_consent"

    # Database unavailable -> 503 (None and OperationalError)
    def _none_db() -> Generator[None, None, None]:
        yield None

    app.dependency_overrides[get_db] = _none_db
    try:
        with patch.object(settings, "GITHUB_WEBHOOK_SECRET", TEST_WEBHOOK_SECRET):
            r_none = client.post(
                "/api/v1/webhooks/github",
                content=body,
                headers={
                    "X-Hub-Signature-256": _sign(body),
                    "X-GitHub-Event": "push",
                    "X-GitHub-Delivery": f"del_{suffix}_dbnone",
                },
            )
    finally:
        app.dependency_overrides[get_db] = _override_get_db
    assert r_none.status_code == 503

    broken_db = MagicMock(spec=Session)
    broken_db.commit.side_effect = OperationalError("stmt", {}, Exception("db down"))

    def _broken_db() -> Generator[Session, None, None]:
        yield broken_db

    app.dependency_overrides[get_db] = _broken_db
    try:
        with patch.object(settings, "GITHUB_WEBHOOK_SECRET", TEST_WEBHOOK_SECRET):
            r_err = client.post(
                "/api/v1/webhooks/github",
                content=body,
                headers={
                    "X-Hub-Signature-256": _sign(body),
                    "X-GitHub-Event": "push",
                    "X-GitHub-Delivery": f"del_{suffix}_dberr",
                },
            )
    finally:
        app.dependency_overrides[get_db] = _override_get_db
    assert r_err.status_code == 503


@pytest.mark.anyio
async def test_ingestion_logger_handles_cache_invalidation_error() -> None:
    """Ensure ingestion.py defines logger and logs warning instead of raising NameError."""
    suffix = uuid.uuid4().hex[:8]
    team_id = f"t_log_{suffix}"
    mock_gh = MagicMock()
    mock_gh.clone_repository_temporarily.return_value = f"/tmp/fake_{suffix}"
    mock_gh.mine_commits.return_value = []
    mock_gh.fetch_pull_requests_page = AsyncMock(return_value=([], False, None, False))
    mock_gh.fetch_issues_page = AsyncMock(return_value=([], False, None, False))
    mock_gh.cleanup_temporary_clone = MagicMock()
    mock_jobs = MagicMock()

    orch = IngestionOrchestrator(
        base_data_dir=f"/tmp/fairshare_logtest_{suffix}",
        github_service=mock_gh,
        job_service=mock_jobs,
    )

    with (
        patch("app.services.github.ingestion.logger.warning") as mock_warning,
        patch(
            "app.services.aiml.service.invalidate_cached_analysis",
            side_effect=OSError("cache delete boom"),
        ),
    ):
        await orch.execute_sync(
            job_id=f"job_log_{suffix}",
            team_id=team_id,
            repo_url="https://github.com/org/repo",
            resume=False,
        )

    assert mock_warning.call_count == 1
    assert "Failed to invalidate analysis cache" in str(mock_warning.call_args[0][0])
    mock_jobs.update_job.assert_called()


def test_alembic_0005_upgrade_and_downgrade_on_test_db() -> None:
    """Verify migration 0005_webhook_deliveries downgrades and upgrades cleanly on fairshare_test_db."""
    cfg = Config("alembic.ini")
    with patch.object(settings, "DATABASE_URL", _test_db_url()):
        try:
            command.downgrade(cfg, "0004_user_github_id")
            inspector = inspect(_test_engine)
            assert "webhook_deliveries" not in inspector.get_table_names()

            command.upgrade(cfg, "0005_webhook_deliveries")
            inspector = inspect(_test_engine)
            assert "webhook_deliveries" in inspector.get_table_names()
            cols = {c["name"] for c in inspector.get_columns("webhook_deliveries")}
            assert {
                "id",
                "delivery_id",
                "event_type",
                "repo_full_name",
                "team_id",
                "job_id",
                "status",
                "received_at",
            }.issubset(cols)
            with _test_engine.connect() as conn:
                rev = conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
                assert rev == "0005_webhook_deliveries"
        finally:
            command.upgrade(cfg, "head")
