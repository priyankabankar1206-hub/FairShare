"""Tests for Task 8: Manual Work Log submission, validation, review, audit, and migration 0006."""

import concurrent.futures
import uuid
from datetime import date, datetime, timezone
from typing import Dict, Generator, List
from unittest.mock import patch

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings
from app.core.security import create_access_token
from app.db.session import get_db
from app.main import app
from app.models.analysis import ManualWorkLog
from app.models.team import Team, TeamMember, User
from app.services.audit_service import get_audit_service
from app.services.consent_service import get_consent_service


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


def _make_auth_headers(
    user_id: str,
    github_login: str,
    role: str = "student",
    team_ids: List[str] | None = None,
    managed_team_ids: List[str] | None = None,
) -> Dict[str, str]:
    token = create_access_token(
        subject=user_id,
        github_login=github_login,
        role=role,
        team_ids=team_ids or [],
        managed_team_ids=managed_team_ids or [],
    )
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def worklog_env() -> Generator[Dict[str, str], None, None]:
    suffix = uuid.uuid4().hex[:8]
    team_id = f"t_wl_{suffix}"
    other_team_id = f"t_wl_other_{suffix}"
    inst_id = f"u_wl_i_{suffix}"
    other_inst_id = f"u_wl_oi_{suffix}"
    s1_id = f"u_wl_1_{suffix}"
    s2_id = f"u_wl_2_{suffix}"
    outsider_id = f"u_wl_out_{suffix}"
    tm1_id = f"tm_wl_1_{suffix}"
    tm2_id = f"tm_wl_2_{suffix}"
    tm_out_id = f"tm_wl_out_{suffix}"
    now = datetime.now(timezone.utc)

    db = TestSessionLocal()
    try:
        db.add_all([
            User(id=inst_id, github_login=f"wl_inst_{suffix}", role="instructor"),
            User(id=other_inst_id, github_login=f"wl_oinst_{suffix}", role="instructor"),
            User(id=s1_id, github_login=f"wl_s1_{suffix}", role="student"),
            User(id=s2_id, github_login=f"wl_s2_{suffix}", role="student"),
            User(id=outsider_id, github_login=f"wl_out_{suffix}", role="student"),
        ])
        db.flush()
        db.add_all([
            Team(
                id=team_id,
                name=f"WL Team {suffix}",
                course="CS401",
                repo_url=f"https://github.com/org/wl-{suffix}",
                created_by=inst_id,
            ),
            Team(
                id=other_team_id,
                name=f"WL Other {suffix}",
                course="CS401",
                repo_url=f"https://github.com/org/wl-other-{suffix}",
                created_by=other_inst_id,
            ),
        ])
        db.flush()
        db.add_all([
            TeamMember(id=tm1_id, team_id=team_id, user_id=s1_id, consent_at=now),
            TeamMember(id=tm2_id, team_id=team_id, user_id=s2_id, consent_at=now),
            TeamMember(id=tm_out_id, team_id=other_team_id, user_id=outsider_id, consent_at=now),
        ])
        db.commit()

        yield {
            "team_id": team_id,
            "other_team_id": other_team_id,
            "inst_id": inst_id,
            "inst_login": f"wl_inst_{suffix}",
            "other_inst_id": other_inst_id,
            "other_inst_login": f"wl_oinst_{suffix}",
            "s1_id": s1_id,
            "s1_login": f"wl_s1_{suffix}",
            "s2_id": s2_id,
            "s2_login": f"wl_s2_{suffix}",
            "outsider_id": outsider_id,
            "outsider_login": f"wl_out_{suffix}",
            "tm1_id": tm1_id,
            "tm2_id": tm2_id,
        }
    finally:
        db.rollback()
        try:
            db.query(Team).filter(Team.id.in_([team_id, other_team_id])).delete(synchronize_session=False)
            db.query(User).filter(
                User.id.in_([inst_id, other_inst_id, s1_id, s2_id, outsider_id])
            ).delete(synchronize_session=False)
            db.commit()
        except Exception:
            db.rollback()
        finally:
            db.close()
        get_consent_service().delete_team_consent(team_id)
        get_consent_service().delete_team_consent(other_team_id)


@pytest.fixture()
def client() -> Generator[TestClient, None, None]:
    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as tc:
        yield tc
    app.dependency_overrides.clear()


def test_submit_list_and_audit_work_log(
    client: TestClient, worklog_env: Dict[str, str]
) -> None:
    team_id = worklog_env["team_id"]
    headers = _make_auth_headers(worklog_env["s1_id"], worklog_env["s1_login"], team_ids=[team_id])
    payload = {
        "title": "Architecture Design Document",
        "category": "documentation",
        "description": "Drafted system architecture diagrams and API contracts.",
        "hours": 4.5,
        "work_date": "2026-12-20",
        "evidence_url": "https://docs.example.com/fairshare-arch",
    }

    resp = client.post(f"/api/v1/teams/{team_id}/work-logs", json=payload, headers=headers)
    assert resp.status_code == 201
    data = resp.json()
    assert data["team_id"] == team_id
    assert data["member_id"] == worklog_env["tm1_id"]
    assert data["status"] == "pending"
    assert data["hours"] == pytest.approx(4.5)

    # Verify PostgreSQL persistence in a fresh session
    db = TestSessionLocal()
    try:
        row = db.query(ManualWorkLog).filter_by(id=data["id"]).first()
        assert row is not None
        assert row.title == "Architecture Design Document"
    finally:
        db.close()

    # Verify listing
    list_resp = client.get(f"/api/v1/teams/{team_id}/work-logs", headers=headers)
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 1
    assert list_resp.json()["items"][0]["id"] == data["id"]

    # Verify audit event
    events = get_audit_service().get_logs_for_target(f"team:{team_id}:work_log:{data['id']}")
    assert any(
        e.action == "WORK_LOG_SUBMITTED" and e.actor_id == worklog_env["s1_id"]
        for e in events
    )


def test_duplicate_and_concurrent_duplicate_submissions_return_409(
    client: TestClient, worklog_env: Dict[str, str]
) -> None:
    team_id = worklog_env["team_id"]
    headers = _make_auth_headers(worklog_env["s1_id"], worklog_env["s1_login"], team_ids=[team_id])
    payload = {
        "title": "Sprint Planning",
        "category": "meeting",
        "description": "Facilitated sprint planning.",
        "hours": 2.0,
        "work_date": "2026-12-21",
    }

    r1 = client.post(f"/api/v1/teams/{team_id}/work-logs", json=payload, headers=headers)
    r2 = client.post(f"/api/v1/teams/{team_id}/work-logs", json=payload, headers=headers)
    assert r1.status_code == 201
    assert r2.status_code == 409

    # Concurrent duplicate submission
    conc_payload = {
        "title": "Concurrent Entry",
        "category": "research",
        "description": "Evaluated graph libraries.",
        "hours": 3.0,
        "work_date": "2026-12-22",
    }

    def _submit_once(_: int) -> int:
        return client.post(
            f"/api/v1/teams/{team_id}/work-logs",
            json=conc_payload,
            headers=headers,
        ).status_code

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        codes = list(pool.map(_submit_once, range(2)))

    assert sorted(codes) == [201, 409]


@pytest.mark.parametrize(
    "bad_fields",
    [
        {"hours": 0},
        {"hours": -1.5},
        {"hours": 24.5},
        {"title": "   "},
        {"description": "   "},
        {"evidence_url": "javascript:alert(1)"},
        {"evidence_url": "file:///etc/passwd"},
        {"evidence_url": "not-a-url"},
        {"evidence_url": "https://example.com/has space"},
    ],
)
def test_validation_errors_return_422(
    client: TestClient, worklog_env: Dict[str, str], bad_fields: Dict[str, object]
) -> None:
    team_id = worklog_env["team_id"]
    headers = _make_auth_headers(worklog_env["s1_id"], worklog_env["s1_login"], team_ids=[team_id])
    payload: Dict[str, object] = {
        "title": "Valid Title",
        "category": "design",
        "description": "Valid description.",
        "hours": 2.0,
        "work_date": "2026-12-20",
        "evidence_url": "https://example.com/doc",
    }
    payload.update(bad_fields)

    resp = client.post(f"/api/v1/teams/{team_id}/work-logs", json=payload, headers=headers)
    assert resp.status_code == 422


def test_auth_consent_and_instructor_review_flows(
    client: TestClient, worklog_env: Dict[str, str]
) -> None:
    team_id = worklog_env["team_id"]
    s1_headers = _make_auth_headers(worklog_env["s1_id"], worklog_env["s1_login"], team_ids=[team_id])
    outsider_headers = _make_auth_headers(
        worklog_env["outsider_id"], worklog_env["outsider_login"], team_ids=[worklog_env["other_team_id"]]
    )
    inst_headers = _make_auth_headers(
        worklog_env["inst_id"], worklog_env["inst_login"], role="instructor", managed_team_ids=[team_id]
    )
    other_inst_headers = _make_auth_headers(
        worklog_env["other_inst_id"],
        worklog_env["other_inst_login"],
        role="instructor",
        managed_team_ids=[worklog_env["other_team_id"]],
    )

    payload = {
        "title": "UI Wireframes",
        "category": "design",
        "description": "Created Figma wireframes.",
        "hours": 5.0,
        "work_date": "2026-12-19",
    }

    # 401 unauthenticated
    assert client.post(f"/api/v1/teams/{team_id}/work-logs", json=payload).status_code == 401
    assert client.get(f"/api/v1/teams/{team_id}/work-logs").status_code == 401

    # 403 outsider student & instructor trying to submit
    assert client.post(f"/api/v1/teams/{team_id}/work-logs", json=payload, headers=outsider_headers).status_code == 403
    assert client.post(f"/api/v1/teams/{team_id}/work-logs", json=payload, headers=inst_headers).status_code == 403

    # Valid submission
    created = client.post(f"/api/v1/teams/{team_id}/work-logs", json=payload, headers=s1_headers)
    assert created.status_code == 201
    log_id = created.json()["id"]

    # Unauthorized review attempts (student & non-owning instructor)
    assert (
        client.patch(
            f"/api/v1/teams/{team_id}/work-logs/{log_id}/review",
            json={"status": "approved"},
            headers=s1_headers,
        ).status_code
        == 403
    )
    assert (
        client.patch(
            f"/api/v1/teams/{team_id}/work-logs/{log_id}/review",
            json={"status": "approved"},
            headers=other_inst_headers,
        ).status_code
        == 403
    )

    # Owning instructor approves
    rev_ok = client.patch(
        f"/api/v1/teams/{team_id}/work-logs/{log_id}/review",
        json={"status": "approved", "review_note": "Verified Figma history."},
        headers=inst_headers,
    )
    assert rev_ok.status_code == 200
    assert rev_ok.json()["status"] == "approved"
    assert rev_ok.json()["reviewed_by"] == worklog_env["inst_id"]
    assert rev_ok.json()["review_note"] == "Verified Figma history."
    assert rev_ok.json()["reviewed_at"] is not None

    # Audit event for review
    rev_events = get_audit_service().get_logs_for_target(f"team:{team_id}:work_log:{log_id}")
    assert any(
        e.action == "WORK_LOG_REVIEWED" and e.actor_id == worklog_env["inst_id"]
        for e in rev_events
    )

    # Missing log_id / team_id -> 404
    assert (
        client.patch(
            f"/api/v1/teams/{team_id}/work-logs/nonexistent_log/review",
            json={"status": "rejected"},
            headers=inst_headers,
        ).status_code
        == 404
    )
    assert (
        client.patch(
            "/api/v1/teams/t_missing_wl/work-logs/nonexistent_log/review",
            json={"status": "rejected"},
            headers=inst_headers,
        ).status_code
        == 404
    )

    # Revoke consent -> submission blocked with 403
    db = TestSessionLocal()
    try:
        tm2 = db.query(TeamMember).filter_by(id=worklog_env["tm2_id"]).first()
        assert tm2 is not None
        tm2.consent_at = None
        db.commit()
    finally:
        db.close()
    get_consent_service().delete_team_consent(team_id)

    assert (
        client.post(
            f"/api/v1/teams/{team_id}/work-logs",
            json={**payload, "title": "After Consent Revoked"},
            headers=s1_headers,
        ).status_code
        == 403
    )


def test_db_unavailable_returns_503(
    client: TestClient, worklog_env: Dict[str, str]
) -> None:
    team_id = worklog_env["team_id"]
    headers = _make_auth_headers(worklog_env["s1_id"], worklog_env["s1_login"], team_ids=[team_id])
    inst_headers = _make_auth_headers(
        worklog_env["inst_id"], worklog_env["inst_login"], role="instructor", managed_team_ids=[team_id]
    )

    consent = get_consent_service()
    consent.register_team_member(team_id, worklog_env["s1_id"])
    consent.register_team_member(team_id, worklog_env["s2_id"])
    consent.record_member_consent(team_id, worklog_env["s1_id"], True)
    consent.record_member_consent(team_id, worklog_env["s2_id"], True)

    def _none_db() -> Generator[None, None, None]:
        yield None

    app.dependency_overrides[get_db] = _none_db
    try:
        assert (
            client.post(
                f"/api/v1/teams/{team_id}/work-logs",
                json={
                    "title": "DB Down",
                    "category": "other",
                    "description": "Test",
                    "hours": 1.0,
                    "work_date": "2026-12-20",
                },
                headers=headers,
            ).status_code
            == 503
        )
        assert client.get(f"/api/v1/teams/{team_id}/work-logs", headers=headers).status_code == 503
        assert (
            client.patch(
                f"/api/v1/teams/{team_id}/work-logs/any/review",
                json={"status": "approved"},
                headers=inst_headers,
            ).status_code
            == 503
        )
    finally:
        app.dependency_overrides[get_db] = _override_get_db


def test_alembic_0006_upgrade_and_downgrade_on_test_db() -> None:
    """Verify migration 0006_manual_work_logs downgrades and upgrades cleanly on fairshare_test_db."""
    cfg = Config("alembic.ini")
    with patch.object(settings, "DATABASE_URL", _test_db_url()):
        try:
            command.downgrade(cfg, "0005_webhook_deliveries")
            inspector = inspect(_test_engine)
            assert "manual_work_logs" not in inspector.get_table_names()

            command.upgrade(cfg, "0006_manual_work_logs")
            inspector = inspect(_test_engine)
            assert "manual_work_logs" in inspector.get_table_names()
            cols = {c["name"] for c in inspector.get_columns("manual_work_logs")}
            assert {
                "id",
                "team_id",
                "member_id",
                "title",
                "category",
                "description",
                "hours",
                "work_date",
                "evidence_url",
                "status",
                "reviewed_by",
                "review_note",
                "reviewed_at",
                "created_at",
            }.issubset(cols)
            with _test_engine.connect() as conn:
                rev = conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
                assert rev == "0006_manual_work_logs"
        finally:
            command.upgrade(cfg, "head")


def test_cross_team_listing_returns_403(
    client: TestClient, worklog_env: Dict[str, str]
) -> None:
    """An outsider cannot list work logs belonging to another team."""
    team_id = worklog_env["team_id"]
    s1_headers = _make_auth_headers(worklog_env["s1_id"], worklog_env["s1_login"], team_ids=[team_id])
    outsider_headers = _make_auth_headers(
        worklog_env["outsider_id"],
        worklog_env["outsider_login"],
        team_ids=[worklog_env["other_team_id"]],
    )

    resp = client.post(
        f"/api/v1/teams/{team_id}/work-logs",
        json={
            "title": "Private Team Log",
            "category": "design",
            "description": "Confidential team work.",
            "hours": 1.5,
            "work_date": "2026-12-20",
        },
        headers=s1_headers,
    )
    assert resp.status_code == 201

    outsider_get = client.get(f"/api/v1/teams/{team_id}/work-logs", headers=outsider_headers)
    assert outsider_get.status_code == 403
    assert "Private Team Log" not in outsider_get.text


def test_review_rejection_and_repeated_transition(
    client: TestClient, worklog_env: Dict[str, str]
) -> None:
    """Instructor can reject a pending log and re-review an approved log to rejected."""
    team_id = worklog_env["team_id"]
    s1_headers = _make_auth_headers(worklog_env["s1_id"], worklog_env["s1_login"], team_ids=[team_id])
    inst_headers = _make_auth_headers(
        worklog_env["inst_id"], worklog_env["inst_login"], role="instructor", managed_team_ids=[team_id]
    )

    # 1. Pending -> Rejected
    r1 = client.post(
        f"/api/v1/teams/{team_id}/work-logs",
        json={
            "title": "Pending To Reject",
            "category": "other",
            "description": "Needs evidence.",
            "hours": 2.0,
            "work_date": "2026-12-18",
        },
        headers=s1_headers,
    )
    assert r1.status_code == 201
    log1_id = r1.json()["id"]

    rej = client.patch(
        f"/api/v1/teams/{team_id}/work-logs/{log1_id}/review",
        json={"status": "rejected", "review_note": "Missing supporting link."},
        headers=inst_headers,
    )
    assert rej.status_code == 200
    assert rej.json()["status"] == "rejected"
    assert rej.json()["reviewed_by"] == worklog_env["inst_id"]
    assert rej.json()["reviewed_at"] is not None
    assert rej.json()["review_note"] == "Missing supporting link."

    # 2. Pending -> Approved -> Rejected
    r2 = client.post(
        f"/api/v1/teams/{team_id}/work-logs",
        json={
            "title": "Approved Then Rejected",
            "category": "research",
            "description": "Initial research notes.",
            "hours": 3.0,
            "work_date": "2026-12-19",
        },
        headers=s1_headers,
    )
    assert r2.status_code == 201
    log2_id = r2.json()["id"]

    app_resp = client.patch(
        f"/api/v1/teams/{team_id}/work-logs/{log2_id}/review",
        json={"status": "approved", "review_note": "Looks good."},
        headers=inst_headers,
    )
    assert app_resp.status_code == 200

    re_rej = client.patch(
        f"/api/v1/teams/{team_id}/work-logs/{log2_id}/review",
        json={"status": "rejected", "review_note": "Duplicate of another task."},
        headers=inst_headers,
    )
    assert re_rej.status_code == 200
    assert re_rej.json()["status"] == "rejected"
    assert re_rej.json()["review_note"] == "Duplicate of another task."

    db = TestSessionLocal()
    try:
        persisted = db.query(ManualWorkLog).filter_by(id=log2_id).first()
        assert persisted is not None
        assert persisted.status == "rejected"
        assert persisted.review_note == "Duplicate of another task."
    finally:
        db.close()

    events = get_audit_service().get_logs_for_target(f"team:{team_id}:work_log:{log2_id}")
    reviewed_events = [e for e in events if e.action == "WORK_LOG_REVIEWED"]
    assert len(reviewed_events) >= 2


def test_work_log_cascade_deletion_on_member_and_team(
    worklog_env: Dict[str, str],
) -> None:
    """Deleting a TeamMember or Team cascades to its ManualWorkLog rows in PostgreSQL."""
    team_id = worklog_env["team_id"]
    tm1_id = worklog_env["tm1_id"]
    tm2_id = worklog_env["tm2_id"]

    db = TestSessionLocal()
    try:
        wl1_id = str(uuid.uuid4())
        wl2_id = str(uuid.uuid4())
        db.add_all([
            ManualWorkLog(
                id=wl1_id,
                team_id=team_id,
                member_id=tm1_id,
                title="Member Cascade Log",
                category="design",
                description="Will cascade on member delete.",
                hours=1.0,
                work_date=date(2026, 12, 20),
                status="pending",
            ),
            ManualWorkLog(
                id=wl2_id,
                team_id=team_id,
                member_id=tm2_id,
                title="Team Cascade Log",
                category="meeting",
                description="Will cascade on team delete.",
                hours=1.0,
                work_date=date(2026, 12, 21),
                status="pending",
            ),
        ])
        db.commit()

        # 1. Delete TeamMember -> wl1 deleted, wl2 remains
        tm1 = db.query(TeamMember).filter_by(id=tm1_id).first()
        assert tm1 is not None
        db.delete(tm1)
        db.commit()

        assert db.query(ManualWorkLog).filter_by(id=wl1_id).first() is None
        assert db.query(ManualWorkLog).filter_by(id=wl2_id).first() is not None

        # 2. Delete Team -> wl2 deleted
        team = db.query(Team).filter_by(id=team_id).first()
        assert team is not None
        db.delete(team)
        db.commit()

        assert db.query(ManualWorkLog).filter_by(id=wl2_id).first() is None
    finally:
        db.close()
