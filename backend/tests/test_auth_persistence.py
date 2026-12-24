"""Tests for Task 3: Secure GitHub Account Linking & Persistence (fairshare_test_db only).

Verifies:
  1. New OAuth user persists `github_id` and survives across fresh DB sessions.
  2. Linked user handles GitHub username changes without duplicating `User` or changing `role`.
  3. Existing seeded `student` and `instructor` accounts are NEVER auto-linked by `github_login`.
  4. Account-takeover prevention: attacker reusing a previous username gets a separate `student` account.
  5. Explicit verified linking (`POST /api/v1/auth/link-github`) via admin CLI helper preserves
     `User.id`, `User.role`, `TeamMember`, and `Team.created_by` `managed_team_ids`.
  6. Single-use DB enforcement (replaying `link_token` returns 409), plus `401`/`404`/`409`/`503`.
  7. Account-linking endpoint rejects development OAuth fallback (`503`).
  8. Verification tokens and OAuth secrets never appear in API responses or `audit_log`.
  9. Concurrency / `IntegrityError` handling in `get_or_create_github_user()` and `link_github_account()`.
  10. Migration `0004_user_github_id` safe backfill (numeric `gh_` backfilled; malformed & seeded UUIDs left NULL).
"""

import uuid
from datetime import timedelta
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect as sa_inspect, text
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.core.security import (
    create_access_token,
    create_link_verification_token,
    decode_access_token,
)
from app.db.session import get_db
from app.main import app
from app.models.operational import AuditLog
from app.models.team import Team, TeamMember, User
from app.services.audit_service import get_audit_service
from app.services.auth_service import AccountLinkConflictError, AuthService
from scripts.issue_link_token import issue_link_token_for_user

TEST_DB_URL = settings.DATABASE_URL.rsplit("/", 1)[0] + "/fairshare_test_db"


@pytest.fixture(scope="module")
def isolated_test_engine():
    engine = create_engine(TEST_DB_URL, pool_pre_ping=True, future=True)
    yield engine
    engine.dispose()


@pytest.fixture
def auth_ctx(isolated_test_engine, monkeypatch):
    """Provide isolated fairshare_test_db session and automatic cleanup."""
    SessionFactory = sessionmaker(autocommit=False, autoflush=False, bind=isolated_test_engine)
    created_team_ids: List[str] = []
    created_user_ids: List[str] = []

    def _override_get_db():
        db = SessionFactory()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setattr(settings, "GITHUB_CLIENT_ID", "test_oauth_client_id")
    monkeypatch.setattr(settings, "GITHUB_CLIENT_SECRET", "test_oauth_client_secret")

    audit = get_audit_service()
    audit.clear()
    app.dependency_overrides[get_db] = _override_get_db

    yield {
        "SessionFactory": SessionFactory,
        "client": TestClient(app),
        "created_team_ids": created_team_ids,
        "created_user_ids": created_user_ids,
    }

    app.dependency_overrides.pop(get_db, None)
    audit.clear()

    db = SessionFactory()
    try:
        if created_team_ids:
            db.query(TeamMember).filter(TeamMember.team_id.in_(created_team_ids)).delete(
                synchronize_session=False
            )
            db.query(Team).filter(Team.id.in_(created_team_ids)).delete(
                synchronize_session=False
            )
        if created_user_ids:
            db.query(AuditLog).filter(AuditLog.actor_id.in_(created_user_ids)).delete(
                synchronize_session=False
            )
            db.query(TeamMember).filter(TeamMember.user_id.in_(created_user_ids)).delete(
                synchronize_session=False
            )
            db.query(User).filter(User.id.in_(created_user_ids)).delete(
                synchronize_session=False
            )
        db.commit()
    finally:
        db.close()


def _mock_github_oauth(github_id: int, login: str):
    token_resp = MagicMock()
    token_resp.status_code = 200
    token_resp.json.return_value = {"access_token": "gho_secret_oauth_token_never_leak"}

    user_resp = MagicMock()
    user_resp.status_code = 200
    user_resp.json.return_value = {"id": github_id, "login": login}

    async def _post(*args, **kwargs):
        return token_resp

    async def _get(*args, **kwargs):
        return user_resp

    return patch("httpx.AsyncClient.post", new=_post), patch("httpx.AsyncClient.get", new=_get)


def test_new_oauth_user_persists_github_id_and_survives_fresh_session(auth_ctx):
    """New OAuth user persists immutable `github_id` and survives across sessions."""
    client = auth_ctx["client"]
    SessionFactory = auth_ctx["SessionFactory"]
    gh_num = int(uuid.uuid4().hex[:8], 16)
    expected_id = f"gh_{gh_num}"
    login = f"oauth_new_{uuid.uuid4().hex[:6]}"
    auth_ctx["created_user_ids"].append(expected_id)

    p_post, p_get = _mock_github_oauth(gh_num, login)
    with p_post, p_get:
        resp = client.post("/api/v1/auth/github/callback", json={"code": "oauth_code_1"})

    assert resp.status_code == 200
    data = resp.json()
    assert data["user"]["id"] == expected_id
    assert data["user"]["github_login"] == login
    assert data["user"]["role"] == "student"

    claims = decode_access_token(data["access_token"])
    assert claims["sub"] == expected_id
    assert claims["role"] == "student"

    fresh_db = SessionFactory()
    try:
        db_user = fresh_db.get(User, expected_id)
        assert db_user is not None
        assert db_user.github_id == str(gh_num)
        assert db_user.github_login == login
        assert db_user.role == "student"
    finally:
        fresh_db.close()


def test_returning_user_matched_by_github_id_on_login_rename(auth_ctx):
    """Linked user renaming GitHub handle updates `github_login` without duplicating User."""
    client = auth_ctx["client"]
    SessionFactory = auth_ctx["SessionFactory"]
    gh_num = int(uuid.uuid4().hex[:8], 16)
    expected_id = f"gh_{gh_num}"
    login1 = f"oauth_ret_{uuid.uuid4().hex[:6]}"
    login2 = f"oauth_renamed_{uuid.uuid4().hex[:6]}"
    auth_ctx["created_user_ids"].append(expected_id)

    p_post1, p_get1 = _mock_github_oauth(gh_num, login1)
    with p_post1, p_get1:
        r1 = client.post("/api/v1/auth/github/callback", json={"code": "c1"})
    assert r1.status_code == 200

    p_post2, p_get2 = _mock_github_oauth(gh_num, login2)
    with p_post2, p_get2:
        r2 = client.post("/api/v1/auth/github/callback", json={"code": "c2"})
    assert r2.status_code == 200
    assert r2.json()["user"]["id"] == expected_id
    assert r2.json()["user"]["github_login"] == login2

    fresh_db = SessionFactory()
    try:
        rows = fresh_db.query(User).filter(User.github_id == str(gh_num)).all()
        assert len(rows) == 1
        assert rows[0].github_login == login2
    finally:
        fresh_db.close()


def test_existing_seeded_student_and_instructor_never_auto_linked_by_username(auth_ctx):
    """Unlinked seeded student and instructor accounts are NEVER auto-linked by github_login."""
    client = auth_ctx["client"]
    SessionFactory = auth_ctx["SessionFactory"]

    seeded_inst_id = str(uuid.uuid4())
    seeded_inst_login = f"prof_seeded_{uuid.uuid4().hex[:6]}"
    seeded_stu_id = str(uuid.uuid4())
    seeded_stu_login = f"stu_seeded_{uuid.uuid4().hex[:6]}"

    attacker_inst_gh = int(uuid.uuid4().hex[:8], 16)
    attacker_stu_gh = int(uuid.uuid4().hex[:8], 16)
    auth_ctx["created_user_ids"].extend(
        [seeded_inst_id, seeded_stu_id, f"gh_{attacker_inst_gh}", f"gh_{attacker_stu_gh}"]
    )

    db = SessionFactory()
    try:
        db.add(User(id=seeded_inst_id, github_login=seeded_inst_login, role="instructor"))
        db.add(User(id=seeded_stu_id, github_login=seeded_stu_login, role="student"))
        db.commit()
    finally:
        db.close()

    # OAuth login with instructor's username must create a separate student account
    p_post1, p_get1 = _mock_github_oauth(attacker_inst_gh, seeded_inst_login)
    with p_post1, p_get1:
        r_inst = client.post("/api/v1/auth/github/callback", json={"code": "c_inst"})
    assert r_inst.status_code == 200
    assert r_inst.json()["user"]["id"] == f"gh_{attacker_inst_gh}"
    assert r_inst.json()["user"]["role"] == "student"
    assert r_inst.json()["user"]["github_login"] != seeded_inst_login

    # OAuth login with student's username must also create a separate student account
    p_post2, p_get2 = _mock_github_oauth(attacker_stu_gh, seeded_stu_login)
    with p_post2, p_get2:
        r_stu = client.post("/api/v1/auth/github/callback", json={"code": "c_stu"})
    assert r_stu.status_code == 200
    assert r_stu.json()["user"]["id"] == f"gh_{attacker_stu_gh}"
    assert r_stu.json()["user"]["role"] == "student"
    assert r_stu.json()["user"]["github_login"] != seeded_stu_login

    verify_db = SessionFactory()
    try:
        assert verify_db.get(User, seeded_inst_id).github_id is None
        assert verify_db.get(User, seeded_inst_id).role == "instructor"
        assert verify_db.get(User, seeded_stu_id).github_id is None
    finally:
        verify_db.close()


def test_account_takeover_via_recycled_github_username_prevented(auth_ctx):
    """Attacker claiming a renamed instructor's old username gets a separate student account."""
    client = auth_ctx["client"]
    SessionFactory = auth_ctx["SessionFactory"]

    victim_gh = int(uuid.uuid4().hex[:8], 16)
    victim_id = f"gh_{victim_gh}"
    old_login = f"prof_old_{uuid.uuid4().hex[:6]}"
    new_login = f"prof_new_{uuid.uuid4().hex[:6]}"
    attacker_gh = int(uuid.uuid4().hex[:8], 16)
    attacker_id = f"gh_{attacker_gh}"
    auth_ctx["created_user_ids"].extend([victim_id, attacker_id])

    db = SessionFactory()
    try:
        db.add(User(id=victim_id, github_id=str(victim_gh), github_login=old_login, role="instructor"))
        db.commit()
    finally:
        db.close()

    # Victim renames handle on GitHub
    p_post1, p_get1 = _mock_github_oauth(victim_gh, new_login)
    with p_post1, p_get1:
        r_victim = client.post("/api/v1/auth/github/callback", json={"code": "v_code"})
    assert r_victim.status_code == 200
    assert r_victim.json()["user"]["id"] == victim_id
    assert r_victim.json()["user"]["role"] == "instructor"

    # Attacker claims old_login on GitHub with a different github_id
    p_post2, p_get2 = _mock_github_oauth(attacker_gh, old_login)
    with p_post2, p_get2:
        r_attacker = client.post("/api/v1/auth/github/callback", json={"code": "a_code"})
    assert r_attacker.status_code == 200
    assert r_attacker.json()["user"]["id"] == attacker_id
    assert r_attacker.json()["user"]["role"] == "student"
    assert r_attacker.json()["user"]["github_login"] == old_login


def test_explicit_verified_account_linking_preserves_seeded_instructor_and_enforces_single_use(auth_ctx):
    """Admin-issued token + live GitHub OAuth binds github_id once and preserves role & teams."""
    client = auth_ctx["client"]
    SessionFactory = auth_ctx["SessionFactory"]

    seeded_uuid = str(uuid.uuid4())
    seeded_login = f"seeded_prof_{uuid.uuid4().hex[:6]}"
    team_id = f"t_link_own_{uuid.uuid4().hex[:8]}"
    gh_num = int(uuid.uuid4().hex[:8], 16)
    auth_ctx["created_user_ids"].append(seeded_uuid)
    auth_ctx["created_team_ids"].append(team_id)

    db = SessionFactory()
    try:
        db.add(User(id=seeded_uuid, github_login=seeded_login, role="instructor"))
        db.flush()
        db.add(
            Team(
                id=team_id,
                name="Link Preserved Team",
                course="CS 490",
                repo_url="https://github.com/fairshare/link-own",
                created_by=seeded_uuid,
            )
        )
        db.commit()

        link_token = issue_link_token_for_user(db=db, user_id=seeded_uuid, expires_minutes=15)
    finally:
        db.close()

    # Link via POST /api/v1/auth/link-github
    p_post, p_get = _mock_github_oauth(gh_num, seeded_login)
    with p_post, p_get:
        resp = client.post(
            "/api/v1/auth/link-github",
            json={"code": "live_link_code", "link_token": link_token},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert link_token not in resp.text
    assert "gho_secret_oauth_token_never_leak" not in resp.text
    user = body["user"]
    assert user["id"] == seeded_uuid
    assert user["github_login"] == seeded_login
    assert user["role"] == "instructor"
    assert team_id in user["managed_team_ids"]

    # Subsequent OAuth login now matches by immutable github_id
    p_post2, p_get2 = _mock_github_oauth(gh_num, f"{seeded_login}_renamed")
    with p_post2, p_get2:
        login_resp = client.post("/api/v1/auth/github/callback", json={"code": "login_after_link"})
    assert login_resp.status_code == 200
    assert login_resp.json()["user"]["id"] == seeded_uuid
    assert login_resp.json()["user"]["role"] == "instructor"

    # Replaying link_token is rejected with 409 (DB github_id binding enforces single-use)
    p_post3, p_get3 = _mock_github_oauth(gh_num, seeded_login)
    with p_post3, p_get3:
        replay = client.post(
            "/api/v1/auth/link-github",
            json={"code": "replay_code", "link_token": link_token},
        )
    assert replay.status_code == 409

    # CLI refuses to issue another token for an already-linked user
    db_chk = SessionFactory()
    try:
        with pytest.raises(ValueError, match="already linked"):
            issue_link_token_for_user(db=db_chk, user_id=seeded_uuid)

        audit_rows = db_chk.query(AuditLog).filter(AuditLog.actor_id == seeded_uuid).all()
        assert any(r.action == "GITHUB_ACCOUNT_LINKED" for r in audit_rows)
        assert all(link_token not in r.target and link_token not in r.action for r in audit_rows)
    finally:
        db_chk.close()


def test_link_github_validation_conflicts_and_no_dev_fallback(auth_ctx, monkeypatch):
    """Verify 401 on invalid/expired/wrong-purpose link_token, 404 missing user, 409 conflict, 503 placeholder."""
    client = auth_ctx["client"]
    SessionFactory = auth_ctx["SessionFactory"]

    # 1. Wrong-purpose / tampered / expired link tokens -> 401
    wrong_purpose = create_access_token(subject="usr_x", role="student")
    assert (
        client.post(
            "/api/v1/auth/link-github",
            json={"code": "c", "link_token": wrong_purpose},
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/api/v1/auth/link-github",
            json={"code": "c", "link_token": "tampered.jwt.token"},
        ).status_code
        == 401
    )
    expired_token = create_access_token(
        subject="usr_x",
        role="student",
        expires_delta=timedelta(seconds=-10),
        additional_claims={"purpose": "github_link", "jti": "j1"},
    )
    assert (
        client.post(
            "/api/v1/auth/link-github",
            json={"code": "c", "link_token": expired_token},
        ).status_code
        == 401
    )

    # 2. Conflict when GitHub account is already linked to another user -> 409
    user_a = str(uuid.uuid4())
    user_b = str(uuid.uuid4())
    gh_num = int(uuid.uuid4().hex[:8], 16)
    auth_ctx["created_user_ids"].extend([user_a, user_b])

    db = SessionFactory()
    try:
        db.add(User(id=user_a, github_id=str(gh_num), github_login=f"ua_{uuid.uuid4().hex[:6]}", role="student"))
        db.add(User(id=user_b, github_login=f"ub_{uuid.uuid4().hex[:6]}", role="student"))
        db.commit()
        token_b = issue_link_token_for_user(db=db, user_id=user_b)
    finally:
        db.close()

    p_post, p_get = _mock_github_oauth(gh_num, "any_login")
    with p_post, p_get:
        conflict_resp = client.post(
            "/api/v1/auth/link-github",
            json={"code": "c_conf", "link_token": token_b},
        )
    assert conflict_resp.status_code == 409

    # 3. Placeholder OAuth credentials never use dev fallback -> 503
    monkeypatch.setattr(settings, "GITHUB_CLIENT_ID", "placeholder_client_id")
    monkeypatch.setattr(settings, "GITHUB_CLIENT_SECRET", "placeholder_client_secret")
    monkeypatch.setattr(settings, "ENABLE_DEV_AUTH_FALLBACK", True)
    no_fallback = client.post(
        "/api/v1/auth/link-github",
        json={"code": "dev_oauth_code", "link_token": token_b},
    )
    assert no_fallback.status_code == 503


def test_link_token_nonexistent_user_404_and_bearer_rejection_401(auth_ctx):
    """Valid link_token for missing user returns 404; link_token cannot be used as Bearer JWT (401)."""
    client = auth_ctx["client"]
    missing_user_id = f"missing_usr_{uuid.uuid4().hex[:8]}"
    valid_missing_token = create_link_verification_token(user_id=missing_user_id, expires_minutes=15)

    # 1. Using a link_token as Bearer token on /me must be rejected with 401
    me_resp = client.get("/api/v1/me", headers={"Authorization": f"Bearer {valid_missing_token}"})
    assert me_resp.status_code == 401

    # 2. Valid link_token for a nonexistent FairShare user returns 404 on /auth/link-github
    p_post, p_get = _mock_github_oauth(998877, "ghost_user")
    with p_post, p_get:
        link_resp = client.post(
            "/api/v1/auth/link-github",
            json={"code": "valid_code", "link_token": valid_missing_token},
        )
    assert link_resp.status_code == 404


@pytest.mark.parametrize(
    "bad_user_payload",
    [
        {"login": "no_id_user"},
        {"id": None, "login": "null_id_user"},
        {"id": "", "login": "empty_id_user"},
        {"id": "not_numeric", "login": "alpha_id_user"},
        {"id": True, "login": "bool_id_user"},
        {"id": 0, "login": "zero_id_user"},
    ],
)
def test_missing_or_invalid_github_id_returns_502(auth_ctx, bad_user_payload):
    """Missing, null, empty, or non-numeric GitHub /user id returns 502 without username fallback."""
    client = auth_ctx["client"]
    SessionFactory = auth_ctx["SessionFactory"]

    token_resp = MagicMock()
    token_resp.status_code = 200
    token_resp.json.return_value = {"access_token": "gho_mocked_token"}

    user_resp = MagicMock()
    user_resp.status_code = 200
    user_resp.json.return_value = bad_user_payload

    async def _post(*args, **kwargs):
        return token_resp

    async def _get(*args, **kwargs):
        return user_resp

    with patch("httpx.AsyncClient.post", new=_post), patch("httpx.AsyncClient.get", new=_get):
        cb_resp = client.post("/api/v1/auth/github/callback", json={"code": "bad_id_code"})
    assert cb_resp.status_code == 502

    # Also verify /auth/link-github rejects invalid GitHub /user id with 502
    target_id = str(uuid.uuid4())
    auth_ctx["created_user_ids"].append(target_id)
    db = SessionFactory()
    try:
        db.add(User(id=target_id, github_login=f"t_{uuid.uuid4().hex[:6]}", role="student"))
        db.commit()
        link_token = issue_link_token_for_user(db=db, user_id=target_id)
    finally:
        db.close()

    with patch("httpx.AsyncClient.post", new=_post), patch("httpx.AsyncClient.get", new=_get):
        link_resp = client.post(
            "/api/v1/auth/link-github",
            json={"code": "bad_id_link", "link_token": link_token},
        )
    assert link_resp.status_code == 502


def test_student_team_ids_loaded_and_me_reflects_db_membership_changes(auth_ctx):
    """Login loads TeamMember team_ids and GET /me reflects live DB membership additions."""
    client = auth_ctx["client"]
    SessionFactory = auth_ctx["SessionFactory"]

    gh_num = int(uuid.uuid4().hex[:8], 16)
    stu_id = f"gh_{gh_num}"
    stu_login = f"stu_live_{uuid.uuid4().hex[:6]}"
    team1_id = f"t_mem_1_{uuid.uuid4().hex[:8]}"
    team2_id = f"t_mem_2_{uuid.uuid4().hex[:8]}"
    auth_ctx["created_user_ids"].append(stu_id)
    auth_ctx["created_team_ids"].extend([team1_id, team2_id])

    db = SessionFactory()
    try:
        db.add(User(id=stu_id, github_id=str(gh_num), github_login=stu_login, role="student"))
        db.add(Team(id=team1_id, name="Team One", course="CS 401", repo_url=""))
        db.add(Team(id=team2_id, name="Team Two", course="CS 401", repo_url=""))
        db.flush()
        db.add(TeamMember(id=str(uuid.uuid4()), team_id=team1_id, user_id=stu_id))
        db.commit()
    finally:
        db.close()

    p_post, p_get = _mock_github_oauth(gh_num, stu_login)
    with p_post, p_get:
        login_resp = client.post("/api/v1/auth/github/callback", json={"code": "stu_code"})

    assert login_resp.status_code == 200
    token = login_resp.json()["access_token"]
    assert login_resp.json()["user"]["team_ids"] == [team1_id]

    db2 = SessionFactory()
    try:
        db2.add(TeamMember(id=str(uuid.uuid4()), team_id=team2_id, user_id=stu_id))
        db2.commit()
    finally:
        db2.close()

    me_resp = client.get("/api/v1/me", headers={"Authorization": f"Bearer {token}"})
    assert me_resp.status_code == 200
    me_data = me_resp.json()
    assert set(me_data["team_ids"]) == {team1_id, team2_id}
    assert me_data["managed_team_ids"] == []


def test_real_oauth_returns_503_when_database_unavailable(monkeypatch):
    """Real OAuth login returns HTTP 503 when PostgreSQL is unavailable."""
    monkeypatch.setattr(settings, "GITHUB_CLIENT_ID", "live_id")
    monkeypatch.setattr(settings, "GITHUB_CLIENT_SECRET", "live_secret")

    def _none_db():
        yield None

    app.dependency_overrides[get_db] = _none_db
    try:
        client = TestClient(app)
        p_post, p_get = _mock_github_oauth(111222, "db_down_user")
        with p_post, p_get:
            resp = client.post("/api/v1/auth/github/callback", json={"code": "code_503"})
        assert resp.status_code == 503
    finally:
        app.dependency_overrides.pop(get_db, None)

    class _BrokenSession:
        def query(self, *args, **kwargs):
            raise OperationalError("SELECT", {}, Exception("db down"))

    def _broken_db():
        yield _BrokenSession()

    app.dependency_overrides[get_db] = _broken_db
    try:
        client = TestClient(app)
        p_post, p_get = _mock_github_oauth(111222, "db_down_user")
        with p_post, p_get:
            resp = client.post("/api/v1/auth/github/callback", json={"code": "code_503_err"})
        assert resp.status_code == 503
    finally:
        app.dependency_overrides.pop(get_db, None)


def test_dev_oauth_fallback_has_no_sample_teams_and_no_db_writes(monkeypatch):
    """Dev OAuth fallback returns student with empty team_ids and no hardcoded sample teams."""
    monkeypatch.setattr(settings, "GITHUB_CLIENT_ID", "placeholder_client_id")
    monkeypatch.setattr(settings, "GITHUB_CLIENT_SECRET", "placeholder_client_secret")
    monkeypatch.setattr(settings, "ENABLE_DEV_AUTH_FALLBACK", True)

    def _none_db():
        yield None

    app.dependency_overrides[get_db] = _none_db
    try:
        client = TestClient(app)
        resp = client.post("/api/v1/auth/github/callback", json={"code": "dev_oauth_code"})
        assert resp.status_code == 200
        user = resp.json()["user"]
        assert user["id"] == "dev_github_sample"
        assert user["github_login"] == "developer"
        assert user["role"] == "student"
        assert user["team_ids"] == []
        assert user["managed_team_ids"] == []
    finally:
        app.dependency_overrides.pop(get_db, None)


def test_concurrency_integrity_error_handling_in_auth_service(auth_ctx):
    """Simulated IntegrityError on concurrent OAuth signup recovers; link conflict raises 409."""
    SessionFactory = auth_ctx["SessionFactory"]
    gh_num = int(uuid.uuid4().hex[:8], 16)
    gh_user_id = f"gh_{gh_num}"
    login = f"race_{uuid.uuid4().hex[:6]}"
    target_id = str(uuid.uuid4())
    auth_ctx["created_user_ids"].extend([gh_user_id, target_id])

    # Pre-seed the winning concurrent row
    db = SessionFactory()
    try:
        db.add(User(id=gh_user_id, github_id=str(gh_num), github_login=login, role="student"))
        db.add(User(id=target_id, github_login=f"t_{uuid.uuid4().hex[:6]}", role="student"))
        db.commit()
    finally:
        db.close()

    # Simulate race where initial SELECT missed, INSERT hits IntegrityError, and recovery finds row
    svc = AuthService()
    session = SessionFactory()
    try:
        with patch.object(svc, "_find_by_github_id", side_effect=[None, session.get(User, gh_user_id)]):
            with patch.object(session, "commit", side_effect=IntegrityError("INSERT", {}, Exception("dup"))):
                recovered = svc.get_or_create_github_user(session, str(gh_num), login)
                assert recovered.id == gh_user_id

        # Simulate IntegrityError during link_github_account -> raises AccountLinkConflictError
        with patch.object(session, "commit", side_effect=IntegrityError("UPDATE", {}, Exception("dup"))):
            with pytest.raises(AccountLinkConflictError):
                svc.link_github_account(session, target_id, str(gh_num + 1), "new_login")
    finally:
        session.close()


def test_alembic_0004_backfill_safety_and_downgrade_upgrade_on_test_db():
    """Verify migration 0004 safely backfills numeric gh_ IDs, skips malformed/UUIDs, and downgrades."""
    backend_dir = Path(__file__).resolve().parent.parent
    alembic_cfg = Config(str(backend_dir / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(backend_dir / "alembic"))

    original_url = settings.DATABASE_URL
    settings.DATABASE_URL = TEST_DB_URL
    engine = create_engine(TEST_DB_URL, pool_pre_ping=True, future=True)
    SessionFactory = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    valid_legacy_num = str(int(uuid.uuid4().hex[:7], 16))
    valid_legacy_id = f"gh_{valid_legacy_num}"
    malformed_id = f"gh_bad_{uuid.uuid4().hex[:6]}"

    try:
        command.downgrade(alembic_cfg, "0003_team_created_by")
        assert "github_id" not in [c["name"] for c in sa_inspect(engine).get_columns("users")]

        db = SessionFactory()
        try:
            db.execute(
                text("INSERT INTO users (id, github_login, role) VALUES (:id, :login, 'student')"),
                {"id": valid_legacy_id, "login": f"leg_{valid_legacy_num}"},
            )
            db.execute(
                text("INSERT INTO users (id, github_login, role) VALUES (:id, :login, 'student')"),
                {"id": malformed_id, "login": f"mal_{uuid.uuid4().hex[:6]}"},
            )
            db.commit()
        finally:
            db.close()

        command.upgrade(alembic_cfg, "head")
        assert "github_id" in [c["name"] for c in sa_inspect(engine).get_columns("users")]

        verify_db = SessionFactory()
        try:
            assert verify_db.get(User, valid_legacy_id).github_id == valid_legacy_num
            assert verify_db.get(User, malformed_id).github_id is None
            # Seeded UUID users stay unlinked (github_id=None)
            seeded_prof = verify_db.query(User).filter(User.github_login == "prof_alan").first()
            assert seeded_prof is not None
            assert seeded_prof.github_id is None
        finally:
            verify_db.close()
    finally:
        cleanup_db = SessionFactory()
        try:
            cleanup_db.query(User).filter(User.id.in_([valid_legacy_id, malformed_id])).delete(
                synchronize_session=False
            )
            cleanup_db.commit()
        finally:
            cleanup_db.close()
        try:
            command.upgrade(alembic_cfg, "head")
        finally:
            settings.DATABASE_URL = original_url
            engine.dispose()
