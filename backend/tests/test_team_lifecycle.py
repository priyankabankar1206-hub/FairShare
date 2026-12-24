"""Tests for FairShare Task 1: Team Lifecycle PostgreSQL Persistence & Authorization.

Verifies:
  1. POST /api/v1/teams persists Team (and student TeamMember) in PostgreSQL.
  2. Optional course and repo_url fields satisfy NOT NULL database constraints.
  3. Instructors creating teams are not inserted into team_members (consent unaffected).
  4. GET /api/v1/teams returns real PostgreSQL records scoped to user access.
  5. GET /api/v1/teams/{team_id} retrieves persisted team details across sessions.
  6. POST /api/v1/teams/{team_id}/repo validates GitHub URLs and persists updates.
  7. Missing teams return 404 Not Found.
  8. Unauthenticated requests return 401; unauthorized student/instructor access returns 403.
  9. Database unavailability returns 503 Service Unavailable across all 4 endpoints.
  10. Audit events (TEAM_CREATED, REPO_ATTACHED) are recorded.
"""

import uuid
from typing import List
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.core.security import create_access_token
from app.db.session import get_db
from app.main import app
from app.models.team import Team, TeamMember, User
from app.services.audit_service import get_audit_service
from app.services.consent_service import get_consent_service


TEST_DB_URL = settings.DATABASE_URL.rsplit("/", 1)[0] + "/fairshare_test_db"


@pytest.fixture(scope="module")
def isolated_test_engine():
    engine = create_engine(TEST_DB_URL, pool_pre_ping=True, future=True)
    yield engine
    engine.dispose()


@pytest.fixture
def isolated_db_ctx(isolated_test_engine):
    """Provide an isolated fairshare_test_db session factory and automatic cleanup."""
    SessionFactory = sessionmaker(autocommit=False, autoflush=False, bind=isolated_test_engine)
    created_team_ids: List[str] = []
    created_user_ids: List[str] = []

    def _override_get_db():
        db = SessionFactory()
        try:
            yield db
        finally:
            db.close()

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

    cleanup_db = SessionFactory()
    try:
        if created_team_ids:
            cleanup_db.query(TeamMember).filter(TeamMember.team_id.in_(created_team_ids)).delete(
                synchronize_session=False
            )
            cleanup_db.query(Team).filter(Team.id.in_(created_team_ids)).delete(
                synchronize_session=False
            )
        if created_user_ids:
            cleanup_db.query(User).filter(User.id.in_(created_user_ids)).delete(
                synchronize_session=False
            )
        cleanup_db.commit()
    finally:
        cleanup_db.close()


def _auth_headers(user_id: str, role: str, login: str, team_ids=None, managed_team_ids=None) -> dict:
    token = create_access_token(
        subject=user_id,
        role=role,
        github_login=login,
        team_ids=team_ids or [],
        managed_team_ids=managed_team_ids or [],
    )
    return {"Authorization": f"Bearer {token}"}


def test_create_list_get_and_attach_repo_persist_across_sessions(isolated_db_ctx):
    """Full Team Lifecycle flow persists in PostgreSQL across separate sessions."""
    client = isolated_db_ctx["client"]
    SessionFactory = isolated_db_ctx["SessionFactory"]
    student_id = f"usr_lc_{uuid.uuid4().hex[:8]}"
    isolated_db_ctx["created_user_ids"].append(student_id)
    headers = _auth_headers(student_id, "student", f"gh_{student_id}")

    # 1. Create team with optional course/repo_url omitted (tests NOT NULL handling)
    create_resp = client.post(
        "/api/v1/teams",
        json={"name": "Lifecycle Phoenix"},
        headers=headers,
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    team_id = created["id"]
    isolated_db_ctx["created_team_ids"].append(team_id)

    assert team_id != "t_sample_001"
    assert created["name"] == "Lifecycle Phoenix"
    assert created["course"] == "General"
    assert created["repo_url"] == ""
    assert created["created_at"] is not None

    # 2. Verify persistence in a brand-new separate DB session
    verify_db = SessionFactory()
    try:
        db_team = verify_db.query(Team).filter(Team.id == team_id).first()
        assert db_team is not None
        assert db_team.name == "Lifecycle Phoenix"
        assert db_team.course == "General"
        assert db_team.repo_url == ""

        db_member = (
            verify_db.query(TeamMember)
            .filter(TeamMember.team_id == team_id, TeamMember.user_id == student_id)
            .first()
        )
        assert db_member is not None
        assert db_member.consent_at is None
    finally:
        verify_db.close()

    # 3. GET /teams returns the real persisted record (and no Sample Team)
    list_resp = client.get("/api/v1/teams", headers=headers)
    assert list_resp.status_code == 200
    teams_list = list_resp.json()
    assert len(teams_list) == 1
    assert teams_list[0]["id"] == team_id
    assert teams_list[0]["name"] == "Lifecycle Phoenix"

    # 4. GET /teams/{team_id} retrieves persisted team details for its creator
    get_resp = client.get(f"/api/v1/teams/{team_id}", headers=headers)
    assert get_resp.status_code == 200
    assert get_resp.json()["id"] == team_id
    assert get_resp.json()["name"] == "Lifecycle Phoenix"

    # 5. POST /teams/{team_id}/repo validates & persists GitHub URL
    repo_resp = client.post(
        f"/api/v1/teams/{team_id}/repo",
        json={"repo_url": "https://github.com/fairshare-org/phoenix-project/"},
        headers=headers,
    )
    assert repo_resp.status_code == 200
    repo_data = repo_resp.json()
    assert repo_data["repo_url"] == "https://github.com/fairshare-org/phoenix-project"

    # 6. Verify updated repo_url persists in a new DB session and GET /teams/{team_id}
    verify_db2 = SessionFactory()
    try:
        refreshed = verify_db2.query(Team).filter(Team.id == team_id).first()
        assert refreshed is not None
        assert refreshed.repo_url == "https://github.com/fairshare-org/phoenix-project"
    finally:
        verify_db2.close()

    get_after = client.get(f"/api/v1/teams/{team_id}", headers=headers)
    assert get_after.status_code == 200
    assert get_after.json()["repo_url"] == "https://github.com/fairshare-org/phoenix-project"

    # 7. Verify audit log recorded TEAM_CREATED and REPO_ATTACHED
    audit_logs = get_audit_service().get_logs_for_target(f"team:{team_id}")
    actions = {entry.action for entry in audit_logs}
    assert "TEAM_CREATED" in actions
    assert "REPO_ATTACHED" in actions


def test_student_cannot_access_or_modify_another_students_team(isolated_db_ctx):
    """Students cannot read or attach repos to teams they do not belong to (403)."""
    client = isolated_db_ctx["client"]
    owner_id = f"usr_owner_{uuid.uuid4().hex[:8]}"
    other_id = f"usr_other_{uuid.uuid4().hex[:8]}"
    isolated_db_ctx["created_user_ids"].extend([owner_id, other_id])

    owner_headers = _auth_headers(owner_id, "student", f"gh_{owner_id}")
    other_headers = _auth_headers(other_id, "student", f"gh_{other_id}")

    create_resp = client.post(
        "/api/v1/teams",
        json={
            "name": "Owner Private Team",
            "course": "CS 410",
            "repo_url": "https://github.com/fairshare-org/private-team",
        },
        headers=owner_headers,
    )
    assert create_resp.status_code == 201
    team_id = create_resp.json()["id"]
    isolated_db_ctx["created_team_ids"].append(team_id)

    # Other student does not see the team in GET /teams
    other_list = client.get("/api/v1/teams", headers=other_headers)
    assert other_list.status_code == 200
    assert all(t["id"] != team_id for t in other_list.json())

    # Other student gets 403 on GET /teams/{team_id} and POST /teams/{team_id}/repo
    assert client.get(f"/api/v1/teams/{team_id}", headers=other_headers).status_code == 403
    assert (
        client.post(
            f"/api/v1/teams/{team_id}/repo",
            json={"repo_url": "https://github.com/fairshare-org/hijack"},
            headers=other_headers,
        ).status_code
        == 403
    )


def test_instructor_creation_does_not_affect_consent_members(isolated_db_ctx):
    """Instructors creating teams are not inserted into team_members."""
    client = isolated_db_ctx["client"]
    SessionFactory = isolated_db_ctx["SessionFactory"]
    inst_id = f"usr_inst_{uuid.uuid4().hex[:8]}"
    student_id = f"usr_stu_{uuid.uuid4().hex[:8]}"
    isolated_db_ctx["created_user_ids"].extend([inst_id, student_id])

    inst_headers = _auth_headers(
        inst_id,
        "instructor",
        f"gh_{inst_id}",
        managed_team_ids=["*"],
    )
    create_resp = client.post(
        "/api/v1/teams",
        json={"name": "Instructor Created Team", "course": "CS 499"},
        headers=inst_headers,
    )
    assert create_resp.status_code == 201
    team_id = create_resp.json()["id"]
    isolated_db_ctx["created_team_ids"].append(team_id)

    # Instructor must NOT be in team_members
    db = SessionFactory()
    try:
        members = db.query(TeamMember).filter(TeamMember.team_id == team_id).all()
        assert members == []

        # Enroll and consent a single student; consent must succeed without requiring instructor consent
        db.add(User(id=student_id, github_login=f"gh_{student_id}", role="student"))
        db.flush()
        db.add(TeamMember(id=str(uuid.uuid4()), team_id=team_id, user_id=student_id, consent_at=None))
        db.commit()

        consent_svc = get_consent_service()
        consent_svc.record_member_consent(team_id, student_id, consent_given=True, db=db)
        assert consent_svc.is_team_consented(team_id, db=db) is True
    finally:
        db.close()

    # Instructor with wildcard sees the team in GET /teams and GET /teams/{id}
    list_resp = client.get("/api/v1/teams", headers=inst_headers)
    assert list_resp.status_code == 200
    assert any(t["id"] == team_id for t in list_resp.json())
    assert client.get(f"/api/v1/teams/{team_id}", headers=inst_headers).status_code == 200


def test_missing_team_returns_404(isolated_db_ctx):
    """GET /teams/{id} and POST /teams/{id}/repo return 404 when team does not exist."""
    client = isolated_db_ctx["client"]
    missing_id = f"missing_{uuid.uuid4().hex[:8]}"
    headers = _auth_headers(
        "usr_inst_wildcard",
        "instructor",
        "prof_wildcard",
        managed_team_ids=[missing_id],
    )

    get_resp = client.get(f"/api/v1/teams/{missing_id}", headers=headers)
    assert get_resp.status_code == 404

    repo_resp = client.post(
        f"/api/v1/teams/{missing_id}/repo",
        json={"repo_url": "https://github.com/fairshare-org/missing-team"},
        headers=headers,
    )
    assert repo_resp.status_code == 404


def test_invalid_repo_urls_rejected_with_422(isolated_db_ctx):
    """Invalid repository URLs are rejected with HTTP 422 before saving."""
    client = isolated_db_ctx["client"]
    student_id = f"usr_val_{uuid.uuid4().hex[:8]}"
    isolated_db_ctx["created_user_ids"].append(student_id)
    headers = _auth_headers(student_id, "student", f"gh_{student_id}")

    # Invalid repo_url on POST /teams
    bad_create = client.post(
        "/api/v1/teams",
        json={"name": "Bad Repo Team", "repo_url": "https://gitlab.com/not-github/repo"},
        headers=headers,
    )
    assert bad_create.status_code == 422

    # Valid team creation, then invalid repo_url on POST /teams/{id}/repo
    ok_create = client.post(
        "/api/v1/teams",
        json={"name": "Valid Team For Repo Test", "course": "CS 401"},
        headers=headers,
    )
    assert ok_create.status_code == 201
    team_id = ok_create.json()["id"]
    isolated_db_ctx["created_team_ids"].append(team_id)

    for bad_url in [
        "",
        "not-a-url",
        "https://gitlab.com/owner/repo",
        "https://github.com/only-owner",
        "https://github.com/owner/repo with spaces",
        "https://github.com/owner/..",
    ]:
        resp = client.post(
            f"/api/v1/teams/{team_id}/repo",
            json={"repo_url": bad_url},
            headers=headers,
        )
        assert resp.status_code == 422


def test_unauthenticated_requests_return_401(isolated_db_ctx):
    """All 4 Team Lifecycle endpoints reject unauthenticated requests with 401."""
    client = isolated_db_ctx["client"]
    assert client.post("/api/v1/teams", json={"name": "No Auth"}).status_code == 401
    assert client.get("/api/v1/teams").status_code == 401
    assert client.get("/api/v1/teams/t_any").status_code == 401
    assert (
        client.post(
            "/api/v1/teams/t_any/repo",
            json={"repo_url": "https://github.com/fairshare-org/repo"},
        ).status_code
        == 401
    )


def test_database_unavailable_returns_503():
    """All 4 Team Lifecycle endpoints return 503 when PostgreSQL is unavailable (never fall back)."""
    headers = _auth_headers(
        "usr_db_down",
        "student",
        "gh_db_down",
        team_ids=["t_any"],
    )

    def _none_db():
        yield None

    app.dependency_overrides[get_db] = _none_db
    try:
        client = TestClient(app)
        assert client.post("/api/v1/teams", json={"name": "Down DB"}, headers=headers).status_code == 503
        assert client.get("/api/v1/teams", headers=headers).status_code == 503
        assert client.get("/api/v1/teams/t_any", headers=headers).status_code == 503
        assert (
            client.post(
                "/api/v1/teams/t_any/repo",
                json={"repo_url": "https://github.com/fairshare-org/repo"},
                headers=headers,
            ).status_code
            == 503
        )
    finally:
        app.dependency_overrides.pop(get_db, None)


def test_database_operational_error_returns_503():
    """Endpoints return 503 when SQLAlchemy session raises OperationalError on query."""
    headers = _auth_headers(
        "usr_db_err",
        "student",
        "gh_db_err",
        team_ids=["t_any"],
    )

    class _BrokenSession:
        def query(self, *args, **kwargs):
            raise OperationalError("SELECT 1", {}, Exception("connection refused"))

        def add(self, *args, **kwargs):
            raise OperationalError("INSERT", {}, Exception("connection refused"))

        def rollback(self):
            pass

    def _broken_db():
        yield _BrokenSession()

    app.dependency_overrides[get_db] = _broken_db
    try:
        client = TestClient(app)
        assert client.post("/api/v1/teams", json={"name": "Err DB"}, headers=headers).status_code == 503
        assert client.get("/api/v1/teams", headers=headers).status_code == 503
        assert client.get("/api/v1/teams/t_any", headers=headers).status_code == 503
        assert (
            client.post(
                "/api/v1/teams/t_any/repo",
                json={"repo_url": "https://github.com/fairshare-org/repo"},
                headers=headers,
            ).status_code
            == 503
        )
    finally:
        app.dependency_overrides.pop(get_db, None)


def test_instructor_ownership_without_wildcard_and_isolation(isolated_db_ctx):
    """Instructor without wildcard owns created teams, sees managed teams, and is isolated from others."""
    client = isolated_db_ctx["client"]
    SessionFactory = isolated_db_ctx["SessionFactory"]

    inst_a_id = f"usr_inst_a_{uuid.uuid4().hex[:8]}"
    inst_b_id = f"usr_inst_b_{uuid.uuid4().hex[:8]}"
    managed_team_id = f"team_mgr_{uuid.uuid4().hex[:8]}"
    isolated_db_ctx["created_user_ids"].extend([inst_a_id, inst_b_id])
    isolated_db_ctx["created_team_ids"].append(managed_team_id)

    # Seed a managed team for Instructor B (not created by B)
    seed_db = SessionFactory()
    try:
        seed_db.add(
            Team(
                id=managed_team_id,
                name="Managed Team B",
                course="CS 402",
                repo_url="https://github.com/fairshare-org/managed-b",
                created_by=None,
            )
        )
        seed_db.commit()
    finally:
        seed_db.close()

    inst_a_headers = _auth_headers(inst_a_id, "instructor", f"gh_{inst_a_id}", managed_team_ids=[])
    inst_b_headers = _auth_headers(
        inst_b_id,
        "instructor",
        f"gh_{inst_b_id}",
        managed_team_ids=[managed_team_id],
    )

    # 1. Instructor A creates a team (no wildcard in JWT)
    create_resp = client.post(
        "/api/v1/teams",
        json={"name": "Instructor A Cohort", "course": "CS 450"},
        headers=inst_a_headers,
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    team_a_id = created["id"]
    isolated_db_ctx["created_team_ids"].append(team_a_id)
    assert set(created.keys()) == {"id", "name", "course", "repo_url", "created_at"}

    # 2. Verify created_by persists in PostgreSQL & Instructor A is NOT in team_members
    verify_db = SessionFactory()
    try:
        db_team = verify_db.query(Team).filter(Team.id == team_a_id).first()
        assert db_team is not None
        assert db_team.created_by == inst_a_id
        assert verify_db.query(TeamMember).filter(TeamMember.team_id == team_a_id).all() == []
    finally:
        verify_db.close()

    # 3. Instructor A can list, get, and attach repo to their own created team
    list_a = client.get("/api/v1/teams", headers=inst_a_headers)
    assert list_a.status_code == 200
    a_ids = {t["id"] for t in list_a.json()}
    assert team_a_id in a_ids
    assert managed_team_id not in a_ids

    assert client.get(f"/api/v1/teams/{team_a_id}", headers=inst_a_headers).status_code == 200
    repo_a = client.post(
        f"/api/v1/teams/{team_a_id}/repo",
        json={"repo_url": "https://github.com/fairshare-org/cohort-a"},
        headers=inst_a_headers,
    )
    assert repo_a.status_code == 200
    assert repo_a.json()["repo_url"] == "https://github.com/fairshare-org/cohort-a"

    # 4. Instructor B cannot list, get (403), or attach repo (403) to Instructor A's team
    list_b = client.get("/api/v1/teams", headers=inst_b_headers)
    assert list_b.status_code == 200
    b_ids = {t["id"] for t in list_b.json()}
    assert managed_team_id in b_ids
    assert team_a_id not in b_ids

    assert client.get(f"/api/v1/teams/{team_a_id}", headers=inst_b_headers).status_code == 403
    assert (
        client.post(
            f"/api/v1/teams/{team_a_id}/repo",
            json={"repo_url": "https://github.com/fairshare-org/hijack"},
            headers=inst_b_headers,
        ).status_code
        == 403
    )

    # 5. Instructor B retains access to managed_team_id; Instructor A gets 403 on it
    assert client.get(f"/api/v1/teams/{managed_team_id}", headers=inst_b_headers).status_code == 200
    assert client.get(f"/api/v1/teams/{managed_team_id}", headers=inst_a_headers).status_code == 403


def test_deleting_creator_user_sets_created_by_null_without_deleting_team(isolated_db_ctx):
    """ON DELETE SET NULL preserves the team when its creator user is deleted."""
    client = isolated_db_ctx["client"]
    SessionFactory = isolated_db_ctx["SessionFactory"]

    inst_id = f"usr_del_inst_{uuid.uuid4().hex[:8]}"
    inst_headers = _auth_headers(inst_id, "instructor", f"gh_{inst_id}", managed_team_ids=[])

    create_resp = client.post(
        "/api/v1/teams",
        json={"name": "Preserved Team", "course": "CS 460"},
        headers=inst_headers,
    )
    assert create_resp.status_code == 201
    team_id = create_resp.json()["id"]
    isolated_db_ctx["created_team_ids"].append(team_id)

    db = SessionFactory()
    try:
        db.query(User).filter(User.id == inst_id).delete()
        db.commit()

        preserved_team = db.query(Team).filter(Team.id == team_id).first()
        assert preserved_team is not None
        assert preserved_team.created_by is None
    finally:
        db.close()


def test_alembic_0003_upgrade_and_downgrade_on_isolated_test_db():
    """Verify migration 0003_team_created_by cleanly downgrades and upgrades on fairshare_test_db."""
    from pathlib import Path
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import inspect as sa_inspect

    backend_dir = Path(__file__).resolve().parent.parent
    alembic_cfg = Config(str(backend_dir / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(backend_dir / "alembic"))

    original_url = settings.DATABASE_URL
    settings.DATABASE_URL = TEST_DB_URL
    engine = create_engine(TEST_DB_URL, pool_pre_ping=True, future=True)
    try:
        command.downgrade(alembic_cfg, "0002_jobs_and_identities")
        cols_after_down = [c["name"] for c in sa_inspect(engine).get_columns("teams")]
        assert "created_by" not in cols_after_down

        command.upgrade(alembic_cfg, "head")
        insp = sa_inspect(engine)
        cols_after_up = [c["name"] for c in insp.get_columns("teams")]
        assert "created_by" in cols_after_up
        fks = insp.get_foreign_keys("teams")
        assert any(
            fk["referred_table"] == "users"
            and fk["constrained_columns"] == ["created_by"]
            and fk["options"].get("ondelete") == "SET NULL"
            for fk in fks
        )
    finally:
        # Ensure test DB is always left at head and original DATABASE_URL restored
        try:
            command.upgrade(alembic_cfg, "head")
        finally:
            settings.DATABASE_URL = original_url
            engine.dispose()
