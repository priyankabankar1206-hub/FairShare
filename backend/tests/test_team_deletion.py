"""Comprehensive tests for Task 2: Team Data Deletion (Section 6.6 & 7.2).

Uses isolated `fairshare_test_db` and pytest tmp_path directories. Never touches `fairshare_db`.
Verifies:
  1. Cascade deletion across all 13 child/grandchild tables via DELETE /api/v1/teams/{id}/data.
  2. Filesystem cleanup of data/{team_id}/ and exact temp_repos/{team_id} directories without touching similarly named teams.
  3. Accurate error reporting when filesystem cleanup fails (no silent success).
  4. Preservation of User and AuditLog rows, plus TEAM_DATA_DELETED audit record.
  5. Database transaction commit before filesystem cleanup and rollback safety on DB failure (503).
  6. 401 (unauthenticated), 403 (unauthorized), 404 (missing/repeated deletion), and 503 (DB unavailable).
  7. Eviction of in-memory caches (consent, jobs, identities, notes, surveys, reports).
  8. Path traversal protection via validate_safe_team_id.
"""

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.core.security import create_access_token
from app.db.session import get_db
from app.main import app
from app.models.analysis import Alert, Evidence, Note, Score, Survey
from app.models.git_data import Commit, FileChange, Identity, Issue, PullRequest, Review
from app.models.operational import AuditLog, Job
from app.models.team import Team, TeamMember, User
from app.schemas.github import CommitAuthor, MinedCommit
from app.schemas.job import JobResponse
from app.services.audit_service import get_audit_service
from app.services.cleanup_service import TeamDataCleanupService, get_cleanup_service
from app.services.consent_service import get_consent_service
from app.services.identity_service import get_identity_service
from app.services.job_service import get_job_service
from app.services.note_service import get_note_service
from app.services.report_service import get_report_service
from app.services.survey_service import get_survey_service

TEST_DB_URL = settings.DATABASE_URL.rsplit("/", 1)[0] + "/fairshare_test_db"


@pytest.fixture(scope="module")
def isolated_test_engine():
    engine = create_engine(TEST_DB_URL, pool_pre_ping=True, future=True)
    yield engine
    engine.dispose()


@pytest.fixture
def deletion_ctx(isolated_test_engine, tmp_path):
    """Provide isolated fairshare_test_db session, temp filesystem dirs, and automatic cleanup."""
    SessionFactory = sessionmaker(autocommit=False, autoflush=False, bind=isolated_test_engine)
    data_dir = tmp_path / "data"
    temp_repos_dir = tmp_path / "temp_repos"
    data_dir.mkdir(parents=True, exist_ok=True)
    temp_repos_dir.mkdir(parents=True, exist_ok=True)

    cleanup_svc = TeamDataCleanupService(
        base_data_dir=str(data_dir),
        temp_repos_dir=str(temp_repos_dir),
    )

    def _override_get_db():
        db = SessionFactory()
        try:
            yield db
        finally:
            db.close()

    def _override_cleanup_svc():
        return cleanup_svc

    audit = get_audit_service()
    audit.clear()
    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_cleanup_service] = _override_cleanup_svc

    created_team_ids: List[str] = []
    created_user_ids: List[str] = []

    yield {
        "SessionFactory": SessionFactory,
        "client": TestClient(app),
        "data_dir": data_dir,
        "temp_repos_dir": temp_repos_dir,
        "cleanup_svc": cleanup_svc,
        "created_team_ids": created_team_ids,
        "created_user_ids": created_user_ids,
    }

    app.dependency_overrides.pop(get_db, None)
    app.dependency_overrides.pop(get_cleanup_service, None)
    audit.clear()

    db = SessionFactory()
    try:
        if created_team_ids:
            db.query(Team).filter(Team.id.in_(created_team_ids)).delete(synchronize_session=False)
        if created_user_ids:
            db.query(AuditLog).filter(AuditLog.actor_id.in_(created_user_ids)).delete(synchronize_session=False)
            db.query(User).filter(User.id.in_(created_user_ids)).delete(synchronize_session=False)
        db.commit()
    finally:
        db.close()


def _headers(user_id: str, role: str, login: str, team_ids=None, managed_team_ids=None) -> dict:
    token = create_access_token(
        subject=user_id,
        role=role,
        github_login=login,
        team_ids=team_ids or [],
        managed_team_ids=managed_team_ids or [],
    )
    return {"Authorization": f"Bearer {token}"}


def test_delete_team_cascades_all_13_tables_and_preserves_users_and_audit(deletion_ctx):
    """DELETE /teams/{id}/data cascades across all 13 child tables and preserves User & AuditLog."""
    SessionFactory = deletion_ctx["SessionFactory"]
    client = deletion_ctx["client"]
    data_dir = deletion_ctx["data_dir"]
    temp_repos_dir = deletion_ctx["temp_repos_dir"]

    team_id = f"t_del_full_{uuid.uuid4().hex[:8]}"
    u1_id = f"u_del_1_{uuid.uuid4().hex[:8]}"
    u2_id = f"u_del_2_{uuid.uuid4().hex[:8]}"
    inst_id = f"u_del_inst_{uuid.uuid4().hex[:8]}"
    deletion_ctx["created_team_ids"].append(team_id)
    deletion_ctx["created_user_ids"].extend([u1_id, u2_id, inst_id])

    now = datetime.now(timezone.utc)
    db = SessionFactory()
    try:
        db.add_all(
            [
                User(id=u1_id, github_login=f"gh_{u1_id}", role="student"),
                User(id=u2_id, github_login=f"gh_{u2_id}", role="student"),
                User(id=inst_id, github_login=f"gh_{inst_id}", role="instructor"),
            ]
        )
        db.flush()

        team = Team(
            id=team_id,
            name="Full Cascade Team",
            course="CS 499",
            repo_url="https://github.com/fairshare/cascade-all",
            created_by=inst_id,
        )
        db.add(team)
        db.flush()

        m1 = TeamMember(id=f"tm1_{uuid.uuid4().hex[:8]}", team_id=team_id, user_id=u1_id, consent_at=now)
        m2 = TeamMember(id=f"tm2_{uuid.uuid4().hex[:8]}", team_id=team_id, user_id=u2_id, consent_at=now)
        db.add_all([m1, m2])
        db.flush()

        ident = Identity(
            id=str(uuid.uuid4()),
            team_id=team_id,
            git_name="Student One",
            git_email="s1@example.com",
            member_id=m1.id,
        )
        db.add(ident)
        db.flush()

        commit = Commit(
            id=str(uuid.uuid4()),
            team_id=team_id,
            sha=f"sha_{uuid.uuid4().hex[:8]}",
            identity_id=ident.id,
            committed_at=now,
            message="feat: core work",
            additions=20,
            deletions=3,
        )
        db.add(commit)
        db.flush()

        fc = FileChange(
            id=str(uuid.uuid4()),
            commit_id=commit.id,
            path="app/core.py",
            language="python",
            additions=20,
            deletions=3,
        )
        pr = PullRequest(
            id=str(uuid.uuid4()),
            team_id=team_id,
            number=1,
            author_member_id=m1.id,
            opened_at=now,
            state="merged",
        )
        db.add_all([fc, pr])
        db.flush()

        review = Review(
            id=str(uuid.uuid4()),
            pull_request_id=pr.id,
            reviewer_member_id=m2.id,
            submitted_at=now,
            state="APPROVED",
            comment_count=2,
        )
        issue = Issue(
            id=str(uuid.uuid4()),
            team_id=team_id,
            number=10,
            author_member_id=m1.id,
            labels={"type": "bug"},
            opened_at=now,
        )
        score = Score(
            id=str(uuid.uuid4()),
            team_id=team_id,
            member_id=m1.id,
            week=1,
            model_version="lite-0.1",
            share=0.6,
            facets={"code": 0.6},
            flags=[],
        )
        db.add_all([review, issue, score])
        db.flush()

        evidence = Evidence(
            id=str(uuid.uuid4()),
            score_id=score.id,
            commit_sha=commit.sha,
            reason="Substantive core change",
            rank=1,
        )
        alert = Alert(id=str(uuid.uuid4()), team_id=team_id, week=1, label="balanced", gini=0.1)
        note = Note(
            id=str(uuid.uuid4()),
            team_id=team_id,
            author_id=inst_id,
            member_id=m1.id,
            kind="instructor_note",
            body="Good progress",
        )
        survey = Survey(
            id=str(uuid.uuid4()),
            team_id=team_id,
            rater_member_id=m1.id,
            ratee_member_id=m2.id,
            percent=100.0,
        )
        job = Job(
            id=str(uuid.uuid4()),
            team_id=team_id,
            kind="sync",
            status="completed",
            progress=100,
        )
        audit_row = AuditLog(
            id=str(uuid.uuid4()),
            actor_id=inst_id,
            action="TEAM_CREATED",
            target=f"team:{team_id}",
        )
        db.add_all([evidence, alert, note, survey, job, audit_row])
        db.commit()

        saved_commit_id = commit.id
        saved_pr_id = pr.id
        saved_score_id = score.id
        saved_audit_id = audit_row.id
    finally:
        db.close()

    # Populate filesystem directories for this team + a similarly named team
    for sub in ["raw", "features", "graphs", "analysis"]:
        subdir = data_dir / team_id / sub
        subdir.mkdir(parents=True, exist_ok=True)
        (subdir / "artifact.dat").write_text("secret")

    sibling_data = data_dir / f"{team_id}0" / "raw"
    sibling_data.mkdir(parents=True, exist_ok=True)
    (sibling_data / "keep.json").write_text("{}")

    exact_temp = temp_repos_dir / team_id
    exact_temp.mkdir(parents=True, exist_ok=True)
    (exact_temp / "HEAD").write_text("ref")

    sibling_temp = temp_repos_dir / f"{team_id}0"
    sibling_temp.mkdir(parents=True, exist_ok=True)
    (sibling_temp / "HEAD").write_text("keep")

    # Execute DELETE as authorized instructor owner (no wildcard needed)
    inst_headers = _headers(inst_id, "instructor", f"gh_{inst_id}")
    resp = client.delete(f"/api/v1/teams/{team_id}/data", headers=inst_headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["team_id"] == team_id
    assert body["status"] == "completed"
    assert body["database_status"] == "cascaded_database_deletion_executed"
    assert body["filesystem_cleaned"] is True
    assert body["audit_log_id"]

    # Verify all 13 child/grandchild tables & Team row are deleted in a fresh session
    verify_db = SessionFactory()
    try:
        assert verify_db.get(Team, team_id) is None
        assert verify_db.query(TeamMember).filter_by(team_id=team_id).count() == 0
        assert verify_db.query(Identity).filter_by(team_id=team_id).count() == 0
        assert verify_db.query(Commit).filter_by(team_id=team_id).count() == 0
        assert verify_db.query(FileChange).filter_by(commit_id=saved_commit_id).count() == 0
        assert verify_db.query(PullRequest).filter_by(team_id=team_id).count() == 0
        assert verify_db.query(Review).filter_by(pull_request_id=saved_pr_id).count() == 0
        assert verify_db.query(Issue).filter_by(team_id=team_id).count() == 0
        assert verify_db.query(Score).filter_by(team_id=team_id).count() == 0
        assert verify_db.query(Evidence).filter_by(score_id=saved_score_id).count() == 0
        assert verify_db.query(Alert).filter_by(team_id=team_id).count() == 0
        assert verify_db.query(Note).filter_by(team_id=team_id).count() == 0
        assert verify_db.query(Survey).filter_by(team_id=team_id).count() == 0
        assert verify_db.query(Job).filter_by(team_id=team_id).count() == 0

        # Users and persisted AuditLog rows MUST remain intact (including TEAM_DATA_DELETED)
        assert verify_db.get(User, u1_id) is not None
        assert verify_db.get(User, u2_id) is not None
        assert verify_db.get(User, inst_id) is not None
        assert verify_db.get(AuditLog, saved_audit_id) is not None
        persisted_del_audit = verify_db.get(AuditLog, body["audit_log_id"])
        assert persisted_del_audit is not None
        assert persisted_del_audit.action == "TEAM_DATA_DELETED"
        assert persisted_del_audit.actor_id == inst_id
        assert persisted_del_audit.target == f"team:{team_id}"
    finally:
        verify_db.close()

    # Verify team files deleted while similarly named team files were NOT touched
    assert not (data_dir / team_id).exists()
    assert not exact_temp.exists()
    assert (sibling_data / "keep.json").exists()
    assert (sibling_temp / "HEAD").exists()

    # Verify audit event TEAM_DATA_DELETED recorded
    logs = get_audit_service().get_logs_for_target(f"team:{team_id}")
    assert any(log.action == "TEAM_DATA_DELETED" for log in logs)


def test_in_memory_caches_cleared_on_team_deletion(deletion_ctx):
    """Deletion clears consent, jobs, identities, notes, surveys, and reports in-memory caches."""
    SessionFactory = deletion_ctx["SessionFactory"]
    client = deletion_ctx["client"]

    team_id = f"t_cache_{uuid.uuid4().hex[:8]}"
    user_id = f"u_cache_{uuid.uuid4().hex[:8]}"
    deletion_ctx["created_team_ids"].append(team_id)
    deletion_ctx["created_user_ids"].append(user_id)

    db = SessionFactory()
    try:
        db.add(User(id=user_id, github_login=f"gh_{user_id}", role="student"))
        db.add(Team(id=team_id, name="Cache Team", course="CS 401", repo_url="https://github.com/fairshare/cache"))
        db.flush()
        member = TeamMember(id=str(uuid.uuid4()), team_id=team_id, user_id=user_id)
        db.add(member)
        db.commit()

        # Populate all in-memory service caches for team_id using isolated test DB
        consent_svc = get_consent_service()
        consent_svc.register_team_member(team_id, user_id)
        consent_svc.record_member_consent(team_id, user_id, True, db=db)

        job_svc = get_job_service()
        cached_job_id = f"job_cache_{uuid.uuid4().hex[:8]}"
        job_svc._jobs[cached_job_id] = JobResponse(
            id=cached_job_id,
            team_id=team_id,
            kind="sync",
            status="completed",
            progress=1.0,
        )

        id_svc = get_identity_service()
        id_svc.register_team_member(team_id, member.id, github_login="gh_user", email="u@example.com")
        id_svc.auto_match_from_commits(
            team_id,
            [
                MinedCommit(
                    sha="abc1234",
                    author=CommitAuthor(name="U", email="u@example.com"),
                    authored_at=datetime.now(timezone.utc),
                    message="init",
                    files_changed=[],
                )
            ],
            db=db,
        )
    finally:
        db.close()

    note_svc = get_note_service()
    note_svc.register_in_memory_team(team_id, [user_id])
    note_svc._in_memory_notes[team_id] = []

    survey_svc = get_survey_service()
    survey_svc.register_in_memory_team(team_id, [user_id])
    survey_svc._in_memory_surveys[team_id] = []

    report_svc = get_report_service()
    report_svc.register_in_memory_team(team_id)

    headers = _headers(user_id, "student", f"gh_{user_id}", team_ids=[team_id])
    resp = client.delete(f"/api/v1/teams/{team_id}/data", headers=headers)
    assert resp.status_code == 200

    assert consent_svc.is_team_consented(team_id) is False
    assert cached_job_id not in job_svc._jobs
    assert team_id not in id_svc._mappings
    assert team_id not in id_svc._rosters
    assert team_id not in note_svc._in_memory_notes
    assert team_id not in note_svc._known_teams
    assert team_id not in survey_svc._in_memory_surveys
    assert team_id not in survey_svc._known_teams
    assert team_id not in report_svc._known_teams


def test_delete_missing_team_and_repeated_deletion_return_404(deletion_ctx):
    """Missing teams return 404; repeated DELETE after deletion returns 404 (or 403 if DB-only member)."""
    SessionFactory = deletion_ctx["SessionFactory"]
    client = deletion_ctx["client"]

    missing_id = f"t_missing_{uuid.uuid4().hex[:8]}"
    inst_id = f"u_rep_inst_{uuid.uuid4().hex[:8]}"
    team_id = f"t_rep_{uuid.uuid4().hex[:8]}"
    stu_id = f"u_rep_stu_{uuid.uuid4().hex[:8]}"
    deletion_ctx["created_team_ids"].append(team_id)
    deletion_ctx["created_user_ids"].extend([inst_id, stu_id])

    inst_headers = _headers(
        inst_id,
        "instructor",
        f"gh_{inst_id}",
        managed_team_ids=[missing_id, team_id],
    )
    assert client.delete(f"/api/v1/teams/{missing_id}/data", headers=inst_headers).status_code == 404

    db = SessionFactory()
    try:
        db.add_all(
            [
                User(id=inst_id, github_login=f"gh_{inst_id}", role="instructor"),
                User(id=stu_id, github_login=f"gh_{stu_id}", role="student"),
                Team(id=team_id, name="Repeat Del", course="CS 401", repo_url="", created_by=inst_id),
            ]
        )
        db.flush()
        db.add(TeamMember(id=str(uuid.uuid4()), team_id=team_id, user_id=stu_id))
        db.commit()
    finally:
        db.close()

    # First delete succeeds
    assert client.delete(f"/api/v1/teams/{team_id}/data", headers=inst_headers).status_code == 200
    # Repeated delete returns 404 when authorized via managed_team_ids
    assert client.delete(f"/api/v1/teams/{team_id}/data", headers=inst_headers).status_code == 404
    # Student without team_id in JWT loses DB TeamMember access after deletion -> 403
    stu_headers = _headers(stu_id, "student", f"gh_{stu_id}")
    assert client.delete(f"/api/v1/teams/{team_id}/data", headers=stu_headers).status_code == 403


def test_delete_auth_and_role_restrictions(deletion_ctx):
    """401 when unauthenticated; 403 for non-member student or unassigned instructor."""
    SessionFactory = deletion_ctx["SessionFactory"]
    client = deletion_ctx["client"]

    team_id = f"t_auth_{uuid.uuid4().hex[:8]}"
    owner_id = f"u_own_{uuid.uuid4().hex[:8]}"
    other_stu = f"u_oth_{uuid.uuid4().hex[:8]}"
    other_inst = f"u_oinst_{uuid.uuid4().hex[:8]}"
    deletion_ctx["created_team_ids"].append(team_id)
    deletion_ctx["created_user_ids"].extend([owner_id, other_stu, other_inst])

    db = SessionFactory()
    try:
        db.add_all(
            [
                User(id=owner_id, github_login=f"gh_{owner_id}", role="student"),
                Team(id=team_id, name="Protected Team", course="CS 401", repo_url=""),
            ]
        )
        db.flush()
        db.add(TeamMember(id=str(uuid.uuid4()), team_id=team_id, user_id=owner_id))
        db.commit()
    finally:
        db.close()

    assert client.delete(f"/api/v1/teams/{team_id}/data").status_code == 401
    assert client.delete(
        f"/api/v1/teams/{team_id}/data",
        headers=_headers(other_stu, "student", f"gh_{other_stu}"),
    ).status_code == 403
    assert client.delete(
        f"/api/v1/teams/{team_id}/data",
        headers=_headers(other_inst, "instructor", f"gh_{other_inst}"),
    ).status_code == 403


def test_delete_db_failure_rolls_back_and_preserves_filesystem(deletion_ctx):
    """If DB commit fails (503), transaction rolls back and filesystem files remain untouched."""
    SessionFactory = deletion_ctx["SessionFactory"]
    client = deletion_ctx["client"]
    data_dir = deletion_ctx["data_dir"]

    team_id = f"t_rb_{uuid.uuid4().hex[:8]}"
    user_id = f"u_rb_{uuid.uuid4().hex[:8]}"
    deletion_ctx["created_team_ids"].append(team_id)
    deletion_ctx["created_user_ids"].append(user_id)

    db = SessionFactory()
    try:
        db.add(User(id=user_id, github_login=f"gh_{user_id}", role="student"))
        db.add(Team(id=team_id, name="Rollback Team", course="CS 401", repo_url=""))
        db.flush()
        db.add(TeamMember(id=str(uuid.uuid4()), team_id=team_id, user_id=user_id))
        db.commit()
    finally:
        db.close()

    team_file = data_dir / team_id / "raw" / "keep_on_error.json"
    team_file.parent.mkdir(parents=True, exist_ok=True)
    team_file.write_text("{\"preserve\": true}")

    rollback_called = {"count": 0}

    class _FailingCommitSession:
        def __init__(self, inner):
            self._inner = inner

        def query(self, *args, **kwargs):
            return self._inner.query(*args, **kwargs)

        def delete(self, obj):
            return self._inner.delete(obj)

        def commit(self):
            raise OperationalError("COMMIT", {}, Exception("simulated commit failure"))

        def rollback(self):
            rollback_called["count"] += 1
            self._inner.rollback()

        def close(self):
            self._inner.close()

    def _failing_db():
        s = SessionFactory()
        wrapped = _FailingCommitSession(s)
        try:
            yield wrapped
        finally:
            wrapped.close()

    app.dependency_overrides[get_db] = _failing_db
    headers = _headers(user_id, "student", f"gh_{user_id}", team_ids=[team_id])
    resp = client.delete(f"/api/v1/teams/{team_id}/data", headers=headers)
    assert resp.status_code == 503
    assert rollback_called["count"] >= 1
    assert team_file.exists()

    # Verify DB row still exists and no TEAM_DATA_DELETED audit row was persisted
    verify_db = SessionFactory()
    try:
        assert verify_db.get(Team, team_id) is not None
        assert (
            verify_db.query(AuditLog)
            .filter_by(target=f"team:{team_id}", action="TEAM_DATA_DELETED")
            .count()
            == 0
        )
    finally:
        verify_db.close()


def test_delete_database_unavailable_none_returns_503(deletion_ctx):
    """DELETE returns 503 when get_db yields None."""
    client = deletion_ctx["client"]

    def _none_db():
        yield None

    app.dependency_overrides[get_db] = _none_db
    headers = _headers("u_none", "student", "gh_none", team_ids=["t_none"])
    resp = client.delete("/api/v1/teams/t_none/data", headers=headers)
    assert resp.status_code == 503


def test_filesystem_cleanup_failure_is_reported_not_ignored(deletion_ctx):
    """If rmtree raises OSError after DB deletion, response reports filesystem_cleaned=False."""
    SessionFactory = deletion_ctx["SessionFactory"]
    client = deletion_ctx["client"]
    data_dir = deletion_ctx["data_dir"]

    team_id = f"t_fsfail_{uuid.uuid4().hex[:8]}"
    user_id = f"u_fsfail_{uuid.uuid4().hex[:8]}"
    deletion_ctx["created_team_ids"].append(team_id)
    deletion_ctx["created_user_ids"].append(user_id)

    db = SessionFactory()
    try:
        db.add(User(id=user_id, github_login=f"gh_{user_id}", role="student"))
        db.add(Team(id=team_id, name="FS Fail Team", course="CS 401", repo_url=""))
        db.flush()
        db.add(TeamMember(id=str(uuid.uuid4()), team_id=team_id, user_id=user_id))
        db.commit()
    finally:
        db.close()

    locked_dir = data_dir / team_id / "raw"
    locked_dir.mkdir(parents=True, exist_ok=True)
    (locked_dir / "locked.json").write_text("{}")

    headers = _headers(user_id, "student", f"gh_{user_id}", team_ids=[team_id])
    with patch("app.services.cleanup_service.shutil.rmtree", side_effect=OSError("Permission denied")):
        resp = client.delete(f"/api/v1/teams/{team_id}/data", headers=headers)

    assert resp.status_code == 200
    body = resp.json()
    assert body["database_status"] == "cascaded_database_deletion_executed"
    assert body["filesystem_cleaned"] is False
    assert body["status"] == "partially_completed"


def test_path_traversal_team_id_rejected(deletion_ctx):
    """Unsafe team_id with traversal characters is rejected with 400 and never deletes files."""
    client = deletion_ctx["client"]
    svc = deletion_ctx["cleanup_svc"]

    with pytest.raises(ValueError):
        svc.purge_team_filesystem("../etc")

    # Query-encoded traversal or unsafe ID passed to service/endpoint
    bad_headers = _headers("u_trav", "instructor", "gh_trav", managed_team_ids=["bad..team"])
    resp = client.delete("/api/v1/teams/bad..team/data", headers=bad_headers)
    assert resp.status_code == 400


def test_audit_persists_when_actor_has_no_existing_user_row(deletion_ctx):
    """Deleting a team by an actor without a pre-existing User row safely persists AuditLog."""
    SessionFactory = deletion_ctx["SessionFactory"]
    client = deletion_ctx["client"]

    team_id = f"t_no_actor_{uuid.uuid4().hex[:8]}"
    actor_id = f"u_no_row_{uuid.uuid4().hex[:8]}"
    deletion_ctx["created_team_ids"].append(team_id)
    deletion_ctx["created_user_ids"].append(actor_id)

    db = SessionFactory()
    try:
        db.add(Team(id=team_id, name="No Actor Row Team", course="CS 401", repo_url=""))
        db.commit()
        assert db.get(User, actor_id) is None
    finally:
        db.close()

    headers = _headers(actor_id, "instructor", f"gh_{actor_id}", managed_team_ids=[team_id])
    resp = client.delete(f"/api/v1/teams/{team_id}/data", headers=headers)
    assert resp.status_code == 200
    audit_id = resp.json()["audit_log_id"]

    verify_db = SessionFactory()
    try:
        assert verify_db.get(Team, team_id) is None
        ensured_user = verify_db.get(User, actor_id)
        assert ensured_user is not None
        assert ensured_user.github_login == f"gh_{actor_id}"
        assert ensured_user.role == "instructor"
        audit_row = verify_db.get(AuditLog, audit_id)
        assert audit_row is not None
        assert audit_row.actor_id == actor_id
        assert audit_row.action == "TEAM_DATA_DELETED"
        assert audit_row.target == f"team:{team_id}"
    finally:
        verify_db.close()


def test_audit_does_not_overwrite_existing_user_login_or_role(deletion_ctx):
    """Existing User login and role are preserved without modification on audit persistence."""
    SessionFactory = deletion_ctx["SessionFactory"]
    client = deletion_ctx["client"]

    team_id = f"t_keep_usr_{uuid.uuid4().hex[:8]}"
    actor_id = f"u_keep_{uuid.uuid4().hex[:8]}"
    original_login = f"real_login_{uuid.uuid4().hex[:6]}"
    deletion_ctx["created_team_ids"].append(team_id)
    deletion_ctx["created_user_ids"].append(actor_id)

    db = SessionFactory()
    try:
        db.add(User(id=actor_id, github_login=original_login, role="student"))
        db.add(Team(id=team_id, name="Preserve User Team", course="CS 401", repo_url=""))
        db.commit()
    finally:
        db.close()

    headers = _headers(
        actor_id,
        "instructor",
        "different_token_login",
        managed_team_ids=[team_id],
    )
    resp = client.delete(f"/api/v1/teams/{team_id}/data", headers=headers)
    assert resp.status_code == 200

    verify_db = SessionFactory()
    try:
        preserved_user = verify_db.get(User, actor_id)
        assert preserved_user is not None
        assert preserved_user.github_login == original_login
        assert preserved_user.role == "student"
    finally:
        verify_db.close()


def test_audit_persistence_failure_does_not_undo_team_deletion(deletion_ctx):
    """If audit DB insert fails after team commit, audit rolls back and deletion still succeeds."""
    SessionFactory = deletion_ctx["SessionFactory"]
    client = deletion_ctx["client"]

    team_id = f"t_aud_fail_{uuid.uuid4().hex[:8]}"
    user_id = f"u_aud_fail_{uuid.uuid4().hex[:8]}"
    deletion_ctx["created_team_ids"].append(team_id)
    deletion_ctx["created_user_ids"].append(user_id)

    db = SessionFactory()
    try:
        db.add(User(id=user_id, github_login=f"gh_{user_id}", role="student"))
        db.add(Team(id=team_id, name="Audit Fail Team", course="CS 401", repo_url=""))
        db.flush()
        db.add(TeamMember(id=str(uuid.uuid4()), team_id=team_id, user_id=user_id))
        db.commit()
    finally:
        db.close()

    commit_calls = {"count": 0}
    rollback_calls = {"count": 0}

    class _AuditFailSession:
        def __init__(self, inner):
            self._inner = inner

        def query(self, *args, **kwargs):
            return self._inner.query(*args, **kwargs)

        def delete(self, obj):
            return self._inner.delete(obj)

        def add(self, obj):
            return self._inner.add(obj)

        def flush(self):
            return self._inner.flush()

        def commit(self):
            commit_calls["count"] += 1
            if commit_calls["count"] == 1:
                return self._inner.commit()
            raise OperationalError("INSERT audit_log", {}, Exception("audit DB error"))

        def rollback(self):
            rollback_calls["count"] += 1
            return self._inner.rollback()

        def close(self):
            return self._inner.close()

    def _audit_fail_db():
        s = SessionFactory()
        wrapped = _AuditFailSession(s)
        try:
            yield wrapped
        finally:
            wrapped.close()

    app.dependency_overrides[get_db] = _audit_fail_db
    headers = _headers(user_id, "student", f"gh_{user_id}", team_ids=[team_id])
    resp = client.delete(f"/api/v1/teams/{team_id}/data", headers=headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "completed"
    assert body["database_status"] == "cascaded_database_deletion_executed"
    assert rollback_calls["count"] == 1

    # Team remains deleted in PostgreSQL and in-memory audit record still exists
    verify_db = SessionFactory()
    try:
        assert verify_db.get(Team, team_id) is None
        assert verify_db.get(AuditLog, body["audit_log_id"]) is None
    finally:
        verify_db.close()

    logs = get_audit_service().get_logs_for_target(f"team:{team_id}")
    assert any(log.action == "TEAM_DATA_DELETED" for log in logs)
