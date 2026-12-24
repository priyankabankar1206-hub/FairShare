"""Dedicated test suite for FairShare Backend Task B5: Persistent Background Jobs & Identity Mapping.

Validates:
1. Job creation and PostgreSQL persistence.
2. Job progress normalization (float 0.0-1.0 to int 0-100 and back).
3. Job telemetry/details persistence (JSONB).
4. Restart recovery: interrupted 'in_progress' jobs transition to 'failed'.
5. Job retrieval across new service instances (survives restart).
6. Identity auto-matching persistence to PostgreSQL.
7. Identity manual mapping persistence, audit logging, and restart recovery.
8. Identity manual mapping idempotency (duplicate submission).
9. Identity manual mapping conflict detection (mapping to different member).
10. Member roster validation (reject unknown member).
11. Unmatched identities discovery and commit count calculation.
12. Bot exclusion from AIML scoring members.
13. Original database records preservation (1 initial job, 5 initial identities).
"""

import sys
import uuid
from pathlib import Path
from datetime import datetime, timezone
import pytest

backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.db.session import SessionLocal
from app.models.team import Team, TeamMember, User
from app.models.operational import Job
from app.models.git_data import Identity, Commit
from app.services.job_service import JobService, _normalize_progress_to_db, _normalize_progress_to_schema
from app.services.identity_service import IdentityMappingService
from app.services.audit_service import get_audit_service
from app.schemas.github import MinedCommit, CommitAuthor


ORIGINAL_JOB_ID = "4c33ac85-c4d4-4405-95a1-37232816c494"
ORIGINAL_TEAM_ID = "23b667c7-173b-4a10-88bd-3cdd2fc00c92"


@pytest.fixture(scope="module")
def db_session():
    """Module-level session for persistence testing."""
    session = SessionLocal()
    yield session
    session.close()


@pytest.fixture
def test_b5_team(db_session):
    """Create a temporary test team and member for B5 persistence tests with guaranteed cleanup."""
    team_id = f"b5_team_{uuid.uuid4().hex[:8]}"
    user_id = f"b5_usr_{uuid.uuid4().hex[:8]}"
    member_id = f"b5_mem_{uuid.uuid4().hex[:8]}"

    user = User(
        id=user_id,
        github_login=f"b5_user_{uuid.uuid4().hex[:6]}",
        role="student",
    )
    team = Team(
        id=team_id,
        name="B5 Test Team",
        course="CS490",
        repo_url="https://github.com/fairshare/b5-test-repo",
    )
    db_session.add(user)
    db_session.add(team)
    db_session.flush()

    member = TeamMember(
        id=member_id,
        team_id=team_id,
        user_id=user_id,
        anonymised_id=f"anon_{uuid.uuid4().hex[:8]}",
    )
    db_session.add(member)
    db_session.commit()

    yield {
        "team_id": team_id,
        "user_id": user_id,
        "member_id": member_id,
        "github_login": user.github_login,
    }

    # Teardown
    try:
        db_session.query(Commit).filter(Commit.team_id == team_id).delete()
        db_session.query(Identity).filter(Identity.team_id == team_id).delete()
        db_session.query(Job).filter(Job.team_id == team_id).delete()
        db_session.query(TeamMember).filter(TeamMember.team_id == team_id).delete()
        db_session.query(Team).filter(Team.id == team_id).delete()
        db_session.query(User).filter(User.id == user_id).delete()
        db_session.commit()
    except Exception:
        db_session.rollback()


# ===========================================================================
# 1. Baseline Integrity Test
# ===========================================================================

def test_original_database_records_intact(db_session):
    """Verify that the initial 1 job and 5 identities remain completely intact."""
    job = db_session.query(Job).filter(Job.id == ORIGINAL_JOB_ID).first()
    assert job is not None, f"Original job {ORIGINAL_JOB_ID} must exist"
    assert job.team_id == ORIGINAL_TEAM_ID
    assert job.status == "completed"

    identities = db_session.query(Identity).filter(Identity.team_id == ORIGINAL_TEAM_ID).all()
    assert len(identities) == 5, f"Expected 5 original identities, found {len(identities)}"

    bot_identities = [i for i in identities if i.is_bot]
    assert len(bot_identities) == 1
    assert bot_identities[0].git_name == "dependabot[bot]"


# ===========================================================================
# 2. Job Progress Normalization Tests
# ===========================================================================

def test_job_progress_normalization():
    """Verify bidirectional normalization between schema float (0.0-1.0) and DB int (0-100)."""
    # Float to DB int
    assert _normalize_progress_to_db(0.0) == 0
    assert _normalize_progress_to_db(0.45) == 45
    assert _normalize_progress_to_db(0.999) == 100
    assert _normalize_progress_to_db(1.0) == 100
    assert _normalize_progress_to_db(50) == 50  # int input handled gracefully
    assert _normalize_progress_to_db(None) == 0

    # DB int to schema float
    assert _normalize_progress_to_schema(0) == 0.0
    assert _normalize_progress_to_schema(45) == 0.45
    assert _normalize_progress_to_schema(100) == 1.0
    assert _normalize_progress_to_schema(None) == 0.0


# ===========================================================================
# 3. Persistent Job Creation & Update
# ===========================================================================

def test_job_persistence_lifecycle(test_b5_team, db_session):
    """Create job, update progress and details, and verify direct DB persistence."""
    team_id = test_b5_team["team_id"]
    job_service = JobService(db=db_session)

    # 1. Create job
    created_job = job_service.create_job(team_id=team_id, kind="sync", db=db_session)
    job_id = created_job.id

    assert created_job.status == "pending"
    assert created_job.progress == 0.0

    # Check direct in DB
    db_job = db_session.query(Job).filter(Job.id == job_id).first()
    assert db_job is not None
    assert db_job.status == "pending"
    assert db_job.progress == 0

    # 2. Update job to in_progress with telemetry details
    updated_job = job_service.update_job(
        job_id=job_id,
        status="in_progress",
        progress=0.65,
        details={"step": "cloning_repo", "commits_mined": 42},
        db=db_session,
    )
    assert updated_job is not None
    assert updated_job.status == "in_progress"
    assert updated_job.progress == 0.65
    assert updated_job.details.get("commits_mined") == 42

    # Refresh and check direct in DB
    db_session.expire_all()
    db_job = db_session.query(Job).filter(Job.id == job_id).first()
    assert db_job.status == "in_progress"
    assert db_job.progress == 65
    assert db_job.details.get("step") == "cloning_repo"

    # 3. Complete job
    finished_job = job_service.update_job(
        job_id=job_id,
        status="completed",
        progress=1.0,
        details={"step": "completed", "commits_mined": 42},
        db=db_session,
    )
    assert finished_job.status == "completed"
    assert finished_job.progress == 1.0
    assert finished_job.finished_at is not None


# ===========================================================================
# 4. Job Restart Recovery
# ===========================================================================

def test_job_restart_recovery_interrupted_jobs(test_b5_team, db_session):
    """Simulate restart: an 'in_progress' job in DB must be transitioned to 'failed' on restart."""
    team_id = test_b5_team["team_id"]
    stalled_job_id = f"job_stalled_{uuid.uuid4().hex[:8]}"

    # Insert a stalled in_progress job directly into DB
    stalled_job = Job(
        id=stalled_job_id,
        team_id=team_id,
        kind="sync",
        status="in_progress",
        progress=50,
        started_at=datetime.now(timezone.utc),
        details={"step": "mining_commits"},
    )
    db_session.add(stalled_job)
    db_session.commit()

    # Instantiate a completely fresh JobService (simulating application reboot)
    fresh_service = JobService(db=db_session)

    # Verify that the fresh service detected and recovered the stalled job
    recovered_job = fresh_service.get_job(stalled_job_id, db=db_session)
    assert recovered_job is not None
    assert recovered_job.status == "failed"
    assert "interrupted" in recovered_job.error.lower()
    assert recovered_job.finished_at is not None

    # Check direct in DB
    db_session.expire_all()
    db_check = db_session.query(Job).filter(Job.id == stalled_job_id).first()
    assert db_check.status == "failed"
    assert "interrupted" in db_check.error.lower()


# ===========================================================================
# 5. Identity Auto-Matching Persistence
# ===========================================================================

def test_identity_auto_matching_persistence(test_b5_team, db_session):
    """Auto-matching from commits persists Identity rows to PostgreSQL."""
    team_id = test_b5_team["team_id"]
    member_id = test_b5_team["member_id"]

    svc = IdentityMappingService(db=db_session)
    svc.register_team_member(
        team_id=team_id,
        member_id=member_id,
        github_login="b5_alice",
        email="b5_alice@university.edu",
    )

    commits = [
        MinedCommit(
            sha=uuid.uuid4().hex[:12],
            message="Feature commit",
            author=CommitAuthor(
                name="B5 Alice",
                email="b5_alice@university.edu",
                date=None,
            ),
            files_changed=[],
            stats={"additions": 20, "deletions": 5, "total": 25},
        )
    ]

    matched_count = svc.auto_match_from_commits(team_id=team_id, commits=commits, db=db_session)
    assert matched_count == 1

    # Verify DB record exists
    db_session.expire_all()
    db_ident = (
        db_session.query(Identity)
        .filter(Identity.team_id == team_id, Identity.git_email == "b5_alice@university.edu")
        .first()
    )
    assert db_ident is not None
    assert db_ident.member_id == member_id
    assert db_ident.mapped_by == "system:auto_match"
    assert db_ident.is_manual is False

    # Simulate reboot: brand new service instance must load this mapping from DB
    rebooted_svc = IdentityMappingService(db=db_session)
    mappings = rebooted_svc.get_all_mappings(team_id=team_id, db=db_session)
    assert any(m.git_email == "b5_alice@university.edu" and m.member_id == member_id for m in mappings)


# ===========================================================================
# 6. Identity Manual Mapping, Audit Logging & Restart Recovery
# ===========================================================================

def test_identity_manual_mapping_and_audit(test_b5_team, db_session):
    """Instructor manual mapping persists to DB, logs audit, and survives restart."""
    team_id = test_b5_team["team_id"]
    member_id = test_b5_team["member_id"]

    svc = IdentityMappingService(db=db_session)
    audit_svc = get_audit_service()
    audit_svc.clear()

    record, is_new = svc.apply_manual_mapping(
        team_id=team_id,
        git_name="Manual Contributor",
        git_email="manual.contrib@external.com",
        member_id=member_id,
        actor_id="instructor_prof_x",
        is_bot=False,
        db=db_session,
    )
    assert is_new is True
    assert record.is_manual is True
    assert record.mapped_by == "instructor_prof_x"

    # Verify direct in DB
    db_session.expire_all()
    db_ident = (
        db_session.query(Identity)
        .filter(Identity.team_id == team_id, Identity.git_email == "manual.contrib@external.com")
        .first()
    )
    assert db_ident is not None
    assert db_ident.is_manual is True
    assert db_ident.mapped_by == "instructor_prof_x"

    # Verify audit log
    audit_entries = audit_svc.get_logs_for_target(f"team:{team_id}")
    assert any(
        e.action == "IDENTITY_MAPPED_MANUALLY" and e.actor_id == "instructor_prof_x"
        for e in audit_entries
    )

    # Verify restart recovery
    fresh_svc = IdentityMappingService(db=db_session)
    fresh_mappings = fresh_svc.get_all_mappings(team_id=team_id, db=db_session)
    assert any(
        m.git_email == "manual.contrib@external.com" and m.member_id == member_id and m.is_manual is True
        for m in fresh_mappings
    )


# ===========================================================================
# 7. Identity Mapping Idempotency & Conflict Handling
# ===========================================================================

def test_identity_mapping_idempotency_and_conflict(test_b5_team, db_session):
    """Submitting the identical mapping returns idempotent (is_new=False); conflicting mapping raises ValueError."""
    team_id = test_b5_team["team_id"]
    member1 = test_b5_team["member_id"]

    # Create a second member on the team
    user2_id = f"u2_{uuid.uuid4().hex[:8]}"
    user2 = User(id=user2_id, github_login=f"u2_{uuid.uuid4().hex[:6]}")
    db_session.add(user2)
    db_session.flush()
    member2 = TeamMember(
        id=f"m2_{uuid.uuid4().hex[:8]}",
        team_id=team_id,
        user_id=user2.id,
        anonymised_id=f"anon2_{uuid.uuid4().hex[:8]}",
    )
    db_session.add(member2)
    db_session.commit()

    try:
        svc = IdentityMappingService(db=db_session)

        # First mapping
        r1, is_new1 = svc.apply_manual_mapping(
            team_id=team_id,
            git_name="Dev Two",
            git_email="dev.two@example.com",
            member_id=member1,
            actor_id="instructor_prof_x",
            db=db_session,
        )
        assert is_new1 is True

        # Idempotent second submission (same target member)
        r2, is_new2 = svc.apply_manual_mapping(
            team_id=team_id,
            git_name="Dev Two",
            git_email="dev.two@example.com",
            member_id=member1,
            actor_id="instructor_prof_x",
            db=db_session,
        )
        assert is_new2 is False
        assert r1.id == r2.id

        # Conflict submission (different target member member2)
        with pytest.raises(ValueError) as excinfo:
            svc.apply_manual_mapping(
                team_id=team_id,
                git_name="Dev Two",
                git_email="dev.two@example.com",
                member_id=member2.id,
                actor_id="instructor_prof_x",
                db=db_session,
            )
        assert "conflict" in str(excinfo.value)
    finally:
        try:
            db_session.rollback()
            db_session.query(TeamMember).filter(TeamMember.user_id == user2_id).delete()
            db_session.query(User).filter(User.id == user2_id).delete()
            db_session.commit()
        except Exception:
            db_session.rollback()


# ===========================================================================
# 8. Unregistered Member Rejection
# ===========================================================================

def test_identity_mapping_rejects_unregistered_member(test_b5_team, db_session):
    """Mapping to a member not in team roster raises ValueError('member_not_in_team')."""
    team_id = test_b5_team["team_id"]
    svc = IdentityMappingService(db=db_session)

    with pytest.raises(ValueError) as excinfo:
        svc.apply_manual_mapping(
            team_id=team_id,
            git_name="Ghost Author",
            git_email="ghost@fake.com",
            member_id="non_existent_member_123",
            actor_id="instructor_prof_x",
            db=db_session,
        )
    assert "member_not_in_team" in str(excinfo.value)


# ===========================================================================
# 9. Bot Identity Exclusion from AIML Scoring
# ===========================================================================

def test_bot_identity_exclusion_from_aiml_members(test_b5_team, db_session):
    """Identities marked as is_bot=True are excluded from AIMLMemberInput scoring members."""
    team_id = test_b5_team["team_id"]
    member_id = test_b5_team["member_id"]

    svc = IdentityMappingService(db=db_session)

    # 1. Map real member
    svc.apply_manual_mapping(
        team_id=team_id,
        git_name="Real Member",
        git_email="real.member@uni.edu",
        member_id=member_id,
        actor_id="instructor_prof_x",
        is_bot=False,
        db=db_session,
    )

    # 2. Map bot identity
    svc.apply_manual_mapping(
        team_id=team_id,
        git_name="CI Bot",
        git_email="ci-bot@build.system",
        member_id=member_id,
        actor_id="instructor_prof_x",
        is_bot=True,
        db=db_session,
    )

    aiml_members = svc.get_team_aiml_members(team_id=team_id, db=db_session)
    assert len(aiml_members) == 1
    emails = aiml_members[0].emails
    assert "real.member@uni.edu" in emails
    assert "ci-bot@build.system" not in emails
