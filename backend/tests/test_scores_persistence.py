"""Tests for Task 4: ScoreService PostgreSQL persistence and scores/evidence/alerts endpoints."""

import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Generator, List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings
from app.core.security import create_access_token
from app.db.session import get_db
from app.main import app
from app.models.analysis import Alert, Evidence, Score
from app.models.team import Team, TeamMember, User
from app.schemas.aiml_contract import (
    AIMLAnalysisResponse,
    AIMLMemberInput,
    EvidenceItem,
    FacetScores,
    ImbalanceAssessment,
    MemberScoreReport,
)
from app.services.consent_service import get_consent_service
from app.services.score_service import (
    ScoreMemberResolutionError,
    ScoreService,
)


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


def _build_analysis_response(
    team_id: str,
    member_id: str,
    member_id_2: str | None = None,
    share_1: float = 0.6,
    gini: float = 0.25,
    label: str = "balanced",
    model_version: str = "fairshare-v1.0",
    as_of: str = "2026-12-20",
) -> AIMLAnalysisResponse:
    if member_id_2 is None:
        share_1 = 1.0
    members = [
        MemberScoreReport(
            member_id=member_id,
            share=share_1,
            facets=FacetScores(
                code=0.65,
                review=0.55,
                testing=0.70,
                docs=0.50,
                coordination=0.60,
            ),
            flags=[],
            evidence=[
                EvidenceItem(commit="aaa1111", reason="Primary feature architecture commit"),
                EvidenceItem(commit="bbb2222", reason="Comprehensive test suite addition"),
                EvidenceItem(commit="ccc3333", reason="Code review and refactoring"),
            ],
        )
    ]
    if member_id_2 is not None:
        members.append(
            MemberScoreReport(
                member_id=member_id_2,
                share=round(1.0 - share_1, 4),
                facets=FacetScores(
                    code=0.35,
                    review=0.45,
                    testing=0.30,
                    docs=0.50,
                    coordination=0.40,
                ),
                flags=["split_commits"],
                evidence=[
                    EvidenceItem(commit="ddd4444", reason="API endpoint integration"),
                ],
            )
        )
    return AIMLAnalysisResponse(
        team_id=team_id,
        model_version=model_version,
        as_of=as_of,
        members=members,
        imbalance=ImbalanceAssessment(gini=gini, label=label),
        warnings=[],
    )


@pytest.fixture()
def seeded_team() -> Generator[Dict[str, str], None, None]:
    suffix = uuid.uuid4().hex[:8]
    team_id = f"t_t4_{suffix}"
    other_team_id = f"t_t4_other_{suffix}"
    instructor_id = f"u_t4_inst_{suffix}"
    user1_id = f"u_t4_1_{suffix}"
    user2_id = f"u_t4_2_{suffix}"
    outsider_id = f"u_t4_out_{suffix}"
    tm1_id = f"tm_t4_1_{suffix}"
    tm2_id = f"tm_t4_2_{suffix}"
    tm_out_id = f"tm_t4_out_{suffix}"
    now = datetime.now(timezone.utc)

    db = TestSessionLocal()
    try:
        db.add_all([
            User(id=instructor_id, github_login=f"inst_{suffix}", role="instructor"),
            User(id=user1_id, github_login=f"alice_{suffix}", role="student"),
            User(id=user2_id, github_login=f"bob_{suffix}", role="student"),
            User(id=outsider_id, github_login=f"outsider_{suffix}", role="student"),
        ])
        db.flush()

        db.add_all([
            Team(
                id=team_id,
                name=f"Task4 Team {suffix}",
                course="CS401",
                repo_url=f"https://github.com/org/t4-{suffix}",
                created_by=instructor_id,
            ),
            Team(
                id=other_team_id,
                name=f"Other Team {suffix}",
                course="CS401",
                repo_url=f"https://github.com/org/t4-other-{suffix}",
                created_by=instructor_id,
            ),
        ])
        db.flush()

        db.add_all([
            TeamMember(id=tm1_id, team_id=team_id, user_id=user1_id, consent_at=now),
            TeamMember(id=tm2_id, team_id=team_id, user_id=user2_id, consent_at=now),
            TeamMember(id=tm_out_id, team_id=other_team_id, user_id=outsider_id, consent_at=now),
        ])
        db.commit()

        yield {
            "team_id": team_id,
            "other_team_id": other_team_id,
            "instructor_id": instructor_id,
            "instructor_login": f"inst_{suffix}",
            "user1_id": user1_id,
            "user1_login": f"alice_{suffix}",
            "user2_id": user2_id,
            "user2_login": f"bob_{suffix}",
            "outsider_id": outsider_id,
            "outsider_login": f"outsider_{suffix}",
            "tm1_id": tm1_id,
            "tm2_id": tm2_id,
        }
    finally:
        db.rollback()
        try:
            db.query(Team).filter(Team.id.in_([team_id, other_team_id])).delete(synchronize_session=False)
            db.query(User).filter(
                User.id.in_([instructor_id, user1_id, user2_id, outsider_id])
            ).delete(synchronize_session=False)
            db.commit()
        except Exception:
            db.rollback()
        finally:
            db.close()

        # Remove any local cache files created for test teams
        cache_dir = Path("data") / team_id
        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)
        get_consent_service().delete_team_consent(team_id)
        get_consent_service().delete_team_consent(other_team_id)


@pytest.fixture()
def client() -> Generator[TestClient, None, None]:
    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as tc:
        yield tc
    app.dependency_overrides.clear()


def test_save_and_retrieve_scores_evidence_alerts_across_sessions(seeded_team: Dict[str, str]) -> None:
    service = ScoreService()
    analysis = _build_analysis_response(
        team_id=seeded_team["team_id"],
        member_id=seeded_team["tm1_id"],
        member_id_2=seeded_team["tm2_id"],
        share_1=0.65,
        gini=0.31,
        label="watch",
    )

    db1 = TestSessionLocal()
    try:
        service.save_analysis_results(analysis, db=db1, week=1)
    finally:
        db1.close()

    # Fresh DB session confirms true PostgreSQL persistence
    db2 = TestSessionLocal()
    try:
        fetched = service.get_team_scores(seeded_team["team_id"], db=db2, week=1)
        assert fetched is not None
        assert fetched.team_id == seeded_team["team_id"]
        assert fetched.model_version == "fairshare-v1.0"
        assert fetched.as_of == "2026-12-20"
        assert len(fetched.members) == 2
        by_id = {m.member_id: m for m in fetched.members}
        assert by_id[seeded_team["tm1_id"]].share == pytest.approx(0.65)
        assert by_id[seeded_team["tm2_id"]].flags == ["split_commits"]
        assert fetched.imbalance.gini == pytest.approx(0.31)
        assert fetched.imbalance.label == "watch"

        # Evidence rank ordering preserved (aaa1111, bbb2222, ccc3333)
        ev = service.get_member_evidence(
            seeded_team["team_id"], seeded_team["tm1_id"], db=db2, week=1
        )
        assert [item.commit for item in ev] == ["aaa1111", "bbb2222", "ccc3333"]

        # Alert persisted
        alert = service.get_team_alerts(seeded_team["team_id"], db=db2, week=1)
        assert alert.gini == pytest.approx(0.31)
        assert alert.label == "watch"
    finally:
        db2.close()


def test_week_specific_retrieval_and_idempotent_upsert(seeded_team: Dict[str, str]) -> None:
    service = ScoreService()
    week1 = _build_analysis_response(
        team_id=seeded_team["team_id"],
        member_id=seeded_team["tm1_id"],
        member_id_2=seeded_team["tm2_id"],
        share_1=0.55,
        gini=0.15,
        label="balanced",
    )
    week2 = _build_analysis_response(
        team_id=seeded_team["team_id"],
        member_id=seeded_team["tm1_id"],
        member_id_2=seeded_team["tm2_id"],
        share_1=0.80,
        gini=0.45,
        label="at risk",
    )
    week1_rerun = AIMLAnalysisResponse(
        team_id=seeded_team["team_id"],
        model_version="fairshare-v1.0",
        as_of="2026-12-20",
        members=[
            MemberScoreReport(
                member_id=seeded_team["tm1_id"],
                share=0.60,
                facets=FacetScores(code=0.6, review=0.6, testing=0.6, docs=0.6, coordination=0.6),
                flags=["whitespace_only"],
                evidence=[EvidenceItem(commit="zzz9999", reason="Updated top commit")],
            ),
            MemberScoreReport(
                member_id=seeded_team["tm2_id"],
                share=0.40,
                facets=FacetScores(code=0.4, review=0.4, testing=0.4, docs=0.4, coordination=0.4),
                flags=["generated_files"],
                evidence=[EvidenceItem(commit="yyy8888", reason="Updated second commit")],
            ),
        ],
        imbalance=ImbalanceAssessment(gini=0.20, label="balanced"),
        warnings=[],
    )

    db = TestSessionLocal()
    try:
        service.save_analysis_results(week1, db=db, week=1)
        service.save_analysis_results(week2, db=db, week=2)
        service.save_analysis_results(week1_rerun, db=db, week=1)

        # Latest week (week=None) returns week 2
        latest = service.get_team_scores(seeded_team["team_id"], db=db, week=None)
        assert latest is not None
        assert latest.imbalance.label == "at risk"
        latest_by_id = {m.member_id: m for m in latest.members}
        assert latest_by_id[seeded_team["tm1_id"]].share == pytest.approx(0.80)

        # Week 1 reflects rerun without duplicate rows
        w1 = service.get_team_scores(seeded_team["team_id"], db=db, week=1)
        assert w1 is not None
        w1_by_id = {m.member_id: m for m in w1.members}
        assert w1_by_id[seeded_team["tm1_id"]].share == pytest.approx(0.60)
        assert w1_by_id[seeded_team["tm1_id"]].flags == ["whitespace_only"]
        assert [e.commit for e in w1_by_id[seeded_team["tm1_id"]].evidence] == ["zzz9999"]
        assert w1.imbalance.gini == pytest.approx(0.20)

        score_rows = (
            db.query(Score)
            .filter(Score.team_id == seeded_team["team_id"], Score.week == 1)
            .all()
        )
        assert len(score_rows) == 2
        alert_rows = (
            db.query(Alert)
            .filter(Alert.team_id == seeded_team["team_id"], Alert.week == 1)
            .all()
        )
        assert len(alert_rows) == 1
        tm1_score = next(r for r in score_rows if r.member_id == seeded_team["tm1_id"])
        ev_rows = (
            db.query(Evidence)
            .filter(Evidence.score_id == tm1_score.id)
            .all()
        )
        assert len(ev_rows) == 1
    finally:
        db.close()


def test_unresolved_member_id_raises_and_rolls_back_atomically(seeded_team: Dict[str, str]) -> None:
    service = ScoreService()
    analysis = AIMLAnalysisResponse(
        team_id=seeded_team["team_id"],
        model_version="fairshare-v1.0",
        as_of="2026-12-20",
        members=[
            MemberScoreReport(
                member_id=seeded_team["tm1_id"],
                share=0.5,
                facets=FacetScores(code=0.5, review=0.5, testing=0.5, docs=0.5, coordination=0.5),
                flags=[],
                evidence=[EvidenceItem(commit="111aaaa", reason="Valid member commit")],
            ),
            MemberScoreReport(
                member_id="nonexistent_member_xyz",
                share=0.5,
                facets=FacetScores(code=0.5, review=0.5, testing=0.5, docs=0.5, coordination=0.5),
                flags=["duplicated_code"],
                evidence=[],
            ),
        ],
        imbalance=ImbalanceAssessment(gini=0.1, label="balanced"),
        warnings=[],
    )

    db = TestSessionLocal()
    try:
        with pytest.raises(ScoreMemberResolutionError):
            service.save_analysis_results(analysis, db=db, week=3)

        # Ensure zero partial writes for tm1_id or alerts in week 3
        assert (
            db.query(Score)
            .filter(Score.team_id == seeded_team["team_id"], Score.week == 3)
            .count()
            == 0
        )
        assert (
            db.query(Alert)
            .filter(Alert.team_id == seeded_team["team_id"], Alert.week == 3)
            .count()
            == 0
        )
    finally:
        db.close()


def test_http_evidence_and_alerts_endpoints_db_backed(
    client: TestClient, seeded_team: Dict[str, str]
) -> None:
    service = ScoreService()
    analysis = _build_analysis_response(
        team_id=seeded_team["team_id"],
        member_id=seeded_team["tm1_id"],
        member_id_2=seeded_team["tm2_id"],
        share_1=0.72,
        gini=0.42,
        label="at risk",
    )
    db = TestSessionLocal()
    try:
        service.save_analysis_results(analysis, db=db, week=4)
    finally:
        db.close()

    headers = _make_auth_headers(
        user_id=seeded_team["user1_id"],
        github_login=seeded_team["user1_login"],
        team_ids=[seeded_team["team_id"]],
    )

    ev_resp = client.get(
        f"/api/v1/teams/{seeded_team['team_id']}/members/{seeded_team['tm1_id']}/evidence",
        headers=headers,
    )
    assert ev_resp.status_code == 200
    ev_data = ev_resp.json()
    assert [e["commit"] for e in ev_data] == ["aaa1111", "bbb2222", "ccc3333"]

    # Also supports resolving by user_id
    ev_by_user = client.get(
        f"/api/v1/teams/{seeded_team['team_id']}/members/{seeded_team['user1_id']}/evidence",
        headers=headers,
    )
    assert ev_by_user.status_code == 200
    assert [e["commit"] for e in ev_by_user.json()] == ["aaa1111", "bbb2222", "ccc3333"]

    alert_resp = client.get(
        f"/api/v1/teams/{seeded_team['team_id']}/alerts",
        headers=headers,
    )
    assert alert_resp.status_code == 200
    assert alert_resp.json() == {"gini": pytest.approx(0.42), "label": "at risk"}


def test_http_scores_persists_aiml_and_serves_from_db(
    client: TestClient, seeded_team: Dict[str, str]
) -> None:
    headers = _make_auth_headers(
        user_id=seeded_team["user1_id"],
        github_login=seeded_team["user1_login"],
        team_ids=[seeded_team["team_id"]],
    )
    mock_result = _build_analysis_response(
        team_id=seeded_team["team_id"],
        member_id=seeded_team["tm1_id"],
        member_id_2=seeded_team["tm2_id"],
        share_1=0.58,
        gini=0.19,
        label="balanced",
    )

    mock_identity = MagicMock()
    mock_identity.get_team_aiml_members.return_value = [
        AIMLMemberInput(member_id=seeded_team["tm1_id"], emails=["a@example.com"]),
        AIMLMemberInput(member_id=seeded_team["tm2_id"], emails=["b@example.com"]),
    ]
    mock_checkpoint = MagicMock()
    mock_checkpoint.repo_url = f"https://github.com/org/t4-{seeded_team['team_id']}"
    mock_orch = MagicMock()
    mock_orch.load_checkpoint.return_value = mock_checkpoint
    mock_gh = MagicMock()
    mock_gh.clone_repository_temporarily.return_value = "/tmp/fake_clone"
    mock_aiml = MagicMock()
    mock_aiml.mode = "in_process"
    mock_aiml.has_model_callable.return_value = True
    mock_aiml.analyze_repository = AsyncMock(return_value=mock_result)

    with (
        patch("app.api.v1.endpoints.scores.get_identity_service", return_value=mock_identity),
        patch("app.api.v1.endpoints.scores.get_ingestion_orchestrator", return_value=mock_orch),
        patch("app.api.v1.endpoints.scores.get_github_service", return_value=mock_gh),
        patch("app.api.v1.endpoints.scores.get_aiml_service", return_value=mock_aiml),
    ):
        resp1 = client.get(
            f"/api/v1/teams/{seeded_team['team_id']}/scores?week=5",
            headers=headers,
        )
    assert resp1.status_code == 200
    assert resp1.json()["imbalance"]["gini"] == pytest.approx(0.19)
    assert mock_aiml.analyze_repository.await_count == 1
    mock_gh.cleanup_temporary_clone.assert_called_once_with("/tmp/fake_clone")

    # Remove filesystem cache and ensure second request is served from PostgreSQL without AI/ML
    cache_file = Path("data") / seeded_team["team_id"] / "analysis" / "latest_scores.json"
    if cache_file.exists():
        cache_file.unlink()

    resp2 = client.get(
        f"/api/v1/teams/{seeded_team['team_id']}/scores?week=5",
        headers=headers,
    )
    assert resp2.status_code == 200
    assert resp2.json()["imbalance"]["gini"] == pytest.approx(0.19)
    assert len(resp2.json()["members"]) == 2


def test_http_404_401_403_and_unconsented(
    client: TestClient, seeded_team: Dict[str, str]
) -> None:
    team_id = seeded_team["team_id"]
    headers = _make_auth_headers(
        user_id=seeded_team["user1_id"],
        github_login=seeded_team["user1_login"],
        team_ids=[team_id],
    )
    outsider_headers = _make_auth_headers(
        user_id=seeded_team["outsider_id"],
        github_login=seeded_team["outsider_login"],
        team_ids=[seeded_team["other_team_id"]],
    )

    # 401 unauthenticated
    assert client.get(f"/api/v1/teams/{team_id}/members/{seeded_team['tm1_id']}/evidence").status_code == 401
    assert client.get(f"/api/v1/teams/{team_id}/alerts").status_code == 401

    # 403 unauthorized cross-team access
    assert client.get(
        f"/api/v1/teams/{team_id}/members/{seeded_team['tm1_id']}/evidence",
        headers=outsider_headers,
    ).status_code == 403
    assert client.get(f"/api/v1/teams/{team_id}/alerts", headers=outsider_headers).status_code == 403

    # 404 missing analysis when team exists but no scores saved yet
    assert client.get(
        f"/api/v1/teams/{team_id}/members/{seeded_team['tm1_id']}/evidence",
        headers=headers,
    ).status_code == 404
    assert client.get(f"/api/v1/teams/{team_id}/alerts", headers=headers).status_code == 404

    # 404 unknown member
    assert client.get(
        f"/api/v1/teams/{team_id}/members/tm_unknown_999/evidence",
        headers=headers,
    ).status_code == 404

    # Unknown team: HTTP consent guard blocks access with 403; service raises ScoreTeamNotFoundError
    inst_headers = _make_auth_headers(
        user_id=seeded_team["instructor_id"],
        github_login=seeded_team["instructor_login"],
        role="instructor",
        managed_team_ids=["t_missing_999"],
    )
    assert client.get("/api/v1/teams/t_missing_999/alerts", headers=inst_headers).status_code == 403
    from app.services.score_service import ScoreTeamNotFoundError

    db_missing = TestSessionLocal()
    try:
        with pytest.raises(ScoreTeamNotFoundError):
            ScoreService().get_team_alerts("t_missing_999", db=db_missing)
    finally:
        db_missing.close()

    # 403 unconsented (revoke consent on tm2 in DB)
    db = TestSessionLocal()
    try:
        tm2 = db.query(TeamMember).filter(TeamMember.id == seeded_team["tm2_id"]).first()
        assert tm2 is not None
        tm2.consent_at = None
        db.commit()
    finally:
        db.close()
    get_consent_service().delete_team_consent(team_id)

    assert client.get(
        f"/api/v1/teams/{team_id}/members/{seeded_team['tm1_id']}/evidence",
        headers=headers,
    ).status_code == 403
    assert client.get(f"/api/v1/teams/{team_id}/alerts", headers=headers).status_code == 403


def test_http_503_when_database_unavailable(
    client: TestClient, seeded_team: Dict[str, str]
) -> None:
    team_id = seeded_team["team_id"]
    headers = _make_auth_headers(
        user_id=seeded_team["user1_id"],
        github_login=seeded_team["user1_login"],
        team_ids=[team_id],
    )

    def _none_db() -> Generator[None, None, None]:
        yield None

    # Pre-seed consent in-memory so require_team_consent passes when DB is None
    consent = get_consent_service()
    consent.register_team_member(team_id, seeded_team["user1_id"])
    consent.register_team_member(team_id, seeded_team["user2_id"])
    consent.record_member_consent(team_id, seeded_team["user1_id"], True)
    consent.record_member_consent(team_id, seeded_team["user2_id"], True)

    app.dependency_overrides[get_db] = _none_db
    try:
        assert client.get(f"/api/v1/teams/{team_id}/scores", headers=headers).status_code == 503
        assert (
            client.get(
                f"/api/v1/teams/{team_id}/members/{seeded_team['tm1_id']}/evidence",
                headers=headers,
            ).status_code
            == 503
        )
        assert client.get(f"/api/v1/teams/{team_id}/alerts", headers=headers).status_code == 503
    finally:
        app.dependency_overrides[get_db] = _override_get_db

    # Also test SQLAlchemy OperationalError raised during query
    broken_db = MagicMock(spec=Session)
    broken_db.query.side_effect = OperationalError("stmt", {}, Exception("db down"))

    def _broken_db() -> Generator[Session, None, None]:
        yield broken_db

    app.dependency_overrides[get_db] = _broken_db
    try:
        assert client.get(f"/api/v1/teams/{team_id}/alerts", headers=headers).status_code == 503
    finally:
        app.dependency_overrides[get_db] = _override_get_db
