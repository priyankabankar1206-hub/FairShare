"""Tests for Task 9: Anonymized Research Export endpoint and privacy safeguards."""

import csv
import io
import json
import uuid
from datetime import date, datetime, timezone
from typing import Dict, Generator, List

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings
from app.core.security import create_access_token
from app.db.session import get_db
from app.main import app
from app.models.analysis import Alert, Evidence, ManualWorkLog, Note, Score, Survey
from app.models.team import Team, TeamMember, User
from app.services.audit_service import get_audit_service
from app.services.consent_service import get_consent_service
from app.services.research_export_service import ResearchExportService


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
    role: str = "instructor",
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
def research_env() -> Generator[Dict[str, str], None, None]:
    suffix = uuid.uuid4().hex[:8]
    inst_id = f"u_res_i_{suffix}"
    other_inst_id = f"u_res_oi_{suffix}"
    s1_id = f"u_res_s1_{suffix}"
    s2_id = f"u_res_s2_{suffix}"
    s3_id = f"u_res_s3_{suffix}"

    team_consented = f"t_res_ok_{suffix}"
    team_unconsented = f"t_res_nc_{suffix}"
    team_other_inst = f"t_res_oth_{suffix}"

    tm1_id = f"tm_res_1_{suffix}"
    tm2_id = f"tm_res_2_{suffix}"
    tm3_id = f"tm_res_3_{suffix}"
    tm_oth_id = f"tm_res_o_{suffix}"

    now = datetime.now(timezone.utc)
    db = TestSessionLocal()
    try:
        db.add_all([
            User(id=inst_id, github_login=f"secret_inst_login_{suffix}", role="instructor"),
            User(id=other_inst_id, github_login=f"secret_oinst_login_{suffix}", role="instructor"),
            User(id=s1_id, github_login=f"secret_alice_{suffix}", role="student"),
            User(id=s2_id, github_login=f"secret_bob_{suffix}", role="student"),
            User(id=s3_id, github_login=f"secret_carol_{suffix}", role="student"),
        ])
        db.flush()
        db.add_all([
            Team(
                id=team_consented,
                name=f"Secret Team Name {suffix}",
                course="CS499",
                repo_url=f"https://github.com/secret-org/secret-repo-{suffix}",
                created_by=inst_id,
            ),
            Team(
                id=team_unconsented,
                name=f"Unconsented Team {suffix}",
                course="CS499",
                repo_url=f"https://github.com/secret-org/unconsented-{suffix}",
                created_by=inst_id,
            ),
            Team(
                id=team_other_inst,
                name=f"Other Inst Team {suffix}",
                course="CS499",
                repo_url=f"https://github.com/secret-org/other-{suffix}",
                created_by=other_inst_id,
            ),
        ])
        db.flush()
        db.add_all([
            TeamMember(id=tm1_id, team_id=team_consented, user_id=s1_id, consent_at=now, anonymised_id=f"anon_1_{suffix}"),
            TeamMember(id=tm2_id, team_id=team_consented, user_id=s2_id, consent_at=now, anonymised_id=f"anon_2_{suffix}"),
            TeamMember(id=tm3_id, team_id=team_unconsented, user_id=s3_id, consent_at=None, anonymised_id=f"anon_3_{suffix}"),
            TeamMember(id=tm_oth_id, team_id=team_other_inst, user_id=s3_id, consent_at=now, anonymised_id=f"anon_o_{suffix}"),
        ])
        db.flush()

        score1_id = str(uuid.uuid4())
        db.add_all([
            Score(
                id=score1_id,
                team_id=team_consented,
                member_id=tm1_id,
                week=1,
                model_version="lite-0.1",
                share=0.6,
                facets={"code": 0.6, "review": 0.4, "testing": 0.5, "docs": 0.5, "coordination": 0.5},
                flags=["split_commits"],
            ),
            Alert(
                id=str(uuid.uuid4()),
                team_id=team_consented,
                week=1,
                label="balanced",
                gini=0.20,
            ),
            Evidence(
                id=str(uuid.uuid4()),
                score_id=score1_id,
                commit_sha="deadbeef1234567890",
                reason="Private evidence reason mentioning Alice",
                rank=1,
            ),
            Note(
                id=str(uuid.uuid4()),
                team_id=team_consented,
                author_id=inst_id,
                member_id=tm1_id,
                kind="instructor_note",
                body="Private instructor note mentioning Alice",
            ),
            Survey(
                id=str(uuid.uuid4()),
                team_id=team_consented,
                rater_member_id=tm1_id,
                ratee_member_id=tm2_id,
                percent=55.0,
            ),
            ManualWorkLog(
                id=str(uuid.uuid4()),
                team_id=team_consented,
                member_id=tm1_id,
                title="Secret WorkLog Title",
                category="documentation",
                description="Secret WorkLog Description",
                hours=3.5,
                work_date=date(2026, 12, 20),
                evidence_url="https://private.example.com/doc",
                status="approved",
                reviewed_by=inst_id,
                review_note="Private review note",
            ),
        ])
        db.commit()

        yield {
            "suffix": suffix,
            "inst_id": inst_id,
            "inst_login": f"secret_inst_login_{suffix}",
            "other_inst_id": other_inst_id,
            "other_inst_login": f"secret_oinst_login_{suffix}",
            "s1_id": s1_id,
            "s1_login": f"secret_alice_{suffix}",
            "s2_id": s2_id,
            "s2_login": f"secret_bob_{suffix}",
            "team_consented": team_consented,
            "team_unconsented": team_unconsented,
            "team_other_inst": team_other_inst,
            "anon_1": f"anon_1_{suffix}",
            "anon_2": f"anon_2_{suffix}",
            "anon_3": f"anon_3_{suffix}",
        }
    finally:
        db.rollback()
        try:
            db.query(Team).filter(
                Team.id.in_([team_consented, team_unconsented, team_other_inst])
            ).delete(synchronize_session=False)
            db.query(User).filter(
                User.id.in_([inst_id, other_inst_id, s1_id, s2_id, s3_id])
            ).delete(synchronize_session=False)
            db.commit()
        except Exception:
            db.rollback()
        finally:
            db.close()
        for tid in (team_consented, team_unconsented, team_other_inst):
            get_consent_service().delete_team_consent(tid)


@pytest.fixture()
def client() -> Generator[TestClient, None, None]:
    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as tc:
        yield tc
    app.dependency_overrides.clear()


def _assert_no_pii(raw_text: str, env: Dict[str, str]) -> None:
    forbidden = [
        env["s1_id"],
        env["s2_id"],
        env["inst_id"],
        env["s1_login"],
        env["s2_login"],
        env["inst_login"],
        f"Secret Team Name {env['suffix']}",
        f"secret-repo-{env['suffix']}",
        "deadbeef1234567890",
        "Private evidence reason",
        "Private instructor note",
        "Secret WorkLog Title",
        "Secret WorkLog Description",
        "https://private.example.com/doc",
        "Private review note",
    ]
    for item in forbidden:
        assert item not in raw_text, f"Prohibited PII leaked into research export: {item}"


def test_research_export_json_and_csv_and_pii_safeguards(
    client: TestClient, research_env: Dict[str, str]
) -> None:
    headers = _make_auth_headers(
        research_env["inst_id"],
        research_env["inst_login"],
        role="instructor",
        managed_team_ids=[research_env["team_consented"], research_env["team_unconsented"]],
    )

    # 1. JSON export
    r_json = client.get("/api/v1/research/export?format=json", headers=headers)
    assert r_json.status_code == 200
    assert r_json.headers["content-type"].startswith("application/json")
    assert "fairshare_research_export.json" in r_json.headers["content-disposition"]
    _assert_no_pii(r_json.text, research_env)

    data = json.loads(r_json.text)
    # Only team_consented is exported; unconsented and other instructor's teams are excluded
    assert data["team_count"] == 1
    team_entry = data["teams"][0]
    assert team_entry["course"] == "CS499"
    assert team_entry["team_pseudonym"] == ResearchExportService.pseudonymize_team_id(
        research_env["team_consented"]
    )
    assert research_env["anon_1"] in team_entry["member_anonymised_ids"]
    assert research_env["anon_3"] not in team_entry["member_anonymised_ids"]
    assert len(team_entry["scores"]) == 1
    assert len(team_entry["surveys"]) == 1
    assert team_entry["surveys"][0]["percent"] == pytest.approx(55.0)
    assert len(team_entry["work_logs"]) == 1
    assert team_entry["work_logs"][0]["category"] == "documentation"
    assert team_entry["work_logs"][0]["hours"] == pytest.approx(3.5)
    assert team_entry["work_logs"][0]["status"] == "approved"

    # 2. CSV export
    r_csv = client.get("/api/v1/research/export?format=csv", headers=headers)
    assert r_csv.status_code == 200
    assert r_csv.headers["content-type"].startswith("text/csv")
    assert "fairshare_research_export.csv" in r_csv.headers["content-disposition"]
    _assert_no_pii(r_csv.text, research_env)

    rows = list(csv.reader(io.StringIO(r_csv.text)))
    assert len(rows) == 4  # header + 1 score + 1 survey + 1 work_log
    assert {r[2] for r in rows[1:]} == {"score", "survey", "work_log"}

    # 3. Audit logging
    events = get_audit_service().get_logs_for_target("research:export")
    assert any(
        e.action == "RESEARCH_EXPORT_DOWNLOADED" and e.actor_id == research_env["inst_id"]
        for e in events
    )


def test_research_export_auth_consent_errors_and_empty_export(
    client: TestClient, research_env: Dict[str, str]
) -> None:
    inst_headers = _make_auth_headers(
        research_env["inst_id"],
        research_env["inst_login"],
        role="instructor",
        managed_team_ids=[research_env["team_consented"], research_env["team_unconsented"]],
    )
    other_inst_headers = _make_auth_headers(
        research_env["other_inst_id"],
        research_env["other_inst_login"],
        role="instructor",
        managed_team_ids=[research_env["team_other_inst"]],
    )
    student_headers = _make_auth_headers(
        research_env["s1_id"],
        research_env["s1_login"],
        role="student",
        team_ids=[research_env["team_consented"]],
    )

    # 401 unauthenticated, 403 student
    assert client.get("/api/v1/research/export").status_code == 401
    assert client.get("/api/v1/research/export", headers=student_headers).status_code == 403

    # 400 invalid format
    assert client.get("/api/v1/research/export?format=xml", headers=inst_headers).status_code == 400

    # 404 missing team_id
    assert client.get("/api/v1/research/export?team_id=t_missing_999", headers=inst_headers).status_code == 404

    # 403 explicit unconsented team
    assert (
        client.get(
            f"/api/v1/research/export?team_id={research_env['team_unconsented']}",
            headers=inst_headers,
        ).status_code
        == 403
    )

    # 403 cross-instructor access
    assert (
        client.get(
            f"/api/v1/research/export?team_id={research_env['team_consented']}",
            headers=other_inst_headers,
        ).status_code
        == 403
    )

    # Empty export for instructor with no consented teams
    no_team_inst_headers = _make_auth_headers("u_empty_inst", "empty_inst", role="instructor")
    r_empty = client.get("/api/v1/research/export?format=json", headers=no_team_inst_headers)
    assert r_empty.status_code == 200
    assert json.loads(r_empty.text)["team_count"] == 0

    # 503 database unavailable
    def _none_db() -> Generator[None, None, None]:
        yield None

    app.dependency_overrides[get_db] = _none_db
    try:
        assert client.get("/api/v1/research/export", headers=inst_headers).status_code == 503
    finally:
        app.dependency_overrides[get_db] = _override_get_db


def test_team_pseudonym_stability_and_separation() -> None:
    p1 = ResearchExportService.pseudonymize_team_id("t_alpha")
    p1_again = ResearchExportService.pseudonymize_team_id("t_alpha")
    p2 = ResearchExportService.pseudonymize_team_id("t_beta")
    assert p1 == p1_again
    assert p1 != p2
    assert p1.startswith("team_")
