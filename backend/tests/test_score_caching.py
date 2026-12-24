"""Tests for Task 5: Score caching improvements (keys, atomic writes, TTL, invalidation)."""

import os
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Generator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings
from app.core.security import create_access_token
from app.db.session import get_db
from app.main import app
from app.models.team import Team, TeamMember, User
from app.schemas.aiml_contract import (
    AIMLAnalysisResponse,
    AIMLMemberInput,
    EvidenceItem,
    FacetScores,
    ImbalanceAssessment,
    MemberScoreReport,
)
from app.services.aiml.service import (
    get_analysis_cache_path,
    invalidate_cached_analysis,
    load_cached_analysis,
    save_cached_analysis,
    validate_safe_model_version,
)
from app.services.consent_service import get_consent_service
from app.services.score_service import ScoreService


def _make_response(
    team_id: str,
    model_version: str = "lite-0.1",
    gini: float = 0.20,
    label: str = "balanced",
    member_id: str = "m_1",
) -> AIMLAnalysisResponse:
    return AIMLAnalysisResponse(
        team_id=team_id,
        model_version=model_version,
        as_of="2026-12-20",
        members=[
            MemberScoreReport(
                member_id=member_id,
                share=1.0,
                facets=FacetScores(
                    code=1.0,
                    review=1.0,
                    testing=1.0,
                    docs=1.0,
                    coordination=1.0,
                ),
                flags=[],
                evidence=[EvidenceItem(commit="abc1234", reason="Core work")],
            )
        ],
        imbalance=ImbalanceAssessment(gini=gini, label=label),
        warnings=[],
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


def test_backward_compatible_latest_cache_lifecycle(tmp_path: Path) -> None:
    base = str(tmp_path)
    resp = _make_response("t_compat")
    saved_path = save_cached_analysis("t_compat", resp, base_data_dir=base)
    assert saved_path.name == "latest_scores.json"

    loaded = load_cached_analysis("t_compat", base_data_dir=base)
    assert loaded is not None
    assert loaded.team_id == "t_compat"
    assert loaded.model_version == "lite-0.1"

    assert invalidate_cached_analysis("t_compat", base_data_dir=base) is True
    assert load_cached_analysis("t_compat", base_data_dir=base) is None


def test_week_and_model_version_cache_isolation(tmp_path: Path) -> None:
    base = str(tmp_path)
    w1_v1 = _make_response("t_iso", model_version="lite-0.1", gini=0.10, label="balanced")
    w1_v2 = _make_response("t_iso", model_version="net-1.0", gini=0.30, label="watch")
    w2_v1 = _make_response("t_iso", model_version="lite-0.1", gini=0.45, label="at risk")

    p1 = save_cached_analysis("t_iso", w1_v1, base_data_dir=base, week=1, model_version="lite-0.1")
    p2 = save_cached_analysis("t_iso", w1_v2, base_data_dir=base, week=1, model_version="net-1.0")
    p3 = save_cached_analysis("t_iso", w2_v1, base_data_dir=base, week=2, model_version="lite-0.1")

    assert len({p1.name, p2.name, p3.name}) == 3

    loaded_w1_v1 = load_cached_analysis("t_iso", base_data_dir=base, week=1, model_version="lite-0.1")
    loaded_w1_v2 = load_cached_analysis("t_iso", base_data_dir=base, week=1, model_version="net-1.0")
    loaded_w2_v1 = load_cached_analysis("t_iso", base_data_dir=base, week=2, model_version="lite-0.1")
    assert loaded_w1_v1 is not None and loaded_w1_v1.imbalance.gini == pytest.approx(0.10)
    assert loaded_w1_v2 is not None and loaded_w1_v2.imbalance.gini == pytest.approx(0.30)
    assert loaded_w2_v1 is not None and loaded_w2_v1.imbalance.gini == pytest.approx(0.45)

    # Week-only lookup finds the newest versioned entry for that week
    os.utime(p1, (time.time() - 10, time.time() - 10))
    os.utime(p2, (time.time(), time.time()))
    loaded_w1_any = load_cached_analysis("t_iso", base_data_dir=base, week=1)
    assert loaded_w1_any is not None and loaded_w1_any.model_version == "net-1.0"


def test_unsafe_identifiers_rejected(tmp_path: Path) -> None:
    base = str(tmp_path)
    resp = _make_response("t_safe")

    for bad_ver in ["../evil", "v1/../../x", "v1\\x", "v1;rm", ""]:
        with pytest.raises(ValueError):
            validate_safe_model_version(bad_ver)
        with pytest.raises(ValueError):
            get_analysis_cache_path("t_safe", base_data_dir=base, week=1, model_version=bad_ver)
        assert load_cached_analysis("t_safe", base_data_dir=base, week=1, model_version=bad_ver) is None

    for bad_team in ["../escape", "team/sub", ""]:
        with pytest.raises(ValueError):
            save_cached_analysis(bad_team, resp, base_data_dir=base)
        assert load_cached_analysis(bad_team, base_data_dir=base) is None
        assert invalidate_cached_analysis(bad_team, base_data_dir=base) is False

    for bad_week in [-1, True, "1"]:
        with pytest.raises(ValueError):
            get_analysis_cache_path("t_safe", base_data_dir=base, week=bad_week)  # type: ignore[arg-type]


def test_atomic_write_and_temp_cleanup_on_failure(tmp_path: Path) -> None:
    base = str(tmp_path)
    original = _make_response("t_atomic", gini=0.11, label="balanced")
    updated = _make_response("t_atomic", gini=0.33, label="watch")

    target = save_cached_analysis("t_atomic", original, base_data_dir=base, week=1, model_version="v1")
    tmp_leftovers = list(target.parent.glob(".tmp_*.json"))
    assert tmp_leftovers == []

    # Simulate failure during os.replace: temp file is cleaned up, existing cache stays intact
    with patch("app.services.aiml.service.os.replace", side_effect=OSError("disk error")):
        with pytest.raises(OSError):
            save_cached_analysis("t_atomic", updated, base_data_dir=base, week=1, model_version="v1")

    assert list(target.parent.glob(".tmp_*.json")) == []
    still_intact = load_cached_analysis("t_atomic", base_data_dir=base, week=1, model_version="v1")
    assert still_intact is not None
    assert still_intact.imbalance.gini == pytest.approx(0.11)


def test_ttl_expiration_and_disabled_ttl(tmp_path: Path) -> None:
    base = str(tmp_path)
    resp = _make_response("t_ttl")
    target = save_cached_analysis("t_ttl", resp, base_data_dir=base, week=1, model_version="v1")

    # Backdate file mtime by 2 hours
    old_ts = time.time() - 7200
    os.utime(target, (old_ts, old_ts))

    # TTL=0 disables expiration
    assert load_cached_analysis("t_ttl", base_data_dir=base, week=1, model_version="v1", ttl_seconds=0) is not None
    assert target.exists()

    # Positive TTL expires entry and removes the file
    assert load_cached_analysis("t_ttl", base_data_dir=base, week=1, model_version="v1", ttl_seconds=3600) is None
    assert not target.exists()


def test_corrupt_json_and_team_mismatch_removed(tmp_path: Path) -> None:
    base = str(tmp_path)

    # Corrupt JSON
    corrupt_path = get_analysis_cache_path("t_corrupt", base_data_dir=base)
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    assert load_cached_analysis("t_corrupt", base_data_dir=base) is None
    assert not corrupt_path.exists()

    # Team ID mismatch
    mismatch_path = get_analysis_cache_path("t_expected", base_data_dir=base)
    wrong_resp = _make_response("t_other")
    mismatch_path.write_text(wrong_resp.model_dump_json(), encoding="utf-8")
    assert load_cached_analysis("t_expected", base_data_dir=base) is None
    assert not mismatch_path.exists()


def test_invalidation_removes_all_files_only_for_target_team(tmp_path: Path) -> None:
    base = str(tmp_path)
    resp_a = _make_response("t_alpha")
    resp_b = _make_response("t_beta")

    save_cached_analysis("t_alpha", resp_a, base_data_dir=base)
    save_cached_analysis("t_alpha", resp_a, base_data_dir=base, week=1, model_version="v1")
    save_cached_analysis("t_alpha", resp_a, base_data_dir=base, week=2, model_version="v2")
    beta_path = save_cached_analysis("t_beta", resp_b, base_data_dir=base, week=1, model_version="v1")

    assert invalidate_cached_analysis("t_alpha", base_data_dir=base) is True
    assert list((tmp_path / "t_alpha" / "analysis").glob("*.json")) == []
    assert beta_path.exists()


def test_scores_endpoint_survives_cache_write_oserror_and_score_service_invalidates() -> None:
    suffix = uuid.uuid4().hex[:8]
    team_id = f"t_c5_{suffix}"
    inst_id = f"u_c5_i_{suffix}"
    user_id = f"u_c5_1_{suffix}"
    tm_id = f"tm_c5_1_{suffix}"
    now = datetime.now(timezone.utc)

    db = TestSessionLocal()
    try:
        db.add_all([
            User(id=inst_id, github_login=f"inst_c5_{suffix}", role="instructor"),
            User(id=user_id, github_login=f"u_c5_{suffix}", role="student"),
        ])
        db.flush()
        db.add(
            Team(
                id=team_id,
                name=f"Cache Test {suffix}",
                course="CS401",
                repo_url=f"https://github.com/org/c5-{suffix}",
                created_by=inst_id,
            )
        )
        db.flush()
        db.add(TeamMember(id=tm_id, team_id=team_id, user_id=user_id, consent_at=now))
        db.commit()

        # 1. Seed a stale cache file for team_id; ScoreService.save_analysis_results must invalidate it
        stale = _make_response(team_id, model_version="stale-0", member_id=tm_id)
        stale_path = save_cached_analysis(team_id, stale, week=1, model_version="stale-0")
        assert stale_path.exists()

        fresh = _make_response(team_id, model_version="fresh-1", member_id=tm_id)
        ScoreService().save_analysis_results(fresh, db=db, week=1)
        assert not stale_path.exists()

        # 2. HTTP GET /scores?week=2 handles cache write OSError gracefully without 500
        mock_identity = MagicMock()
        mock_identity.get_team_aiml_members.return_value = [
            AIMLMemberInput(member_id=tm_id, emails=["c5@example.com"])
        ]
        mock_checkpoint = MagicMock()
        mock_checkpoint.repo_url = f"https://github.com/org/c5-{suffix}"
        mock_orch = MagicMock()
        mock_orch.load_checkpoint.return_value = mock_checkpoint
        mock_gh = MagicMock()
        mock_gh.clone_repository_temporarily.return_value = "/tmp/fake_c5"
        mock_aiml = MagicMock()
        mock_aiml.mode = "in_process"
        mock_aiml.has_model_callable.return_value = True
        mock_aiml.analyze_repository = AsyncMock(
            return_value=_make_response(team_id, model_version="v2", gini=0.18, member_id=tm_id)
        )

        token = create_access_token(
            subject=user_id,
            github_login=f"u_c5_{suffix}",
            role="student",
            team_ids=[team_id],
        )
        app.dependency_overrides[get_db] = _override_get_db
        try:
            with (
                TestClient(app) as client,
                patch("app.api.v1.endpoints.scores.get_identity_service", return_value=mock_identity),
                patch("app.api.v1.endpoints.scores.get_ingestion_orchestrator", return_value=mock_orch),
                patch("app.api.v1.endpoints.scores.get_github_service", return_value=mock_gh),
                patch("app.api.v1.endpoints.scores.get_aiml_service", return_value=mock_aiml),
                patch("app.api.v1.endpoints.scores.save_cached_analysis", side_effect=OSError("read-only fs")),
            ):
                resp = client.get(
                    f"/api/v1/teams/{team_id}/scores?week=2",
                    headers={"Authorization": f"Bearer {token}"},
                )
        finally:
            app.dependency_overrides.clear()

        assert resp.status_code == 200
        assert resp.json()["model_version"] == "v2"
        assert resp.json()["imbalance"]["gini"] == pytest.approx(0.18)

        # Persisted in PostgreSQL despite cache write error
        persisted = ScoreService().get_team_scores(team_id, db=db, week=2)
        assert persisted is not None
        assert persisted.model_version == "v2"
    finally:
        db.rollback()
        try:
            db.query(Team).filter(Team.id == team_id).delete(synchronize_session=False)
            db.query(User).filter(User.id.in_([inst_id, user_id])).delete(synchronize_session=False)
            db.commit()
        except Exception:
            db.rollback()
        finally:
            db.close()

        cache_dir = Path("data") / team_id
        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)
        get_consent_service().delete_team_consent(team_id)
