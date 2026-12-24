"""Tests for Task 11: AI/ML adapter boundary (timeouts, validation, HTTP 504)."""

import asyncio
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.core.security import create_access_token
from app.main import app
from app.schemas.aiml_contract import AIMLAnalysisRequest, AIMLMemberInput
from app.services.aiml.interface import AIMLTimeoutError, AIMLValidationError
from app.services.aiml.service import AIMLIntegrationService, invalidate_cached_analysis
from app.services.consent_service import get_consent_service
from app.services.github.client import get_github_service
from app.services.github.ingestion import IngestionCheckpoint, get_ingestion_orchestrator
from app.services.identity_service import get_identity_service


def _valid_raw_response(team_id: str, member_id: str, model_version: str = "lite-0.1") -> Dict[str, Any]:
    return {
        "team_id": team_id,
        "model_version": model_version,
        "as_of": "2026-12-23",
        "members": [
            {
                "member_id": member_id,
                "share": 1.0,
                "facets": {
                    "code": 1.0,
                    "review": 0.0,
                    "testing": 0.0,
                    "docs": 0.0,
                    "coordination": 0.0,
                },
                "flags": [],
                "evidence": [],
            }
        ],
        "imbalance": {"gini": 0.0, "label": "balanced"},
        "warnings": [],
    }


@pytest.mark.anyio
async def test_in_process_timeout_and_non_blocking_event_loop(tmp_path: Path) -> None:
    def _slow_model(_payload: Dict[str, Any]) -> Dict[str, Any]:
        time.sleep(0.35)
        return _valid_raw_response("t_slow", "m_1")

    svc = AIMLIntegrationService(
        mode="in_process",
        timeout_seconds=0.05,  # type: ignore[arg-type]
        in_process_callable=_slow_model,
    )
    req = AIMLAnalysisRequest(
        team_id="t_slow",
        repo_path=str(tmp_path),
        members=[AIMLMemberInput(member_id="m_1", emails=["a@example.com"])],
    )

    ticks = 0

    async def _ticker() -> None:
        nonlocal ticks
        for _ in range(5):
            await asyncio.sleep(0.01)
            ticks += 1

    tick_task = asyncio.create_task(_ticker())
    with pytest.raises(AIMLTimeoutError, match="timed out"):
        await svc.analyze_repository(req)
    await tick_task
    assert ticks >= 1


@pytest.mark.anyio
async def test_pre_execution_validation_rejects_empty_members_and_missing_repo_path(
    tmp_path: Path,
) -> None:
    svc = AIMLIntegrationService(
        mode="in_process",
        in_process_callable=lambda p: _valid_raw_response(p["team_id"], "m_1"),
    )

    empty_req = AIMLAnalysisRequest(
        team_id="t_empty",
        repo_path=str(tmp_path),
        members=[],
    )
    with pytest.raises(AIMLValidationError, match="at least one team member"):
        await svc.analyze_repository(empty_req)

    missing_path_req = AIMLAnalysisRequest(
        team_id="t_missing_path",
        repo_path=str(tmp_path / "does_not_exist"),
        members=[AIMLMemberInput(member_id="m_1", emails=["a@example.com"])],
    )
    with pytest.raises(AIMLValidationError, match="does not exist"):
        await svc.analyze_repository(missing_path_req)


@pytest.mark.anyio
async def test_http_mode_remains_compatible_without_local_repo_path() -> None:
    svc = AIMLIntegrationService(mode="http", service_url="http://localhost:8500")
    req = AIMLAnalysisRequest(
        team_id="t_http",
        repo_url="https://github.com/org/repo",
        members=[AIMLMemberInput(member_id="m_1", emails=["a@example.com"])],
    )
    with patch.object(
        svc,
        "_call_http_service",
        new=AsyncMock(return_value=_valid_raw_response("t_http", "m_1")),
    ):
        res = await svc.analyze_repository(req)
    assert res.team_id == "t_http"
    assert res.model_version == "lite-0.1"


@pytest.mark.anyio
async def test_unsafe_model_version_rejected(tmp_path: Path) -> None:
    svc = AIMLIntegrationService(
        mode="in_process",
        in_process_callable=lambda p: _valid_raw_response(
            p["team_id"], "m_1", model_version="../evil_version"
        ),
    )
    req = AIMLAnalysisRequest(
        team_id="t_badver",
        repo_path=str(tmp_path),
        members=[AIMLMemberInput(member_id="m_1", emails=["a@example.com"])],
    )
    with pytest.raises(AIMLValidationError, match="model_version"):
        await svc.analyze_repository(req)


def test_scores_endpoint_returns_504_on_aiml_timeout(monkeypatch) -> None:
    team_id = "t_timeout_504"
    invalidate_cached_analysis(team_id)
    consent = get_consent_service()
    consent.register_team_member(team_id, "usr_t504")
    consent.record_member_consent(team_id, "usr_t504", True)

    ident = get_identity_service()
    ident.clear_team(team_id)
    ident.register_team_member(team_id, "usr_t504", "t504", "t504@example.com")

    orch = get_ingestion_orchestrator()
    orch.save_checkpoint(
        team_id,
        IngestionCheckpoint(
            team_id=team_id,
            repo_url="https://github.com/org/t504",
            total_commits_synced=1,
            is_completed=True,
            updated_at=datetime.now(timezone.utc),
        ),
    )

    gh = get_github_service()
    monkeypatch.setattr(gh, "clone_repository_temporarily", lambda url, auth_token=None: "/tmp/t504")
    monkeypatch.setattr(gh, "cleanup_temporary_clone", lambda path: None)

    mock_aiml = MagicMock()
    mock_aiml.mode = "in_process"
    mock_aiml.has_model_callable.return_value = True
    mock_aiml.analyze_repository = AsyncMock(side_effect=AIMLTimeoutError("timed out"))

    token = create_access_token(
        subject="usr_t504",
        github_login="t504",
        role="student",
        team_ids=[team_id],
    )
    try:
        with (
            patch("app.api.v1.endpoints.scores.get_aiml_service", return_value=mock_aiml),
            TestClient(app) as client,
        ):
            resp = client.get(
                f"/api/v1/teams/{team_id}/scores",
                headers={"Authorization": f"Bearer {token}"},
            )
        assert resp.status_code == 504
    finally:
        ident.clear_team(team_id)
        consent.delete_team_consent(team_id)
        invalidate_cached_analysis(team_id)
