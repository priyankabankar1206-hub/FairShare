"""Tests for Task 10 Step 3: Database readiness endpoint (/ready) and /health compatibility."""

from typing import Generator
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.main import app


def test_ready_returns_200_when_database_reachable() -> None:
    mock_db = MagicMock(spec=Session)

    def _ok_db() -> Generator[Session, None, None]:
        yield mock_db

    app.dependency_overrides[get_db] = _ok_db
    try:
        with TestClient(app) as client:
            resp = client.get("/ready")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ready", "database_status": "connected"}
        mock_db.execute.assert_called_once()
    finally:
        app.dependency_overrides.clear()


def test_ready_returns_503_when_database_unavailable_none() -> None:
    def _none_db() -> Generator[None, None, None]:
        yield None

    app.dependency_overrides[get_db] = _none_db
    try:
        with TestClient(app) as client:
            resp = client.get("/ready")
        assert resp.status_code == 503
        assert resp.json() == {"detail": "Database unavailable."}
    finally:
        app.dependency_overrides.clear()


def test_ready_returns_503_on_query_failure_without_leaking_details() -> None:
    mock_db = MagicMock(spec=Session)
    mock_db.execute.side_effect = OperationalError(
        "SELECT 1", {}, Exception("password authentication failed for postgresql://secret")
    )

    def _broken_db() -> Generator[Session, None, None]:
        yield mock_db

    app.dependency_overrides[get_db] = _broken_db
    try:
        with TestClient(app) as client:
            resp = client.get("/ready")
        assert resp.status_code == 503
        assert resp.json() == {"detail": "Database unavailable."}
        assert "postgresql://" not in resp.text
        assert "password" not in resp.text
    finally:
        app.dependency_overrides.clear()


def test_health_endpoints_remain_unchanged() -> None:
    with TestClient(app) as client:
        r_root = client.get("/health")
        r_v1 = client.get("/api/v1/health")
    assert r_root.status_code == 200
    assert r_v1.status_code == 200
    assert r_root.json()["status"] == "ok"
    assert r_v1.json()["status"] == "ok"
