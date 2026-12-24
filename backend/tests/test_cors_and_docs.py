"""Tests for Task 10 Step 4: CORS allowlists and production API docs hardening."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.main import app, create_app


def test_cors_allows_configured_origin_methods_and_headers() -> None:
    with TestClient(app) as client:
        resp = client.options(
            "/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "PATCH",
                "Access-Control-Request-Headers": "Authorization, Content-Type, X-Hub-Signature-256",
            },
        )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"
    allowed_methods = resp.headers.get("access-control-allow-methods", "")
    for m in ("GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"):
        assert m in allowed_methods
    assert "TRACE" not in allowed_methods
    allowed_headers = resp.headers.get("access-control-allow-headers", "").lower()
    for h in (
        "authorization",
        "content-type",
        "x-hub-signature-256",
        "x-github-event",
        "x-github-delivery",
    ):
        assert h in allowed_headers


def test_cors_rejects_unapproved_method_and_header_and_origin() -> None:
    with TestClient(app) as client:
        bad_origin = client.options(
            "/health",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert "access-control-allow-origin" not in bad_origin.headers

        bad_method = client.options(
            "/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "TRACE",
            },
        )
        assert bad_method.status_code == 400

        bad_header = client.options(
            "/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "X-Custom-Evil-Header",
            },
        )
        assert bad_header.status_code == 400


def test_production_rejects_wildcard_cors_origin() -> None:
    prod_cfg = SimpleNamespace(
        APP_NAME="FairShare Backend",
        ENVIRONMENT="production",
        ALLOWED_ORIGINS=["*"],
    )
    with pytest.raises(ValueError, match="Wildcard '\\*'"):
        create_app(prod_cfg)


def test_docs_available_in_dev_and_disabled_in_production() -> None:
    with TestClient(app) as dev_client:
        assert dev_client.get("/docs").status_code == 200
        assert dev_client.get("/redoc").status_code == 200
        assert dev_client.get("/openapi.json").status_code == 200

    prod_cfg = SimpleNamespace(
        APP_NAME="FairShare Backend",
        ENVIRONMENT="production",
        ALLOWED_ORIGINS=["https://app.fairshare.example.com"],
    )
    prod_app = create_app(prod_cfg)
    with TestClient(prod_app) as prod_client:
        assert prod_client.get("/docs").status_code == 404
        assert prod_client.get("/redoc").status_code == 404
        assert prod_client.get("/openapi.json").status_code == 404
