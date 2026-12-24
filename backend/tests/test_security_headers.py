"""Tests for Task 10 Step 2: HTTP security headers middleware."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app


def test_security_headers_present_in_development_without_hsts() -> None:
    with (
        patch.object(settings, "ENVIRONMENT", "development"),
        TestClient(app) as client,
    ):
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "DENY"
    assert resp.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    assert resp.headers.get("Cache-Control") == "no-store"
    assert "Strict-Transport-Security" not in resp.headers


def test_security_headers_include_hsts_in_production() -> None:
    with (
        patch.object(settings, "ENVIRONMENT", "production"),
        TestClient(app) as client,
    ):
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "DENY"
    assert resp.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    assert resp.headers.get("Cache-Control") == "no-store"
    assert (
        resp.headers.get("Strict-Transport-Security")
        == "max-age=31536000; includeSubDomains"
    )


def test_security_headers_present_on_error_and_cors_responses() -> None:
    with TestClient(app) as client:
        # 404 error response
        err_resp = client.get("/api/v1/nonexistent_route_xyz")
        assert err_resp.status_code == 404
        assert err_resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert err_resp.headers.get("X-Frame-Options") == "DENY"
        assert err_resp.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
        assert err_resp.headers.get("Cache-Control") == "no-store"

        # CORS preflight remains functional
        cors_resp = client.options(
            "/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert cors_resp.status_code == 200
        assert cors_resp.headers.get("access-control-allow-origin") == "http://localhost:3000"
