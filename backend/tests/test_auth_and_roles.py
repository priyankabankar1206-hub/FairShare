"""Comprehensive tests for JWT Authentication, RBAC, and Team Scoping (Phase 2)."""

from datetime import timedelta
import pytest
from app.core.security import (
    create_access_token,
    decode_access_token,
    TokenExpiredError,
    TokenInvalidError,
    get_password_hash,
    verify_password,
)


# ==============================================================================
# 1. JWT Creation and Verification Tests
# ==============================================================================

def test_jwt_create_and_decode_valid():
    """Verify that a freshly generated token decodes properly with expected claims."""
    token = create_access_token(
        subject="usr_test_123",
        role="student",
        github_login="octocat",
        team_ids=["team_a", "team_b"],
    )
    payload = decode_access_token(token)

    assert payload["sub"] == "usr_test_123"
    assert payload["role"] == "student"
    assert payload["github_login"] == "octocat"
    assert payload["team_ids"] == ["team_a", "team_b"]
    assert "exp" in payload
    assert "iat" in payload


def test_jwt_expired_token_handling():
    """Verify that an expired token triggers TokenExpiredError."""
    expired_token = create_access_token(
        subject="usr_expired",
        role="student",
        expires_delta=timedelta(seconds=-10),  # expired 10 seconds ago
    )
    with pytest.raises(TokenExpiredError):
        decode_access_token(expired_token)


def test_jwt_tampered_token_handling():
    """Verify that a tampered or invalid token triggers TokenInvalidError."""
    token = create_access_token(subject="usr_valid", role="student")
    tampered_token = token[:-5] + "XXXXX"

    with pytest.raises(TokenInvalidError):
        decode_access_token(tampered_token)

    with pytest.raises(TokenInvalidError):
        decode_access_token("completely_invalid_garbage_token")


# ==============================================================================
# 2. HTTP 401 Unauthorized API Tests
# ==============================================================================

def test_unauthenticated_request_returns_401(client):
    """Calling protected endpoints without Authorization header must return HTTP 401."""
    # /me endpoint
    res_me = client.get("/api/v1/me")
    assert res_me.status_code == 401
    assert "Authentication required" in res_me.json()["detail"]
    assert "WWW-Authenticate" in res_me.headers

    # Team endpoint
    res_team = client.get("/api/v1/teams/t_001")
    assert res_team.status_code == 401

    # Scores endpoint
    res_scores = client.get("/api/v1/teams/t_001/scores")
    assert res_scores.status_code == 401


def test_expired_token_header_returns_401(client):
    """Calling protected endpoint with expired token must return HTTP 401."""
    expired_token = create_access_token(
        subject="usr_expired",
        role="student",
        expires_delta=timedelta(seconds=-30),
    )
    headers = {"Authorization": f"Bearer {expired_token}"}
    response = client.get("/api/v1/me", headers=headers)

    assert response.status_code == 401
    assert "expired" in response.json()["detail"].lower()


def test_invalid_token_header_returns_401(client):
    """Calling protected endpoint with forged token must return HTTP 401."""
    headers = {"Authorization": "Bearer forged_invalid_jwt_signature"}
    response = client.get("/api/v1/me", headers=headers)

    assert response.status_code == 401
    assert "Could not validate credentials" in response.json()["detail"]


# ==============================================================================
# 3. Role-Based and Team-Level Authorization (HTTP 403 Forbidden)
# ==============================================================================

def test_student_can_only_access_own_team(client):
    """Rule 5: Students must only access their own team's data.

    Accessing other teams must return HTTP 403 Forbidden.
    """
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.core.config import settings
    from app.db.session import get_db
    from app.main import app
    from app.models.team import Team

    test_db_url = settings.DATABASE_URL.rsplit("/", 1)[0] + "/fairshare_test_db"
    test_engine = create_engine(test_db_url, pool_pre_ping=True, future=True)
    TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    def _override_get_db():
        db = TestSessionLocal()
        try:
            yield db
        finally:
            db.close()

    seed_db = TestSessionLocal()
    created_team = False
    try:
        if seed_db.query(Team).filter(Team.id == "team_bob").first() is None:
            seed_db.add(Team(id="team_bob", name="Bob Team", course="CS 401", repo_url="https://github.com/example/bob"))
            seed_db.commit()
            created_team = True
    finally:
        seed_db.close()

    app.dependency_overrides[get_db] = _override_get_db
    try:
        student_token = create_access_token(
            subject="usr_student_bob",
            role="student",
            team_ids=["team_bob"],
        )
        headers = {"Authorization": f"Bearer {student_token}"}

        # Authorized team access
        res_allowed = client.get("/api/v1/teams/team_bob", headers=headers)
        assert res_allowed.status_code == 200
        assert res_allowed.json()["id"] == "team_bob"

        # Unauthorized team access
        res_forbidden = client.get("/api/v1/teams/team_charlie", headers=headers)
        assert res_forbidden.status_code == 403
        assert "only authorized to access their own team" in res_forbidden.json()["detail"]

        # Scores on forbidden team
        res_scores_forbidden = client.get("/api/v1/teams/team_charlie/scores", headers=headers)
        assert res_scores_forbidden.status_code == 403
    finally:
        app.dependency_overrides.pop(get_db, None)
        if created_team:
            cleanup_db = TestSessionLocal()
            try:
                cleanup_db.query(Team).filter(Team.id == "team_bob").delete()
                cleanup_db.commit()
            finally:
                cleanup_db.close()
        test_engine.dispose()


def test_instructor_can_only_access_assigned_classes(client):
    """Rule 6: Instructors must only access teams/classes assigned to them."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.core.config import settings
    from app.db.session import get_db
    from app.main import app
    from app.models.team import Team

    test_db_url = settings.DATABASE_URL.rsplit("/", 1)[0] + "/fairshare_test_db"
    test_engine = create_engine(test_db_url, pool_pre_ping=True, future=True)
    TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    def _override_get_db():
        db = TestSessionLocal()
        try:
            yield db
        finally:
            db.close()

    seed_db = TestSessionLocal()
    created_team = False
    try:
        if seed_db.query(Team).filter(Team.id == "team_cs101_group1").first() is None:
            seed_db.add(
                Team(
                    id="team_cs101_group1",
                    name="CS101 Group 1",
                    course="CS 101",
                    repo_url="https://github.com/example/cs101-g1",
                )
            )
            seed_db.commit()
            created_team = True
    finally:
        seed_db.close()

    app.dependency_overrides[get_db] = _override_get_db
    try:
        instructor_token = create_access_token(
            subject="usr_prof_alan",
            role="instructor",
            managed_team_ids=["team_cs101_group1", "team_cs101_group2"],
        )
        headers = {"Authorization": f"Bearer {instructor_token}"}

        # Access assigned team -> 200 OK
        res_allowed = client.get("/api/v1/teams/team_cs101_group1", headers=headers)
        assert res_allowed.status_code == 200

        # Access unassigned team -> 403 Forbidden
        res_forbidden = client.get("/api/v1/teams/team_ee200_group1", headers=headers)
        assert res_forbidden.status_code == 403
        assert "not assigned to manage team" in res_forbidden.json()["detail"]
    finally:
        app.dependency_overrides.pop(get_db, None)
        if created_team:
            cleanup_db = TestSessionLocal()
            try:
                cleanup_db.query(Team).filter(Team.id == "team_cs101_group1").delete()
                cleanup_db.commit()
            finally:
                cleanup_db.close()
        test_engine.dispose()


def test_dev_token_endpoint(client):
    """Verify that development token generation creates working tokens with requested roles.

    Temporarily enables ENABLE_DEV_TOKEN_ENDPOINT (required by the endpoint guard)
    and restores it to False after the test to preserve runtime safety.
    """
    from app.core.config import settings

    original = settings.ENABLE_DEV_TOKEN_ENDPOINT
    settings.ENABLE_DEV_TOKEN_ENDPOINT = True
    try:
        payload = {
            "user_id": "usr_dev_instructor",
            "github_login": "instructor_dave",
            "role": "instructor",
            "managed_team_ids": ["team_demo_101"],
        }
        response = client.post("/api/v1/auth/dev-token", json=payload)
        assert response.status_code == 200
        token_data = response.json()
        assert "access_token" in token_data

        # Use generated dev token
        headers = {"Authorization": f"Bearer {token_data['access_token']}"}
        me_resp = client.get("/api/v1/me", headers=headers)
        assert me_resp.status_code == 200
        assert me_resp.json()["role"] == "instructor"
        assert me_resp.json()["managed_team_ids"] == ["team_demo_101"]
    finally:
        settings.ENABLE_DEV_TOKEN_ENDPOINT = original


# ==============================================================================
# 4. Secure Password Hashing
# ==============================================================================

def test_password_hashing_and_verification():
    """Verify PBKDF2 password hashing produces salted hashes and verifies in constant time."""
    password = "SuperSecurePassword123!"
    hashed = get_password_hash(password)

    assert hashed != password
    assert hashed.startswith("pbkdf2:sha256:100000$")

    # Correct password verifies
    assert verify_password(password, hashed) is True

    # Incorrect password fails
    assert verify_password("WrongPassword123!", hashed) is False
    assert verify_password("", hashed) is False


# ==============================================================================
# 5. GitHub OAuth Exchange and Production Environment Protections
# ==============================================================================

def test_github_oauth_missing_code_returns_400(client):
    """Missing code in OAuth callback payload must return HTTP 422/400."""
    response = client.post("/api/v1/auth/github/callback", json={})
    assert response.status_code in (400, 422)


def test_github_oauth_dev_fallback_returns_jwt(client):
    """In development mode with default placeholder credentials, callback returns signed JWT."""
    response = client.post("/api/v1/auth/github/callback", json={"code": "valid_oauth_code_123"})
    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"
    assert data["user"]["github_login"] == "developer"
    assert data["user"]["role"] == "student"


def test_github_oauth_mocked_live_exchange(client, monkeypatch):
    """Test simulated live GitHub OAuth exchange with httpx mock against isolated test DB."""
    from unittest.mock import MagicMock, patch
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.core.config import settings
    from app.db.session import get_db
    from app.main import app
    from app.models.team import User

    test_db_url = settings.DATABASE_URL.rsplit("/", 1)[0] + "/fairshare_test_db"
    test_engine = create_engine(test_db_url, pool_pre_ping=True, future=True)
    TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    def _override_get_db():
        db = TestSessionLocal()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setattr(settings, "GITHUB_CLIENT_ID", "live_client_id_123")
    monkeypatch.setattr(settings, "GITHUB_CLIENT_SECRET", "live_client_secret_abc")

    mock_token_resp = MagicMock()
    mock_token_resp.status_code = 200
    mock_token_resp.json.return_value = {"access_token": "gho_live_mock_token"}

    mock_user_resp = MagicMock()
    mock_user_resp.status_code = 200
    mock_user_resp.json.return_value = {"id": 98765, "login": "octocat_live"}

    async def mock_post(*args, **kwargs):
        return mock_token_resp

    async def mock_get(*args, **kwargs):
        return mock_user_resp

    app.dependency_overrides[get_db] = _override_get_db
    try:
        with patch("httpx.AsyncClient.post", new=mock_post), patch("httpx.AsyncClient.get", new=mock_get):
            response = client.post("/api/v1/auth/github/callback", json={"code": "live_code_xyz"})
            assert response.status_code == 200
            data = response.json()
            assert data["user"]["github_login"] == "octocat_live"
            assert data["user"]["id"] == "gh_98765"
    finally:
        app.dependency_overrides.pop(get_db, None)
        cleanup_db = TestSessionLocal()
        try:
            cleanup_db.query(User).filter(User.id == "gh_98765").delete()
            cleanup_db.commit()
        finally:
            cleanup_db.close()
        test_engine.dispose()


def test_github_oauth_bad_verification_code_returns_400(client, monkeypatch):
    """Test GitHub OAuth error returns HTTP 400 with description."""
    from unittest.mock import MagicMock, patch
    from app.core.config import settings

    monkeypatch.setattr(settings, "GITHUB_CLIENT_ID", "live_client_id_123")
    monkeypatch.setattr(settings, "GITHUB_CLIENT_SECRET", "live_client_secret_abc")

    mock_token_resp = MagicMock()
    mock_token_resp.status_code = 200
    mock_token_resp.json.return_value = {
        "error": "bad_verification_code",
        "error_description": "The code passed is incorrect or expired.",
    }

    async def mock_post(*args, **kwargs):
        return mock_token_resp

    with patch("httpx.AsyncClient.post", new=mock_post):
        response = client.post("/api/v1/auth/github/callback", json={"code": "expired_code"})
        assert response.status_code == 400
        assert "The code passed is incorrect or expired." in response.json()["detail"]


def test_github_oauth_production_without_credentials_returns_503(client, monkeypatch):
    """In production mode with unconfigured credentials, OAuth callback returns 503."""
    from app.core.config import settings

    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "GITHUB_CLIENT_ID", "")
    monkeypatch.setattr(settings, "GITHUB_CLIENT_SECRET", "")

    response = client.post("/api/v1/auth/github/callback", json={"code": "any_code"})
    assert response.status_code == 503
    assert "GitHub OAuth is not configured on this server" in response.json()["detail"]


def test_dev_token_blocked_in_production(client, monkeypatch):
    """Development-only endpoints must return 404 in production."""
    from app.core.config import settings

    monkeypatch.setattr(settings, "ENVIRONMENT", "production")

    payload = {
        "user_id": "usr_dev",
        "github_login": "dev",
        "role": "student",
    }
    response = client.post("/api/v1/auth/dev-token", json=payload)
    assert response.status_code == 404
