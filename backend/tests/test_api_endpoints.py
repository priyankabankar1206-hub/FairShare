"""Tests for modular API v1 endpoints (Teams, Auth, Jobs)."""

def test_auth_callback_and_me(client):
    """Test OAuth callback exchange and /me profile endpoint."""
    res_callback = client.post("/api/v1/auth/github/callback", json={"code": "sample_oauth_code"})
    assert res_callback.status_code == 200
    token_data = res_callback.json()
    assert "access_token" in token_data
    assert token_data["token_type"] == "bearer"
    assert token_data["user"]["role"] in ["student", "instructor"]

    # Verify authenticated /me profile call with the issued token
    auth_headers = {"Authorization": f"Bearer {token_data['access_token']}"}
    res_me = client.get("/api/v1/me", headers=auth_headers)
    assert res_me.status_code == 200
    me_data = res_me.json()
    assert "github_login" in me_data
    assert "role" in me_data


def test_teams_crud_and_consent(client, student_headers):
    """Test team creation, listing, repository attaching, and consent logging against isolated test DB."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.core.config import settings
    from app.db.session import get_db
    from app.main import app
    from app.models.team import Team, TeamMember, User

    test_db_url = settings.DATABASE_URL.rsplit("/", 1)[0] + "/fairshare_test_db"
    test_engine = create_engine(test_db_url, pool_pre_ping=True, future=True)
    TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    def _override_get_db():
        db = TestSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    created_team_id = None
    try:
        # Create team
        res_create = client.post(
            "/api/v1/teams",
            json={"name": "Alpha Team", "course": "CS 401", "repo_url": "https://github.com/example/repo"},
            headers=student_headers,
        )
        assert res_create.status_code == 201
        team_data = res_create.json()
        created_team_id = team_data["id"]
        assert team_data["name"] == "Alpha Team"

        # List teams
        res_list = client.get("/api/v1/teams", headers=student_headers)
        assert res_list.status_code == 200
        teams = res_list.json()
        assert isinstance(teams, list)
        assert any(t["id"] == created_team_id and t["name"] == "Alpha Team" for t in teams)

        # Consent recording (Rule: No analysis before consent is set)
        res_consent = client.post(
            f"/api/v1/teams/{created_team_id}/consent",
            json={"user_id": "usr_student_alice", "consent_given": True},
            headers=student_headers,
        )
        assert res_consent.status_code == 200
        assert res_consent.json()["status"] == "consented"

        # Identity mapping (deprecated stub — superseded by POST /identities/map in Phase 5)
        res_id_map = client.post(
            f"/api/v1/teams/{created_team_id}/identity-map",
            json={
                "git_name": "Alice Developer",
                "git_email": "alice@school.edu",
                "member_id": "m_alice",
                "is_bot": False,
            },
            headers=student_headers,
        )
        assert res_id_map.status_code == 200
        # Endpoint is deprecated but still returns 200; status field updated to "deprecated"
        assert res_id_map.json()["status"] in ("success", "deprecated")

        # Team data deletion (cascading delete request)
        res_delete = client.delete(f"/api/v1/teams/{created_team_id}/data", headers=student_headers)
        assert res_delete.status_code == 200
        del_data = res_delete.json()
        assert del_data["team_id"] == created_team_id
        assert del_data["filesystem_cleaned"] is True
        assert "cascade" in del_data["database_status"].lower()
    finally:
        app.dependency_overrides.pop(get_db, None)
        if created_team_id:
            cleanup_db = TestSessionLocal()
            try:
                cleanup_db.query(TeamMember).filter(TeamMember.team_id == created_team_id).delete()
                cleanup_db.query(Team).filter(Team.id == created_team_id).delete()
                cleanup_db.query(User).filter(User.id == "usr_student_alice").delete()
                cleanup_db.commit()
            finally:
                cleanup_db.close()
        test_engine.dispose()


def test_jobs_sync_and_polling(client, student_headers):
    """Test sync job trigger and status polling.

    Patches clone_repository_temporarily and fetch_pull_requests_page to prevent
    real network calls during background task execution in TestClient.
    """
    import tempfile
    from unittest.mock import patch, AsyncMock
    from app.services.consent_service import get_consent_service

    team_id = "t_001"

    # Ensure consent is registered so require_team_consent passes
    consent_svc = get_consent_service()
    consent_svc.register_team_member(team_id, "usr_student_alice")
    consent_svc.record_member_consent(team_id, "usr_student_alice", consent_given=True)

    with tempfile.TemporaryDirectory() as fake_clone_dir:
        with patch(
            "app.services.github.client.GitHubService.clone_repository_temporarily",
            return_value=fake_clone_dir,
        ), patch(
            "app.services.github.client.GitHubService.mine_repository_commits",
            return_value=[],
        ), patch(
            "app.services.github.client.GitHubService.fetch_pull_requests_page",
            new_callable=AsyncMock,
            return_value=([], False),
        ), patch(
            "app.services.github.client.GitHubService.cleanup_temporary_clone",
            return_value=None,
        ):
            res_sync = client.post(f"/api/v1/teams/{team_id}/sync", headers=student_headers)
            assert res_sync.status_code == 200
            job_data = res_sync.json()
            assert job_data["status"] in ("pending", "in_progress", "completed", "failed")
            assert job_data["kind"] == "sync"

            res_poll = client.get(f"/api/v1/jobs/{job_data['id']}", headers=student_headers)
            assert res_poll.status_code == 200
            assert res_poll.json()["id"] == job_data["id"]
