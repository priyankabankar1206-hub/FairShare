"""Tests for FairShare Task B2: Peer Contribution Surveys (Section 4, 6.3 & 7.2).

Verifies:
  1.  Valid submission summing to exactly 100.0% → 201 Created.
  2.  Sum below 100% → 422 Unprocessable Content.
  3.  Sum above 100% → 422 Unprocessable Content.
  4.  Individual negative percent (< 0.0) → 422 (rejected by Pydantic schema).
  5.  Individual percent above 100.0 → 422 (rejected by Pydantic schema).
  6.  Self-rating → 422 Unprocessable Content.
  7.  Duplicate ratee IDs in a single payload → 422 (Pydantic validator).
  8.  Ratee not on team roster → 422 Unprocessable Content.
  9.  Non-existent team → 404 Not Found.
  10. Instructor tries to submit survey → 403 Forbidden.
  11. Unauthenticated user → 401 Unauthorized.
  12. Duplicate submission without overwrite → 409 Conflict.
  13. Duplicate submission with overwrite=True → 201 (replaced successfully).
  14. Survey retrieval (GET) returns submitted ratings in correct format.
  15. Audit log records PEER_SURVEY_SUBMITTED action.
  16. Consent enforcement: 503 when DB unavailable (require_team_consent behaviour).

Unit tests for SurveyService run without HTTP (no consent gate).
Endpoint tests use dependency_overrides to bypass require_team_consent.
"""

import uuid
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.api.deps import require_team_consent
from app.core.security import create_access_token
from app.schemas.auth import CurrentUser
from app.services.survey_service import get_survey_service
from app.services.audit_service import get_audit_service


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

TEAM_ID = "t_survey_test"
RATER_ID = "usr_alice_survey"
RATEE_B_ID = "usr_bob_survey"
RATEE_C_ID = "usr_carol_survey"


@pytest.fixture(autouse=True)
def clean_survey_state():
    """Clear in-memory surveys and audit logs before and after each test."""
    svc = get_survey_service()
    svc.clear()
    svc.register_in_memory_team(TEAM_ID, [RATER_ID, RATEE_B_ID, RATEE_C_ID])

    audit = get_audit_service()
    audit.clear()
    yield
    svc.clear()
    audit.clear()


@pytest.fixture
def student_token_for_team() -> str:
    """Student JWT enrolled in the survey test team."""
    return create_access_token(
        subject=RATER_ID,
        role="student",
        github_login="alice_survey",
        team_ids=[TEAM_ID, "t_sample_001", "t_001"],
    )


@pytest.fixture
def student_headers(student_token_for_team: str) -> dict:
    return {"Authorization": f"Bearer {student_token_for_team}"}


@pytest.fixture
def instructor_token() -> str:
    return create_access_token(
        subject="usr_prof_survey",
        role="instructor",
        github_login="prof_survey",
        managed_team_ids=[TEAM_ID, "t_sample_001", "t_001"],
    )


@pytest.fixture
def instructor_headers(instructor_token: str) -> dict:
    return {"Authorization": f"Bearer {instructor_token}"}


@pytest.fixture
def consented_client(student_token_for_team: str) -> TestClient:
    """
    TestClient with require_team_consent and get_db overridden to bypass DB.
    Survey service operates in in-memory mode (db=None).
    """
    from app.db.session import get_db

    async def _mock_consent() -> CurrentUser:
        return CurrentUser(
            id=RATER_ID,
            github_login="alice_survey",
            role="student",
            team_ids=[TEAM_ID, "t_sample_001", "t_001"],
            managed_team_ids=[],
        )

    def _mock_get_db():
        yield None

    app.dependency_overrides[require_team_consent] = _mock_consent
    app.dependency_overrides[get_db] = _mock_get_db
    client = TestClient(app)
    yield client, {"Authorization": f"Bearer {student_token_for_team}"}
    app.dependency_overrides.pop(require_team_consent, None)
    app.dependency_overrides.pop(get_db, None)


@pytest.fixture
def consented_instructor_client(instructor_token: str) -> TestClient:
    """TestClient with consent and get_db bypassed, returning an instructor CurrentUser."""
    from app.db.session import get_db

    async def _mock_consent_instructor() -> CurrentUser:
        return CurrentUser(
            id="usr_prof_survey",
            github_login="prof_survey",
            role="instructor",
            team_ids=[],
            managed_team_ids=[TEAM_ID, "t_sample_001", "t_001"],
        )

    def _mock_get_db():
        yield None

    app.dependency_overrides[require_team_consent] = _mock_consent_instructor
    app.dependency_overrides[get_db] = _mock_get_db
    client = TestClient(app)
    yield client, {"Authorization": f"Bearer {instructor_token}"}
    app.dependency_overrides.pop(require_team_consent, None)
    app.dependency_overrides.pop(get_db, None)


# ==============================================================================
# Service-Level Unit Tests (no HTTP, no consent gate)
# ==============================================================================

class TestSurveyServiceValidation:
    """Unit tests for SurveyService validation logic."""

    def test_valid_submission_sums_to_100(self):
        """Valid two-ratee submission that sums to exactly 100.0% succeeds."""
        from app.schemas.survey import PeerRatingItem
        svc = get_survey_service()
        ratings = [
            PeerRatingItem(ratee_member_id=RATEE_B_ID, percent=60.0),
            PeerRatingItem(ratee_member_id=RATEE_C_ID, percent=40.0),
        ]
        result = svc.submit_survey(TEAM_ID, RATER_ID, ratings)
        assert result.team_id == TEAM_ID
        assert result.rater_member_id == RATER_ID
        assert result.submitted_count == 2
        assert abs(result.total_percent - 100.0) < 0.01

    def test_sum_below_100_raises_value_error(self):
        """Percentages that sum to < 100.0 raise ValueError with invalid_sum prefix."""
        from app.schemas.survey import PeerRatingItem
        svc = get_survey_service()
        ratings = [
            PeerRatingItem(ratee_member_id=RATEE_B_ID, percent=40.0),
            PeerRatingItem(ratee_member_id=RATEE_C_ID, percent=40.0),
        ]
        with pytest.raises(ValueError, match="invalid_sum"):
            svc.submit_survey(TEAM_ID, RATER_ID, ratings)

    def test_sum_above_100_raises_value_error(self):
        """Percentages that sum to > 100.0 raise ValueError with invalid_sum prefix."""
        from app.schemas.survey import PeerRatingItem
        svc = get_survey_service()
        ratings = [
            PeerRatingItem(ratee_member_id=RATEE_B_ID, percent=70.0),
            PeerRatingItem(ratee_member_id=RATEE_C_ID, percent=50.0),
        ]
        with pytest.raises(ValueError, match="invalid_sum"):
            svc.submit_survey(TEAM_ID, RATER_ID, ratings)

    def test_self_rating_raises_value_error(self):
        """Rater including themselves in ratings raises ValueError."""
        from app.schemas.survey import PeerRatingItem
        svc = get_survey_service()
        ratings = [
            PeerRatingItem(ratee_member_id=RATER_ID, percent=50.0),  # self!
            PeerRatingItem(ratee_member_id=RATEE_B_ID, percent=50.0),
        ]
        with pytest.raises(ValueError, match="self_rating_prohibited"):
            svc.submit_survey(TEAM_ID, RATER_ID, ratings)

    def test_ratee_not_in_roster_raises_value_error(self):
        """Ratee not registered in team raises ValueError."""
        from app.schemas.survey import PeerRatingItem
        svc = get_survey_service()
        ratings = [
            PeerRatingItem(ratee_member_id="usr_stranger_999", percent=100.0),
        ]
        with pytest.raises(ValueError, match="ratee_not_found"):
            svc.submit_survey(TEAM_ID, RATER_ID, ratings)

    def test_rater_not_in_roster_raises_value_error(self):
        """Rater not registered in the team raises ValueError."""
        from app.schemas.survey import PeerRatingItem
        svc = get_survey_service()
        ratings = [
            PeerRatingItem(ratee_member_id=RATEE_B_ID, percent=100.0),
        ]
        with pytest.raises(ValueError, match="rater_not_found"):
            svc.submit_survey(TEAM_ID, "usr_outsider_not_in_team", ratings)

    def test_nonexistent_team_raises_value_error(self):
        """Submitting to an unknown team raises ValueError with team_not_found."""
        from app.schemas.survey import PeerRatingItem
        svc = get_survey_service()
        ratings = [PeerRatingItem(ratee_member_id=RATEE_B_ID, percent=100.0)]
        with pytest.raises(ValueError, match="team_not_found"):
            svc.submit_survey("t_does_not_exist_ever", RATER_ID, ratings)

    def test_duplicate_submission_raises_value_error_without_overwrite(self):
        """Submitting twice without overwrite=True raises ValueError."""
        from app.schemas.survey import PeerRatingItem
        svc = get_survey_service()
        ratings = [
            PeerRatingItem(ratee_member_id=RATEE_B_ID, percent=60.0),
            PeerRatingItem(ratee_member_id=RATEE_C_ID, percent=40.0),
        ]
        svc.submit_survey(TEAM_ID, RATER_ID, ratings)
        with pytest.raises(ValueError, match="duplicate_submission"):
            svc.submit_survey(TEAM_ID, RATER_ID, ratings)

    def test_overwrite_replaces_prior_submission(self):
        """Submitting with overwrite=True deletes prior records and stores new ones."""
        from app.schemas.survey import PeerRatingItem
        svc = get_survey_service()

        # First submission: 60/40 split
        ratings_v1 = [
            PeerRatingItem(ratee_member_id=RATEE_B_ID, percent=60.0),
            PeerRatingItem(ratee_member_id=RATEE_C_ID, percent=40.0),
        ]
        svc.submit_survey(TEAM_ID, RATER_ID, ratings_v1)

        # Second submission: 70/30 split with overwrite
        ratings_v2 = [
            PeerRatingItem(ratee_member_id=RATEE_B_ID, percent=70.0),
            PeerRatingItem(ratee_member_id=RATEE_C_ID, percent=30.0),
        ]
        result2 = svc.submit_survey(TEAM_ID, RATER_ID, ratings_v2, overwrite=True)
        assert result2.submitted_count == 2

        # Only v2 ratings exist in the store
        surveys = svc.get_surveys(TEAM_ID)
        rater_surveys = [s for s in surveys if s.rater_member_id == RATER_ID]
        percents = {s.ratee_member_id: s.percent for s in rater_surveys}
        assert percents[RATEE_B_ID] == 70.0
        assert percents[RATEE_C_ID] == 30.0

    def test_get_surveys_returns_submitted_records(self):
        """get_surveys returns all submitted records for the team."""
        from app.schemas.survey import PeerRatingItem
        svc = get_survey_service()
        ratings = [
            PeerRatingItem(ratee_member_id=RATEE_B_ID, percent=50.0),
            PeerRatingItem(ratee_member_id=RATEE_C_ID, percent=50.0),
        ]
        svc.submit_survey(TEAM_ID, RATER_ID, ratings)
        surveys = svc.get_surveys(TEAM_ID)
        assert len(surveys) == 2
        ratees = {s.ratee_member_id for s in surveys}
        assert ratees == {RATEE_B_ID, RATEE_C_ID}

    def test_audit_log_recorded_on_submit(self):
        """Submitting a survey records PEER_SURVEY_SUBMITTED in the audit log."""
        from app.schemas.survey import PeerRatingItem
        svc = get_survey_service()
        audit = get_audit_service()
        audit.clear()

        ratings = [
            PeerRatingItem(ratee_member_id=RATEE_B_ID, percent=55.0),
            PeerRatingItem(ratee_member_id=RATEE_C_ID, percent=45.0),
        ]
        svc.submit_survey(TEAM_ID, RATER_ID, ratings)

        # Audit logs are keyed by target (team:...:rater:...)
        all_logs = audit._in_memory_logs
        survey_logs = [l for l in all_logs if l.action == "PEER_SURVEY_SUBMITTED"]
        assert len(survey_logs) >= 1, (
            f"Expected PEER_SURVEY_SUBMITTED in audit logs. Got: {[l.action for l in all_logs]}"
        )
        survey_log = survey_logs[0]
        assert survey_log.actor_id == RATER_ID
        assert survey_log.details["team_id"] == TEAM_ID
        assert survey_log.details["ratings_count"] == 2


# ==============================================================================
# Schema-Level Pydantic Validation Tests (no service needed)
# ==============================================================================

class TestSurveySchemaValidation:
    """Tests that Pydantic rejects invalid input before reaching service logic."""

    def test_negative_percent_rejected_by_schema(self):
        """Pydantic field validator (ge=0.0) rejects negative percentages."""
        from pydantic import ValidationError
        from app.schemas.survey import PeerRatingItem
        with pytest.raises(ValidationError):
            PeerRatingItem(ratee_member_id="usr_b", percent=-5.0)

    def test_percent_above_100_rejected_by_schema(self):
        """Pydantic field validator (le=100.0) rejects values above 100."""
        from pydantic import ValidationError
        from app.schemas.survey import PeerRatingItem
        with pytest.raises(ValidationError):
            PeerRatingItem(ratee_member_id="usr_b", percent=150.0)

    def test_duplicate_ratee_ids_rejected_by_schema(self):
        """Field validator on SurveySubmissionRequest rejects duplicate ratee IDs."""
        from pydantic import ValidationError
        from app.schemas.survey import SurveySubmissionRequest, PeerRatingItem
        with pytest.raises(ValidationError):
            SurveySubmissionRequest(
                ratings=[
                    PeerRatingItem(ratee_member_id="usr_b", percent=50.0),
                    PeerRatingItem(ratee_member_id="usr_b", percent=50.0),  # duplicate
                ]
            )

    def test_empty_ratings_list_rejected_by_schema(self):
        """min_length=1 on ratings list rejects empty submissions."""
        from pydantic import ValidationError
        from app.schemas.survey import SurveySubmissionRequest
        with pytest.raises(ValidationError):
            SurveySubmissionRequest(ratings=[])


# ==============================================================================
# HTTP Endpoint Tests (with consent dependency override)
# ==============================================================================

class TestSurveyEndpoints:
    """HTTP endpoint tests using dependency overrides to bypass DB consent gate."""

    # --- POST /teams/{team_id}/survey ---

    def test_valid_submission_returns_201(self, consented_client):
        """Valid submission with 100% sum returns 201 Created."""
        client, headers = consented_client
        payload = {
            "ratings": [
                {"ratee_member_id": RATEE_B_ID, "percent": 60.0},
                {"ratee_member_id": RATEE_C_ID, "percent": 40.0},
            ]
        }
        resp = client.post(f"/api/v1/teams/{TEAM_ID}/survey", json=payload, headers=headers)
        assert resp.status_code == 201, resp.text
        data = resp.json()
        assert data["team_id"] == TEAM_ID
        assert data["rater_member_id"] == RATER_ID
        assert data["submitted_count"] == 2
        assert abs(data["total_percent"] - 100.0) < 0.01
        assert len(data["ratings"]) == 2
        assert "submitted_at" in data

    def test_sum_below_100_returns_422(self, consented_client):
        """Ratings summing to < 100.0 return 422."""
        client, headers = consented_client
        payload = {
            "ratings": [
                {"ratee_member_id": RATEE_B_ID, "percent": 30.0},
                {"ratee_member_id": RATEE_C_ID, "percent": 30.0},
            ]
        }
        resp = client.post(f"/api/v1/teams/{TEAM_ID}/survey", json=payload, headers=headers)
        assert resp.status_code == 422
        assert "100.0" in resp.json()["detail"]

    def test_sum_above_100_returns_422(self, consented_client):
        """Ratings summing to > 100.0 return 422."""
        client, headers = consented_client
        payload = {
            "ratings": [
                {"ratee_member_id": RATEE_B_ID, "percent": 80.0},
                {"ratee_member_id": RATEE_C_ID, "percent": 60.0},
            ]
        }
        resp = client.post(f"/api/v1/teams/{TEAM_ID}/survey", json=payload, headers=headers)
        assert resp.status_code == 422
        assert "100.0" in resp.json()["detail"]

    def test_negative_percent_returns_422(self, consented_client):
        """Pydantic rejects negative percentages with 422 before reaching service."""
        client, headers = consented_client
        payload = {
            "ratings": [
                {"ratee_member_id": RATEE_B_ID, "percent": -10.0},
                {"ratee_member_id": RATEE_C_ID, "percent": 110.0},
            ]
        }
        resp = client.post(f"/api/v1/teams/{TEAM_ID}/survey", json=payload, headers=headers)
        assert resp.status_code == 422

    def test_percent_above_100_returns_422(self, consented_client):
        """Pydantic rejects individual percent > 100.0 with 422."""
        client, headers = consented_client
        payload = {
            "ratings": [
                {"ratee_member_id": RATEE_B_ID, "percent": 150.0},
            ]
        }
        resp = client.post(f"/api/v1/teams/{TEAM_ID}/survey", json=payload, headers=headers)
        assert resp.status_code == 422

    def test_self_rating_returns_422(self, consented_client):
        """Rating oneself returns 422 with self_rating_prohibited message."""
        client, headers = consented_client
        payload = {
            "ratings": [
                {"ratee_member_id": RATER_ID, "percent": 60.0},  # self
                {"ratee_member_id": RATEE_B_ID, "percent": 40.0},
            ]
        }
        resp = client.post(f"/api/v1/teams/{TEAM_ID}/survey", json=payload, headers=headers)
        assert resp.status_code == 422
        assert "self_rating" in resp.json()["detail"]

    def test_duplicate_ratee_ids_returns_422(self, consented_client):
        """Duplicate ratee IDs in a single payload return 422 (Pydantic validator)."""
        client, headers = consented_client
        payload = {
            "ratings": [
                {"ratee_member_id": RATEE_B_ID, "percent": 50.0},
                {"ratee_member_id": RATEE_B_ID, "percent": 50.0},  # duplicate
            ]
        }
        resp = client.post(f"/api/v1/teams/{TEAM_ID}/survey", json=payload, headers=headers)
        assert resp.status_code == 422

    def test_ratee_not_on_roster_returns_422(self, consented_client):
        """Ratee not enrolled in the team returns 422."""
        client, headers = consented_client
        payload = {
            "ratings": [
                {"ratee_member_id": "usr_outsider_not_enrolled", "percent": 100.0},
            ]
        }
        resp = client.post(f"/api/v1/teams/{TEAM_ID}/survey", json=payload, headers=headers)
        assert resp.status_code == 422
        assert "ratee_not_found" in resp.json()["detail"]

    def test_nonexistent_team_returns_404(self, consented_client):
        """Submitting to a team that does not exist returns 404."""
        client, headers = consented_client
        payload = {
            "ratings": [
                {"ratee_member_id": RATEE_B_ID, "percent": 100.0},
            ]
        }
        resp = client.post("/api/v1/teams/t_does_not_exist_9999/survey", json=payload, headers=headers)
        assert resp.status_code == 404
        assert "not found" in resp.json()["detail"].lower()

    def test_instructor_cannot_submit_survey_returns_403(self, consented_instructor_client):
        """Instructors are forbidden from submitting peer surveys (403)."""
        client, headers = consented_instructor_client
        payload = {
            "ratings": [
                {"ratee_member_id": RATEE_B_ID, "percent": 60.0},
                {"ratee_member_id": RATEE_C_ID, "percent": 40.0},
            ]
        }
        resp = client.post(f"/api/v1/teams/{TEAM_ID}/survey", json=payload, headers=headers)
        assert resp.status_code == 403
        assert "instructor" in resp.json()["detail"].lower()

    def test_unauthenticated_post_returns_401(self):
        """Missing Authorization header on POST returns 401."""
        client = TestClient(app)
        payload = {
            "ratings": [
                {"ratee_member_id": RATEE_B_ID, "percent": 100.0},
            ]
        }
        resp = client.post(f"/api/v1/teams/{TEAM_ID}/survey", json=payload)
        assert resp.status_code == 401

    def test_duplicate_submission_without_overwrite_returns_409(self, consented_client):
        """Second submission without overwrite=True returns 409 Conflict."""
        client, headers = consented_client
        payload = {
            "ratings": [
                {"ratee_member_id": RATEE_B_ID, "percent": 60.0},
                {"ratee_member_id": RATEE_C_ID, "percent": 40.0},
            ]
        }
        # First submission
        resp1 = client.post(f"/api/v1/teams/{TEAM_ID}/survey", json=payload, headers=headers)
        assert resp1.status_code == 201

        # Second submission — should conflict
        resp2 = client.post(f"/api/v1/teams/{TEAM_ID}/survey", json=payload, headers=headers)
        assert resp2.status_code == 409
        assert "already been submitted" in resp2.json()["detail"].lower()

    def test_duplicate_submission_with_overwrite_returns_201(self, consented_client):
        """Second submission with overwrite=True replaces prior records (201)."""
        client, headers = consented_client
        payload_v1 = {
            "ratings": [
                {"ratee_member_id": RATEE_B_ID, "percent": 60.0},
                {"ratee_member_id": RATEE_C_ID, "percent": 40.0},
            ]
        }
        resp1 = client.post(f"/api/v1/teams/{TEAM_ID}/survey", json=payload_v1, headers=headers)
        assert resp1.status_code == 201

        payload_v2 = {
            "ratings": [
                {"ratee_member_id": RATEE_B_ID, "percent": 70.0},
                {"ratee_member_id": RATEE_C_ID, "percent": 30.0},
            ],
            "overwrite": True,
        }
        resp2 = client.post(f"/api/v1/teams/{TEAM_ID}/survey", json=payload_v2, headers=headers)
        assert resp2.status_code == 201, resp2.text
        data2 = resp2.json()
        assert abs(data2["total_percent"] - 100.0) < 0.01
        # Verify percents match new values
        percents = {r["ratee_member_id"]: r["percent"] for r in data2["ratings"]}
        assert percents[RATEE_B_ID] == 70.0
        assert percents[RATEE_C_ID] == 30.0

    # --- GET /teams/{team_id}/surveys ---

    def test_get_surveys_returns_submitted_list(self, consented_client):
        """GET /surveys returns SurveyListResponse with all submitted ratings."""
        client, headers = consented_client

        # First submit
        payload = {
            "ratings": [
                {"ratee_member_id": RATEE_B_ID, "percent": 55.0},
                {"ratee_member_id": RATEE_C_ID, "percent": 45.0},
            ]
        }
        client.post(f"/api/v1/teams/{TEAM_ID}/survey", json=payload, headers=headers)

        # Retrieve
        resp = client.get(f"/api/v1/teams/{TEAM_ID}/surveys", headers=headers)
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["team_id"] == TEAM_ID
        assert data["total"] == 2
        assert len(data["surveys"]) == 2

        # Verify record structure
        rec = data["surveys"][0]
        assert "id" in rec
        assert rec["team_id"] == TEAM_ID
        assert rec["rater_member_id"] == RATER_ID
        assert rec["ratee_member_id"] in {RATEE_B_ID, RATEE_C_ID}
        assert 0.0 < rec["percent"] <= 100.0
        assert "submitted_at" in rec

    def test_get_surveys_empty_before_submission(self, consented_client):
        """GET /surveys returns total=0 and empty list before any submission."""
        client, headers = consented_client
        resp = client.get(f"/api/v1/teams/{TEAM_ID}/surveys", headers=headers)
        assert resp.status_code == 200
        data = resp.json()
        assert data["team_id"] == TEAM_ID
        assert data["total"] == 0
        assert data["surveys"] == []

    def test_get_surveys_nonexistent_team_returns_404(self, consented_client):
        """GET /surveys for unknown team returns 404."""
        client, headers = consented_client
        resp = client.get("/api/v1/teams/t_ghost_9999/surveys", headers=headers)
        assert resp.status_code == 404

    def test_unauthenticated_get_returns_401(self):
        """Missing Authorization header on GET returns 401."""
        client = TestClient(app)
        resp = client.get(f"/api/v1/teams/{TEAM_ID}/surveys")
        assert resp.status_code == 401

    # --- Consent enforcement ---

    def test_consent_503_when_db_unavailable(self, student_headers):
        """
        Without the override, require_team_consent returns 503 when get_db yields None.
        This confirms the guard dependency is active on the survey endpoints.
        """
        from app.db.session import get_db

        def override_get_db():
            yield None

        app.dependency_overrides[get_db] = override_get_db
        try:
            client = TestClient(app)
            payload = {
                "ratings": [
                    {"ratee_member_id": RATEE_B_ID, "percent": 60.0},
                    {"ratee_member_id": RATEE_C_ID, "percent": 40.0},
                ]
            }
            resp = client.post(
                f"/api/v1/teams/{TEAM_ID}/survey", json=payload, headers=student_headers
            )
            assert resp.status_code == 503
            assert "database unavailable" in resp.json()["detail"].lower()
        finally:
            app.dependency_overrides.pop(get_db, None)

    # --- Audit log via HTTP ---

    def test_audit_log_recorded_via_endpoint(self, consented_client):
        """Successful POST records PEER_SURVEY_SUBMITTED in audit log."""
        client, headers = consented_client
        audit = get_audit_service()
        audit.clear()

        payload = {
            "ratings": [
                {"ratee_member_id": RATEE_B_ID, "percent": 50.0},
                {"ratee_member_id": RATEE_C_ID, "percent": 50.0},
            ]
        }
        resp = client.post(f"/api/v1/teams/{TEAM_ID}/survey", json=payload, headers=headers)
        assert resp.status_code == 201

        all_logs = audit._in_memory_logs
        survey_logs = [l for l in all_logs if l.action == "PEER_SURVEY_SUBMITTED"]
        assert len(survey_logs) >= 1, (
            f"Expected PEER_SURVEY_SUBMITTED in audit log. Got: {[l.action for l in all_logs]}"
        )
