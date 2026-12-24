"""Tests for FairShare Task B1: Instructor Notes & Disputes (Section 6.3 & 7.2).

Verifies:
  1. Successful instructor note creation.
  2. Successful dispute flag creation with member_id.
  3. Retrieval of team notes in reverse-chronological order.
  4. Team authorization: Students can read their own team's notes.
  5. Role restriction: Students cannot create notes (403 Forbidden).
  6. Class assignment: Instructors cannot access unassigned teams (403 Forbidden).
  7. Authentication: Unauthenticated requests return 401 Unauthorized.
  8. Validation: Invalid note kinds return 422 Unprocessable Content.
  9. Validation: Empty or whitespace-only bodies return 422.
  10. Validation: Non-existent team returns 404 Not Found.
  11. Validation: Member ID not in team returns 422.
  12. Audit Logging: Creation of notes and disputes is recorded in the audit trail.
"""

import pytest
from fastapi.testclient import TestClient

from app.core.security import create_access_token
from app.services.note_service import get_note_service
from app.services.audit_service import get_audit_service


@pytest.fixture(autouse=True)
def clean_notes_state():
    """Clear in-memory notes and audit logs before each test."""
    note_service = get_note_service()
    note_service.clear()
    audit_service = get_audit_service()
    audit_service.clear()
    yield
    note_service.clear()
    audit_service.clear()


# ==============================================================================
# 1. Successful Creation & Retrieval
# ==============================================================================

def test_create_instructor_note_success(client: TestClient, instructor_headers: dict):
    """Authorized instructor can create a team-wide note."""
    payload = {
        "kind": "instructor_note",
        "body": "Midterm progress is on track. Good collaboration observed.",
    }
    resp = client.post("/api/v1/teams/t_sample_001/notes", json=payload, headers=instructor_headers)
    assert resp.status_code == 201

    data = resp.json()
    assert data["id"].startswith("not_")
    assert data["team_id"] == "t_sample_001"
    assert data["author_id"] == "usr_prof_smith"
    assert data["kind"] == "instructor_note"
    assert data["body"] == "Midterm progress is on track. Good collaboration observed."
    assert data["member_id"] is None
    assert "created_at" in data


def test_create_dispute_flag_with_member_success(client: TestClient, instructor_headers: dict):
    """Authorized instructor can flag a contribution dispute targeting a specific member."""
    payload = {
        "kind": "dispute",
        "body": "Student reported that commits authored under alias 'alice_work' belong to alice_dev.",
        "member_id": "usr_alice",
    }
    resp = client.post("/api/v1/teams/t_sample_001/notes", json=payload, headers=instructor_headers)
    assert resp.status_code == 201

    data = resp.json()
    assert data["id"].startswith("not_")
    assert data["team_id"] == "t_sample_001"
    assert data["author_id"] == "usr_prof_smith"
    assert data["kind"] == "dispute"
    assert data["member_id"] == "usr_alice"
    assert "alice_work" in data["body"]


def test_retrieve_team_notes_order(client: TestClient, instructor_headers: dict):
    """GET returns all notes for the team ordered newest to oldest."""
    # Create first note
    client.post(
        "/api/v1/teams/t_sample_001/notes",
        json={"kind": "instructor_note", "body": "Note 1: Initial review."},
        headers=instructor_headers,
    )
    # Create second note
    client.post(
        "/api/v1/teams/t_sample_001/notes",
        json={"kind": "dispute", "body": "Note 2: Follow-up dispute.", "member_id": "usr_alice"},
        headers=instructor_headers,
    )

    resp = client.get("/api/v1/teams/t_sample_001/notes", headers=instructor_headers)
    assert resp.status_code == 200

    notes = resp.json()
    assert len(notes) == 2
    # Newest note (Note 2) should be first
    assert notes[0]["body"] == "Note 2: Follow-up dispute."
    assert notes[1]["body"] == "Note 1: Initial review."


def test_student_can_read_own_team_notes(client: TestClient, student_headers: dict, instructor_headers: dict):
    """Enrolled student can view notes for their own team."""
    # Instructor adds a note
    client.post(
        "/api/v1/teams/t_sample_001/notes",
        json={"kind": "instructor_note", "body": "Classroom announcement for team."},
        headers=instructor_headers,
    )

    # Student reads notes for team they belong to
    resp = client.get("/api/v1/teams/t_sample_001/notes", headers=student_headers)
    assert resp.status_code == 200
    assert len(resp.json()) == 1
    assert resp.json()[0]["body"] == "Classroom announcement for team."


# ==============================================================================
# 2. Authorization & Role Checks
# ==============================================================================

def test_student_cannot_create_note(client: TestClient, student_headers: dict):
    """Students are strictly forbidden from creating instructor notes or disputes."""
    payload = {
        "kind": "instructor_note",
        "body": "Attempting to create note as student.",
    }
    resp = client.post("/api/v1/teams/t_sample_001/notes", json=payload, headers=student_headers)
    assert resp.status_code == 403
    assert "instructor" in resp.json()["detail"].lower()


def test_instructor_cannot_access_unassigned_team(client: TestClient, instructor_headers: dict):
    """Instructor cannot create or read notes for a team they do not manage."""
    payload = {
        "kind": "instructor_note",
        "body": "Attempting to note an unassigned team.",
    }
    # POST to unassigned team
    post_resp = client.post("/api/v1/teams/t_unassigned_999/notes", json=payload, headers=instructor_headers)
    assert post_resp.status_code == 403
    assert "not assigned to manage team" in post_resp.json()["detail"]

    # GET from unassigned team
    get_resp = client.get("/api/v1/teams/t_unassigned_999/notes", headers=instructor_headers)
    assert get_resp.status_code == 403
    assert "not assigned to manage team" in get_resp.json()["detail"]


def test_unauthenticated_requests_rejected(client: TestClient):
    """Missing Authorization header returns 401."""
    post_resp = client.post(
        "/api/v1/teams/t_sample_001/notes",
        json={"kind": "instructor_note", "body": "No auth"},
    )
    assert post_resp.status_code == 401

    get_resp = client.get("/api/v1/teams/t_sample_001/notes")
    assert get_resp.status_code == 401


# ==============================================================================
# 3. Input Validation
# ==============================================================================

def test_invalid_note_kind_rejected(client: TestClient, instructor_headers: dict):
    """Note kinds other than 'instructor_note' or 'dispute' are rejected with 422."""
    payload = {
        "kind": "peer_review",  # Invalid kind
        "body": "This kind is not supported.",
    }
    resp = client.post("/api/v1/teams/t_sample_001/notes", json=payload, headers=instructor_headers)
    assert resp.status_code == 422


def test_empty_note_body_rejected(client: TestClient, instructor_headers: dict):
    """Empty or whitespace-only bodies are rejected with 422."""
    # Empty string
    resp1 = client.post(
        "/api/v1/teams/t_sample_001/notes",
        json={"kind": "instructor_note", "body": ""},
        headers=instructor_headers,
    )
    assert resp1.status_code == 422

    # Whitespace only
    resp2 = client.post(
        "/api/v1/teams/t_sample_001/notes",
        json={"kind": "instructor_note", "body": "   "},
        headers=instructor_headers,
    )
    assert resp2.status_code == 422


def test_invalid_team_id_rejected(client: TestClient):
    """Creating note for non-existent team returns 404 Not Found."""
    # Wildcard instructor token (can access all teams, but team must exist)
    wildcard_token = create_access_token(
        subject="usr_admin_prof",
        role="instructor",
        managed_team_ids=["*"],
    )
    headers = {"Authorization": f"Bearer {wildcard_token}"}

    payload = {
        "kind": "instructor_note",
        "body": "Note for non-existent team.",
    }
    resp = client.post("/api/v1/teams/t_nonexistent_9999/notes", json=payload, headers=headers)
    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"].lower()


def test_invalid_member_id_rejected(client: TestClient, instructor_headers: dict):
    """Specifying a member_id not registered in the team returns 422."""
    payload = {
        "kind": "dispute",
        "body": "Dispute on a member not in this team.",
        "member_id": "usr_stranger_from_another_class",
    }
    resp = client.post("/api/v1/teams/t_sample_001/notes", json=payload, headers=instructor_headers)
    assert resp.status_code == 422
    assert "not registered in team" in resp.json()["detail"]


# ==============================================================================
# 4. Audit Trail Verification (Section 6.6)
# ==============================================================================

def test_audit_logging_on_note_and_dispute(client: TestClient, instructor_headers: dict):
    """Creating notes and disputes records entries in the audit logging system."""
    audit_service = get_audit_service()

    # 1. Create instructor note
    resp1 = client.post(
        "/api/v1/teams/t_sample_001/notes",
        json={"kind": "instructor_note", "body": "Testing audit log for note."},
        headers=instructor_headers,
    )
    assert resp1.status_code == 201
    note1_id = resp1.json()["id"]

    logs1 = audit_service.get_logs_for_target(f"team:t_sample_001:note:{note1_id}")
    assert len(logs1) == 1
    assert logs1[0].actor_id == "usr_prof_smith"
    assert logs1[0].action == "INSTRUCTOR_NOTE_CREATED"
    assert logs1[0].details["kind"] == "instructor_note"

    # 2. Create dispute flag
    resp2 = client.post(
        "/api/v1/teams/t_sample_001/notes",
        json={"kind": "dispute", "body": "Testing audit log for dispute.", "member_id": "usr_alice"},
        headers=instructor_headers,
    )
    assert resp2.status_code == 201
    note2_id = resp2.json()["id"]

    logs2 = audit_service.get_logs_for_target(f"team:t_sample_001:note:{note2_id}")
    assert len(logs2) == 1
    assert logs2[0].actor_id == "usr_prof_smith"
    assert logs2[0].action == "DISPUTE_FLAGGED"
    assert logs2[0].details["kind"] == "dispute"
    assert logs2[0].details["member_id"] == "usr_alice"
