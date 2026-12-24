"""Tests for FairShare Task B3: PDF & CSV Report Export (Section 6.3 & 6.4).

Verifies:
  1. Successful PDF report export (200 OK, application/pdf, Content-Disposition header, valid PDF-1.4).
  2. Successful CSV report export (200 OK, text/csv, Content-Disposition header, valid RFC 4180 CSV).
  3. Invalid format rejection (400 Bad Request).
  4. Unauthenticated request rejection (401 Unauthorized).
  5. Unauthorized team access (403 Forbidden for student accessing unassigned team).
  6. Missing team consent rejection (403/503 from consent guard).
  7. Missing results handling (404 Not Found when no analysis exists for team).
  8. Missing team handling (404 Not Found when team does not exist).
  9. Correct Content-Type and Content-Disposition download headers for both formats.
  10. Audit logging verification (REPORT_EXPORTED action logged with actor, team, format).
  11. Cross-team data isolation (student cannot export another team's report).
  12. Service-level unit tests for CSV and PDF generation (including empty/insufficient_data handling).
"""

import csv
import io
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.api.deps import require_team_consent
from app.core.security import create_access_token
from app.schemas.auth import CurrentUser
from app.schemas.aiml_contract import (
    AIMLAnalysisResponse,
    MemberScoreReport,
    FacetScores,
    EvidenceItem,
    ImbalanceAssessment,
)
from app.services.aiml.service import (
    save_cached_analysis,
    invalidate_cached_analysis,
)
from app.services.report_service import get_report_service
from app.services.audit_service import get_audit_service


# ---------------------------------------------------------------------------
# Test Constants & Fixtures
# ---------------------------------------------------------------------------

TEAM_ID = "t_report_test_001"
OTHER_TEAM_ID = "t_other_team_999"
STUDENT_USER_ID = "usr_student_reporter"
INSTRUCTOR_USER_ID = "usr_prof_reporter"


def create_sample_analysis(team_id: str = TEAM_ID) -> AIMLAnalysisResponse:
    """Generate a realistic Section 6.4 compliant analysis response for tests."""
    return AIMLAnalysisResponse(
        team_id=team_id,
        model_version="net-1.0",
        as_of="2026-11-22",
        members=[
            MemberScoreReport(
                member_id="mem_alice",
                share=0.55,
                facets=FacetScores(code=0.60, review=0.50, testing=0.55, docs=0.40, coordination=0.65),
                flags=["split_commits"],
                evidence=[
                    EvidenceItem(commit="a1b2c3d4", reason="Implemented core REST endpoints and caching"),
                    EvidenceItem(commit="e5f6a7b8", reason="Authored 14 integration test cases"),
                ],
            ),
            MemberScoreReport(
                member_id="mem_bob",
                share=0.45,
                facets=FacetScores(code=0.40, review=0.50, testing=0.45, docs=0.60, coordination=0.35),
                flags=[],
                evidence=[
                    EvidenceItem(commit="c9d0e1f2", reason="Refactored database models and migrations"),
                ],
            ),
        ],
        imbalance=ImbalanceAssessment(gini=0.10, label="balanced"),
        warnings=[],
    )


@pytest.fixture(autouse=True)
def clean_report_state():
    """Ensure clean filesystem cache and audit logs for each test."""
    report_svc = get_report_service()
    report_svc.register_in_memory_team(TEAM_ID)
    report_svc.register_in_memory_team(OTHER_TEAM_ID)

    audit_svc = get_audit_service()
    audit_svc.clear()

    # Clear cached files
    invalidate_cached_analysis(TEAM_ID)
    invalidate_cached_analysis(OTHER_TEAM_ID)
    yield
    invalidate_cached_analysis(TEAM_ID)
    invalidate_cached_analysis(OTHER_TEAM_ID)
    audit_svc.clear()


@pytest.fixture
def student_headers() -> dict:
    token = create_access_token(
        subject=STUDENT_USER_ID,
        role="student",
        github_login="student_reporter",
        team_ids=[TEAM_ID, "t_001", "t_sample_001"],
    )
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def instructor_headers() -> dict:
    token = create_access_token(
        subject=INSTRUCTOR_USER_ID,
        role="instructor",
        github_login="prof_reporter",
        managed_team_ids=[TEAM_ID, OTHER_TEAM_ID, "t_001", "t_sample_001"],
    )
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def consented_client(student_headers: dict) -> TestClient:
    """TestClient with require_team_consent and get_db overridden for offline test isolation."""
    from app.db.session import get_db

    async def _mock_consent() -> CurrentUser:
        return CurrentUser(
            id=STUDENT_USER_ID,
            github_login="student_reporter",
            role="student",
            team_ids=[TEAM_ID, "t_001", "t_sample_001"],
            managed_team_ids=[],
        )

    def _mock_db():
        yield None

    app.dependency_overrides[require_team_consent] = _mock_consent
    app.dependency_overrides[get_db] = _mock_db
    client = TestClient(app)
    yield client, student_headers
    app.dependency_overrides.pop(require_team_consent, None)
    app.dependency_overrides.pop(get_db, None)


# ==============================================================================
# 1. Service-Level Unit Tests
# ==============================================================================

class TestReportServiceUnit:
    """Unit tests for ReportService CSV and PDF export generation."""

    def test_export_csv_structure_and_escaping(self):
        """CSV export outputs correct headers, escaped fields, and member rows."""
        report_svc = get_report_service()
        analysis = create_sample_analysis(TEAM_ID)
        csv_text = report_svc.export_csv(analysis)

        reader = list(csv.reader(io.StringIO(csv_text)))
        assert len(reader) == 3  # Header + 2 members

        headers = reader[0]
        assert "team_id" in headers
        assert "member_id" in headers
        assert "share_percent" in headers
        assert "code_facet" in headers
        assert "imbalance_gini" in headers
        assert "top_evidence" in headers

        row_alice = reader[1]
        assert row_alice[0] == TEAM_ID
        assert row_alice[6] == "mem_alice"
        assert row_alice[7] == "55.0%"
        assert row_alice[13] == "split_commits"
        assert "a1b2c3d4" in row_alice[15]

    def test_export_csv_insufficient_data_empty_members(self):
        """CSV export gracefully handles teams with 0 members and warnings."""
        report_svc = get_report_service()
        analysis = AIMLAnalysisResponse(
            team_id=TEAM_ID,
            model_version="lite-0.1",
            as_of="2026-11-22",
            members=[],
            imbalance=ImbalanceAssessment(gini=0.0, label="balanced"),
            warnings=["insufficient_data"],
        )
        csv_text = report_svc.export_csv(analysis)
        reader = list(csv.reader(io.StringIO(csv_text)))
        assert len(reader) == 2  # Header + summary row
        assert reader[1][0] == TEAM_ID
        assert "insufficient_data" in reader[1][5]
        assert reader[1][6] == "none"

    def test_export_pdf_valid_binary_structure(self):
        """PDF export produces a valid PDF-1.4 binary stream with header and trailer."""
        report_svc = get_report_service()
        analysis = create_sample_analysis(TEAM_ID)
        pdf_bytes = report_svc.export_pdf(analysis)

        assert isinstance(pdf_bytes, bytes)
        assert len(pdf_bytes) > 500
        assert pdf_bytes.startswith(b"%PDF-1.4")
        assert b"%%EOF" in pdf_bytes
        # Text markers present in stream
        assert b"FAIRSHARE CONTRIBUTION REPORT" in pdf_bytes
        assert TEAM_ID.encode("latin1") in pdf_bytes
        assert b"mem_alice" in pdf_bytes

    def test_export_pdf_empty_members_handling(self):
        """PDF export renders clean document when team has no member records."""
        report_svc = get_report_service()
        analysis = AIMLAnalysisResponse(
            team_id=TEAM_ID,
            model_version="lite-0.1",
            as_of="2026-11-22",
            members=[],
            imbalance=ImbalanceAssessment(gini=0.0, label="balanced"),
            warnings=["insufficient_data"],
        )
        pdf_bytes = report_svc.export_pdf(analysis)
        assert pdf_bytes.startswith(b"%PDF-1.4")
        assert b"No member contribution data available" in pdf_bytes


# ==============================================================================
# 2. HTTP Endpoint Tests
# ==============================================================================

class TestReportExportEndpoints:
    """HTTP integration tests for GET /api/v1/teams/{team_id}/report."""

    def test_export_pdf_success(self, consented_client):
        """Successful PDF export returns 200, application/pdf, and Content-Disposition."""
        client, headers = consented_client
        save_cached_analysis(TEAM_ID, create_sample_analysis(TEAM_ID))

        resp = client.get(f"/api/v1/teams/{TEAM_ID}/report?format=pdf", headers=headers)
        assert resp.status_code == 200
        assert resp.headers["Content-Type"] == "application/pdf"
        assert f'filename="fairshare_report_{TEAM_ID}.pdf"' in resp.headers["Content-Disposition"]
        assert resp.content.startswith(b"%PDF-1.4")

    def test_export_pdf_default_format(self, consented_client):
        """Omitting ?format= defaults to PDF export."""
        client, headers = consented_client
        save_cached_analysis(TEAM_ID, create_sample_analysis(TEAM_ID))

        resp = client.get(f"/api/v1/teams/{TEAM_ID}/report", headers=headers)
        assert resp.status_code == 200
        assert resp.headers["Content-Type"] == "application/pdf"
        assert resp.content.startswith(b"%PDF-1.4")

    def test_export_csv_success(self, consented_client):
        """Successful CSV export returns 200, text/csv, and Content-Disposition."""
        client, headers = consented_client
        save_cached_analysis(TEAM_ID, create_sample_analysis(TEAM_ID))

        resp = client.get(f"/api/v1/teams/{TEAM_ID}/report?format=csv", headers=headers)
        assert resp.status_code == 200
        assert "text/csv" in resp.headers["Content-Type"]
        assert f'filename="fairshare_report_{TEAM_ID}.csv"' in resp.headers["Content-Disposition"]

        # Parse downloaded text
        lines = resp.text.strip().splitlines()
        assert len(lines) >= 2
        assert "team_id,model_version" in lines[0]
        assert TEAM_ID in lines[1]

    def test_invalid_format_returns_400(self, consented_client):
        """Unsupported format query parameter returns 400 Bad Request."""
        client, headers = consented_client
        save_cached_analysis(TEAM_ID, create_sample_analysis(TEAM_ID))

        for bad_fmt in ["json", "xlsx", "xml", "txt", ""]:
            resp = client.get(f"/api/v1/teams/{TEAM_ID}/report?format={bad_fmt}", headers=headers)
            assert resp.status_code == 400
            assert "Unsupported format" in resp.json()["detail"]

    def test_unauthenticated_request_returns_401(self):
        """Request without Authorization header returns 401 Unauthorized."""
        client = TestClient(app)
        resp = client.get(f"/api/v1/teams/{TEAM_ID}/report?format=pdf")
        assert resp.status_code == 401

    def test_unauthorized_student_access_returns_403(self):
        """Student cannot access report for a team they do not belong to."""
        # Token for a team other than OTHER_TEAM_ID
        unauthorized_token = create_access_token(
            subject="usr_intruder",
            role="student",
            team_ids=["t_some_other_team"],
        )
        headers = {"Authorization": f"Bearer {unauthorized_token}"}
        client = TestClient(app)

        resp = client.get(f"/api/v1/teams/{TEAM_ID}/report?format=pdf", headers=headers)
        assert resp.status_code == 403
        assert "only authorized to access their own team" in resp.json()["detail"].lower()

    def test_missing_results_returns_404(self, consented_client):
        """When team exists but no analysis results exist, returns 404."""
        client, headers = consented_client
        # Ensure no cache exists
        invalidate_cached_analysis(TEAM_ID)

        resp = client.get(f"/api/v1/teams/{TEAM_ID}/report?format=pdf", headers=headers)
        assert resp.status_code == 404
        assert "No analysis results available" in resp.json()["detail"]

    def test_missing_team_returns_404(self, consented_client):
        """Non-existent team returns 404 Not Found."""
        client, headers = consented_client
        resp = client.get("/api/v1/teams/t_completely_unknown_99999/report?format=pdf", headers=headers)
        assert resp.status_code == 404

    def test_audit_logging_on_export(self, consented_client):
        """Report export records REPORT_EXPORTED entry in the audit logging system."""
        client, headers = consented_client
        audit_svc = get_audit_service()
        audit_svc.clear()

        save_cached_analysis(TEAM_ID, create_sample_analysis(TEAM_ID))

        # 1. Export PDF
        resp_pdf = client.get(f"/api/v1/teams/{TEAM_ID}/report?format=pdf", headers=headers)
        assert resp_pdf.status_code == 200

        # Check audit log for PDF
        logs_pdf = [l for l in audit_svc._in_memory_logs if l.action == "REPORT_EXPORTED" and l.details.get("format") == "pdf"]
        assert len(logs_pdf) == 1
        assert logs_pdf[0].actor_id == STUDENT_USER_ID
        assert logs_pdf[0].target == f"team:{TEAM_ID}:report:pdf"
        assert logs_pdf[0].details["team_id"] == TEAM_ID

        # 2. Export CSV
        resp_csv = client.get(f"/api/v1/teams/{TEAM_ID}/report?format=csv", headers=headers)
        assert resp_csv.status_code == 200

        logs_csv = [l for l in audit_svc._in_memory_logs if l.action == "REPORT_EXPORTED" and l.details.get("format") == "csv"]
        assert len(logs_csv) == 1
        assert logs_csv[0].target == f"team:{TEAM_ID}:report:csv"

    def test_cross_team_data_isolation(self, consented_client):
        """Data from Team A is never leaked when requesting Team B."""
        client, headers = consented_client
        save_cached_analysis(TEAM_ID, create_sample_analysis(TEAM_ID))

        # Analysis for OTHER_TEAM_ID
        other_analysis = create_sample_analysis(OTHER_TEAM_ID)
        other_analysis.members[0].member_id = "mem_secret_agent"
        save_cached_analysis(OTHER_TEAM_ID, other_analysis)

        # Student gets TEAM_ID report
        resp_csv = client.get(f"/api/v1/teams/{TEAM_ID}/report?format=csv", headers=headers)
        assert resp_csv.status_code == 200
        assert "mem_secret_agent" not in resp_csv.text
        assert TEAM_ID in resp_csv.text

    def test_consent_dependency_guard_enforced(self, student_headers):
        """Without mock consent override, missing DB or unconsented team returns 503/403."""
        from app.db.session import get_db

        def override_no_db():
            yield None

        app.dependency_overrides[get_db] = override_no_db
        try:
            client = TestClient(app)
            resp = client.get(f"/api/v1/teams/{TEAM_ID}/report?format=pdf", headers=student_headers)
            assert resp.status_code == 503
            assert "database unavailable" in resp.json()["detail"].lower()
        finally:
            app.dependency_overrides.pop(get_db, None)
