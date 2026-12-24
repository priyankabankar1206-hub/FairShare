"""Report Export endpoints (FairShare Section 6.3 & 6.4).

Endpoints:
  GET /teams/{team_id}/report  — Export team contribution analysis report in PDF or CSV format.
"""

from typing import Optional
from fastapi import APIRouter, Depends, Query, HTTPException, status, Response
from sqlalchemy.orm import Session

from app.api.deps import require_team_consent
from app.db.session import get_db
from app.schemas.auth import CurrentUser
from app.services.report_service import get_report_service, ReportService
from app.services.audit_service import get_audit_service, AuditLogService

router = APIRouter()


@router.get(
    "/teams/{team_id}/report",
    summary="Export team contribution report",
    description=(
        "Exports the latest standardized contribution analysis report for a team in either PDF or CSV format. "
        "Requires authentication, team access authorization, and team consent (Section 4 & 7.2). "
        "Action is recorded in the audit log (Section 6.6). "
        "Supported formats: 'pdf' (default) and 'csv'."
    ),
    responses={
        200: {
            "description": "Downloadable report file (PDF or CSV)",
            "content": {
                "application/pdf": {},
                "text/csv": {},
            },
        },
        400: {"description": "Invalid format requested"},
        401: {"description": "Authentication required"},
        403: {"description": "Access forbidden or missing team consent"},
        404: {"description": "Team or analysis results not found"},
    },
)
async def export_team_report(
    team_id: str,
    format: str = Query(default="pdf", description="Export format: 'pdf' or 'csv'"),
    current_user: CurrentUser = Depends(require_team_consent),
    report_service: ReportService = Depends(get_report_service),
    audit_service: AuditLogService = Depends(get_audit_service),
    db: Optional[Session] = Depends(get_db),
) -> Response:
    """Export team contribution analysis report in PDF or CSV format."""
    normalized_format = format.lower().strip()
    if normalized_format not in {"pdf", "csv"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported format '{format}'. Supported formats are 'pdf' and 'csv'.",
        )

    # 1. Retrieve standardized Section 6.4 analysis results
    try:
        analysis = report_service.get_analysis_results(team_id=team_id, db=db)
    except ValueError as exc:
        err_msg = str(exc)
        if err_msg.startswith("team_not_found"):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Team '{team_id}' not found.",
            ) from exc
        if err_msg.startswith("no_analysis_results"):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No analysis results available for team '{team_id}'.",
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=err_msg,
        ) from exc

    # 2. Record export action in audit log (Section 6.6)
    audit_service.log_action(
        actor_id=current_user.id,
        action="REPORT_EXPORTED",
        target=f"team:{team_id}:report:{normalized_format}",
        details={
            "team_id": team_id,
            "format": normalized_format,
            "model_version": analysis.model_version,
            "as_of": analysis.as_of,
        },
    )

    # 3. Generate file content based on requested format
    filename = f"fairshare_report_{team_id}.{normalized_format}"

    if normalized_format == "pdf":
        pdf_bytes = report_service.export_pdf(analysis)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Content-Type": "application/pdf",
            },
        )

    # CSV export
    csv_text = report_service.export_csv(analysis)
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Content-Type": "text/csv; charset=utf-8",
        },
    )
