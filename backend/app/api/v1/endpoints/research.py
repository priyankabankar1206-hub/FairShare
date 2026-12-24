"""Anonymized Research Export endpoints (Task 9)."""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.deps import require_instructor
from app.db.session import get_db
from app.schemas.auth import CurrentUser
from app.services.research_export_service import (
    ResearchConsentError,
    ResearchExportService,
    ResearchTeamNotFoundError,
    ResearchUnauthorizedError,
    get_research_export_service,
)

router = APIRouter()


@router.get(
    "/research/export",
    summary="Export anonymized research dataset",
    description=(
        "Exports anonymized team contribution, survey, and manual work-log data "
        "for consented teams owned or managed by the authenticated instructor."
    ),
)
async def export_research_data(
    format: str = Query(default="json", description="Export format: json or csv"),
    team_id: Optional[str] = Query(default=None, description="Optional team_id filter"),
    current_user: CurrentUser = Depends(require_instructor),
    db: Optional[Session] = Depends(get_db),
    export_service: ResearchExportService = Depends(get_research_export_service),
) -> Response:
    fmt = format.strip().lower()
    if fmt not in {"json", "csv"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid export format '{format}'. Supported formats: json, csv.",
        )

    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while exporting research data.",
        )

    try:
        if fmt == "json":
            content, team_count = export_service.export_json(
                current_user=current_user,
                db=db,
                team_id=team_id,
            )
            media_type = "application/json"
            filename = "fairshare_research_export.json"
        else:
            content, team_count = export_service.export_csv(
                current_user=current_user,
                db=db,
                team_id=team_id,
            )
            media_type = "text/csv; charset=utf-8"
            filename = "fairshare_research_export.csv"
    except ResearchTeamNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (ResearchUnauthorizedError, ResearchConsentError) as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while exporting research data.",
        ) from exc

    export_service.record_export_audit(
        actor_id=current_user.id,
        export_format=fmt,
        exported_team_count=team_count,
    )

    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
