"""Manual Work Log endpoints (Task 8)."""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.deps import require_instructor, require_team_consent, verify_team_access
from app.db.session import get_db
from app.models.team import Team
from app.schemas.auth import CurrentUser
from app.schemas.work_log import (
    WorkLogCreateRequest,
    WorkLogListResponse,
    WorkLogResponse,
    WorkLogReviewRequest,
    WorkLogStatus,
)
from app.services.work_log_service import (
    WorkLogDuplicateError,
    WorkLogMemberNotFoundError,
    WorkLogNotFoundError,
    WorkLogService,
    WorkLogTeamNotFoundError,
    get_work_log_service,
)

router = APIRouter()


@router.post(
    "/teams/{team_id}/work-logs",
    response_model=WorkLogResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit a manual work log",
    description=(
        "Allows an enrolled student member to submit a non-code contribution work log. "
        "Requires full team consent."
    ),
)
async def submit_work_log(
    team_id: str,
    payload: WorkLogCreateRequest,
    current_user: CurrentUser = Depends(require_team_consent),
    db: Optional[Session] = Depends(get_db),
    work_log_service: WorkLogService = Depends(get_work_log_service),
) -> WorkLogResponse:
    if current_user.is_instructor():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only enrolled student members can submit manual work logs.",
        )
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while submitting manual work log.",
        )

    try:
        record = work_log_service.create_work_log(
            team_id=team_id,
            user_id=current_user.id,
            payload=payload,
            db=db,
        )
        return WorkLogResponse.model_validate(record)
    except WorkLogTeamNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except WorkLogMemberNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except WorkLogDuplicateError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while submitting manual work log.",
        ) from exc


@router.get(
    "/teams/{team_id}/work-logs",
    response_model=WorkLogListResponse,
    summary="List team manual work logs",
)
async def list_team_work_logs(
    team_id: str,
    member_id: Optional[str] = Query(default=None),
    status_filter: Optional[WorkLogStatus] = Query(default=None, alias="status"),
    current_user: CurrentUser = Depends(verify_team_access),
    db: Optional[Session] = Depends(get_db),
    work_log_service: WorkLogService = Depends(get_work_log_service),
) -> WorkLogListResponse:
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while retrieving manual work logs.",
        )

    try:
        records = work_log_service.list_work_logs(
            team_id=team_id,
            db=db,
            member_id=member_id,
            status_filter=status_filter,
        )
        items = [WorkLogResponse.model_validate(r) for r in records]
        return WorkLogListResponse(team_id=team_id, total=len(items), items=items)
    except WorkLogTeamNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while retrieving manual work logs.",
        ) from exc


@router.patch(
    "/teams/{team_id}/work-logs/{log_id}/review",
    response_model=WorkLogResponse,
    summary="Review a manual work log (Instructor only)",
)
async def review_work_log(
    team_id: str,
    log_id: str,
    payload: WorkLogReviewRequest,
    current_user: CurrentUser = Depends(require_instructor),
    db: Optional[Session] = Depends(get_db),
    work_log_service: WorkLogService = Depends(get_work_log_service),
) -> WorkLogResponse:
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while reviewing manual work log.",
        )

    try:
        team = db.query(Team).filter(Team.id == team_id).first()
        if team is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Team '{team_id}' not found.",
            )

        is_owner = team.created_by == current_user.id
        is_managed = (
            team_id in current_user.managed_team_ids
            or "*" in current_user.managed_team_ids
        )
        if not (is_owner or is_managed):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You are not authorized to review work logs for this team.",
            )

        record = work_log_service.review_work_log(
            team_id=team_id,
            log_id=log_id,
            reviewer_id=current_user.id,
            payload=payload,
            db=db,
        )
        return WorkLogResponse.model_validate(record)
    except WorkLogNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except WorkLogTeamNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while reviewing manual work log.",
        ) from exc
