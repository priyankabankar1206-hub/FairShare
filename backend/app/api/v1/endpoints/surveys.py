"""Peer Contribution Survey endpoints (FairShare Section 4, 6.3 & 7.2).

Endpoints:
  POST /teams/{team_id}/survey   — Submit peer contribution ratings (Students only, consent required)
  GET  /teams/{team_id}/surveys  — Retrieve all submitted peer ratings for a team (consent required)
"""

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import require_team_consent, verify_team_access
from app.db.session import get_db
from app.schemas.auth import CurrentUser
from app.schemas.survey import (
    SurveySubmissionRequest,
    SurveySubmissionResponse,
    SurveyListResponse,
)
from app.services.survey_service import get_survey_service, SurveyService

router = APIRouter()


@router.post(
    "/teams/{team_id}/survey",
    response_model=SurveySubmissionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit peer contribution survey",
    description=(
        "Submit peer contribution percentages for all teammates. "
        "All percentages must sum to exactly 100.0%. "
        "Only enrolled students may submit; instructors are not permitted. "
        "Requires all team members to have recorded consent (Section 4 & 7.2). "
        "Returns 409 Conflict if a submission already exists for this rater "
        "unless overwrite=true is supplied in the request body. (Section 6.3 & 6.6)"
    ),
)
async def submit_peer_survey(
    team_id: str,
    payload: SurveySubmissionRequest,
    current_user: CurrentUser = Depends(require_team_consent),
    survey_service: SurveyService = Depends(get_survey_service),
    db: Optional[Session] = Depends(get_db),
) -> SurveySubmissionResponse:
    """Submit peer contribution ratings for teammates."""
    # Only students may submit surveys; instructors cannot submit peer ratings
    if current_user.is_instructor():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Forbidden: Instructors cannot submit peer surveys. "
                f"Only enrolled students may rate their teammates."
            ),
        )

    try:
        result = survey_service.submit_survey(
            team_id=team_id,
            rater_user_id=current_user.id,
            ratings=payload.ratings,
            overwrite=payload.overwrite or False,
            db=db,
        )
        return result

    except ValueError as exc:
        err_msg = str(exc)

        if err_msg.startswith("team_not_found"):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Team '{team_id}' not found.",
            ) from exc

        if err_msg.startswith("duplicate_submission"):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Conflict: Peer survey has already been submitted by '{current_user.id}' "
                    f"for team '{team_id}'. Pass overwrite=true to replace the existing submission."
                ),
            ) from exc

        if err_msg.startswith(
            ("invalid_sum", "invalid_percent", "self_rating_prohibited",
             "rater_not_found", "ratee_not_found", "empty_ratings")
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=err_msg,
            ) from exc

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=err_msg,
        ) from exc


@router.get(
    "/teams/{team_id}/surveys",
    response_model=SurveyListResponse,
    status_code=status.HTTP_200_OK,
    summary="List all peer surveys for a team",
    description=(
        "Retrieves all submitted peer contribution ratings for the specified team, "
        "ordered from newest to oldest. "
        "Requires all team members to have recorded consent (Section 4 & 7.2). "
        "Both students (own team) and instructors (assigned teams) may retrieve surveys. (Section 6.3)"
    ),
)
async def list_peer_surveys(
    team_id: str,
    current_user: CurrentUser = Depends(require_team_consent),
    survey_service: SurveyService = Depends(get_survey_service),
    db: Optional[Session] = Depends(get_db),
) -> SurveyListResponse:
    """Retrieve all peer survey records for a team."""
    try:
        surveys = survey_service.get_surveys(team_id=team_id, db=db)
        return SurveyListResponse(
            team_id=team_id,
            total=len(surveys),
            surveys=surveys,
        )

    except ValueError as exc:
        err_msg = str(exc)
        if err_msg.startswith("team_not_found"):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Team '{team_id}' not found.",
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=err_msg,
        ) from exc
