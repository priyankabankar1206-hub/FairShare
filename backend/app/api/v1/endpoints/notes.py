"""Instructor Notes and Dispute endpoints (FairShare Section 6.3 & 7.2).

Endpoints:
  POST /teams/{team_id}/notes  — Create an instructor note or dispute flag (Instructor only)
  GET  /teams/{team_id}/notes  — Retrieve all notes for a team (Authorized team members and instructors)
"""

from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import require_instructor, verify_team_access
from app.db.session import get_db
from app.schemas.auth import CurrentUser
from app.schemas.note import NoteCreateRequest, NoteResponse
from app.services.note_service import get_note_service, NoteService

router = APIRouter()


@router.post(
    "/teams/{team_id}/notes",
    response_model=NoteResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Add an instructor note or flag a dispute",
    description=(
        "Records an instructor note or score dispute flag on a team or specific member. "
        "Only authorized instructors assigned to the team can create notes. "
        "Action is logged in the audit trail. (Section 6.3 & 6.6)"
    ),
)
async def create_team_note(
    team_id: str,
    payload: NoteCreateRequest,
    current_user: CurrentUser = Depends(require_instructor),
    note_service: NoteService = Depends(get_note_service),
    db: Optional[Session] = Depends(get_db),
) -> NoteResponse:
    """Create an instructor note or dispute flag."""
    # Verify instructor is assigned to this team
    if (
        team_id not in current_user.managed_team_ids
        and "*" not in current_user.managed_team_ids
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Forbidden: Instructor '{current_user.id}' is not assigned to manage team '{team_id}'. "
                f"Assigned teams: {current_user.managed_team_ids}"
            ),
        )

    try:
        note = note_service.create_note(
            team_id=team_id,
            author_id=current_user.id,
            kind=payload.kind.value,
            body=payload.body,
            member_id=payload.member_id,
            db=db,
        )
        return note

    except ValueError as exc:
        err_msg = str(exc)
        if err_msg.startswith("team_not_found"):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Team '{team_id}' not found.",
            ) from exc

        if err_msg.startswith("member_not_found"):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Member '{payload.member_id}' is not registered in team '{team_id}'.",
            ) from exc

        if err_msg.startswith("invalid_kind") or err_msg.startswith("empty_body"):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=err_msg,
            ) from exc

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=err_msg,
        ) from exc


@router.get(
    "/teams/{team_id}/notes",
    response_model=List[NoteResponse],
    status_code=status.HTTP_200_OK,
    summary="List all notes and disputes for a team",
    description=(
        "Retrieves all instructor notes and disputes for the specified team, "
        "ordered from newest to oldest. Enforces team-level authorization. (Section 6.3 & 6.6)"
    ),
)
async def list_team_notes(
    team_id: str,
    current_user: CurrentUser = Depends(verify_team_access),
    note_service: NoteService = Depends(get_note_service),
    db: Optional[Session] = Depends(get_db),
) -> List[NoteResponse]:
    """Retrieve all notes and disputes for a team."""
    try:
        notes = note_service.get_notes(team_id=team_id, db=db)
        return notes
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
