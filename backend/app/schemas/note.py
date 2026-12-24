"""Pydantic schemas for Instructor Notes and Dispute Flags (FairShare Section 6.3 & 7.2)."""

from datetime import datetime
from enum import Enum
from typing import Optional, List
from pydantic import BaseModel, Field, ConfigDict


class NoteKind(str, Enum):
    """Allowed note types from FairShare Section 6.3 and 7.2."""
    INSTRUCTOR_NOTE = "instructor_note"
    DISPUTE = "dispute"


class NoteCreateRequest(BaseModel):
    """Request payload to create an instructor note or dispute flag."""
    kind: NoteKind = Field(
        ...,
        description="Type of note: 'instructor_note' or 'dispute'",
        examples=["instructor_note", "dispute"],
    )
    body: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Detailed text of the instructor note or dispute explanation.",
    )
    member_id: Optional[str] = Field(
        default=None,
        description="Optional team member ID if this note or dispute targets a specific individual.",
    )


class NoteResponse(BaseModel):
    """Response model for an instructor note or dispute record."""
    model_config = ConfigDict(from_attributes=True)

    id: str
    team_id: str
    author_id: str
    member_id: Optional[str] = None
    kind: str
    body: str
    created_at: datetime


class NoteListResponse(BaseModel):
    """Response model listing all notes for a team."""
    team_id: str
    total: int
    notes: List[NoteResponse]
