"""Pydantic schemas for Peer Contribution Survey (FairShare Section 4, 6.3 & 7.2)."""

from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, Field, ConfigDict, field_validator


class PeerRatingItem(BaseModel):
    """Individual peer contribution rating for a teammate."""
    ratee_member_id: str = Field(
        ...,
        min_length=1,
        description="Target teammate's member ID or user ID.",
    )
    percent: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Peer-estimated contribution percentage (0.0 to 100.0).",
    )


class SurveySubmissionRequest(BaseModel):
    """Payload to submit peer contribution ratings for teammates."""
    ratings: List[PeerRatingItem] = Field(
        ...,
        min_length=1,
        description="List of ratings for teammates. Sum must equal exactly 100.0%.",
    )
    overwrite: Optional[bool] = Field(
        default=False,
        description="Whether to overwrite a previous survey submission from this rater.",
    )

    @field_validator("ratings")
    @classmethod
    def validate_no_duplicate_ratees(cls, v: List[PeerRatingItem]) -> List[PeerRatingItem]:
        ratee_ids = [r.ratee_member_id.strip() for r in v]
        if len(ratee_ids) != len(set(ratee_ids)):
            raise ValueError("Duplicate ratee IDs detected in submission. Each teammate may only be rated once.")
        return v


class SurveyRecordResponse(BaseModel):
    """Single peer rating record matching the database schema."""
    model_config = ConfigDict(from_attributes=True)

    id: str
    team_id: str
    rater_member_id: str
    ratee_member_id: str
    percent: float
    submitted_at: datetime


class SurveySubmissionResponse(BaseModel):
    """Response returned upon successful peer survey submission."""
    team_id: str
    rater_member_id: str
    submitted_count: int
    total_percent: float
    ratings: List[SurveyRecordResponse]
    submitted_at: datetime


class SurveyListResponse(BaseModel):
    """List of all submitted peer ratings for a team."""
    team_id: str
    total: int
    surveys: List[SurveyRecordResponse]
