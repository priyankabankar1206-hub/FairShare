"""Pydantic schemas for Manual Work Log submissions and instructor reviews (Task 8)."""

from datetime import date, datetime
from typing import List, Literal, Optional
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator

WorkLogCategory = Literal[
    "design",
    "documentation",
    "meeting",
    "presentation",
    "research",
    "other",
]
WorkLogStatus = Literal["pending", "approved", "rejected"]


class WorkLogCreateRequest(BaseModel):
    """Request payload for a student member submitting a manual work log."""

    title: str = Field(..., min_length=1, max_length=200)
    category: WorkLogCategory
    description: str = Field(..., min_length=1, max_length=2000)
    hours: float = Field(..., gt=0.0, le=24.0)
    work_date: date
    evidence_url: Optional[str] = Field(default=None, max_length=2048)

    @field_validator("title", "description")
    @classmethod
    def strip_non_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace-only.")
        return cleaned

    @field_validator("evidence_url")
    @classmethod
    def validate_evidence_url(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        if not cleaned:
            return None
        parsed = urlparse(cleaned)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            raise ValueError("evidence_url must be a valid http:// or https:// URL.")
        if any(ch.isspace() for ch in cleaned):
            raise ValueError("evidence_url must not contain whitespace.")
        return cleaned


class WorkLogReviewRequest(BaseModel):
    """Request payload for an assigned instructor reviewing a manual work log."""

    status: Literal["approved", "rejected"]
    review_note: Optional[str] = Field(default=None, max_length=1000)

    @field_validator("review_note")
    @classmethod
    def clean_review_note(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        return cleaned or None


class WorkLogResponse(BaseModel):
    """Serialized manual work log record."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    team_id: str
    member_id: str
    title: str
    category: str
    description: str
    hours: float
    work_date: date
    evidence_url: Optional[str] = None
    status: str
    reviewed_by: Optional[str] = None
    review_note: Optional[str] = None
    reviewed_at: Optional[datetime] = None
    created_at: datetime


class WorkLogListResponse(BaseModel):
    """List wrapper for team manual work logs."""

    team_id: str
    total: int
    items: List[WorkLogResponse]
