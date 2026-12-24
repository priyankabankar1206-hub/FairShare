"""PostgreSQL-backed Manual Work Log service (Task 8)."""

import uuid
from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.analysis import ManualWorkLog
from app.models.team import Team, TeamMember
from app.schemas.work_log import WorkLogCreateRequest, WorkLogReviewRequest
from app.services.audit_service import AuditLogService, get_audit_service


class WorkLogTeamNotFoundError(Exception):
    """Raised when the target team does not exist in PostgreSQL."""


class WorkLogMemberNotFoundError(Exception):
    """Raised when the authenticated user is not a member of the target team."""


class WorkLogNotFoundError(Exception):
    """Raised when the target manual work log does not exist for the team."""


class WorkLogDuplicateError(Exception):
    """Raised when a duplicate work log is submitted for (team_id, member_id, title, work_date)."""


class WorkLogService:
    """Manages PostgreSQL persistence, duplicate prevention, and review for manual work logs."""

    def __init__(self, audit_service: Optional[AuditLogService] = None):
        self.audit = audit_service or get_audit_service()

    def create_work_log(
        self,
        *,
        team_id: str,
        user_id: str,
        payload: WorkLogCreateRequest,
        db: Session,
    ) -> ManualWorkLog:
        team = db.query(Team).filter(Team.id == team_id).first()
        if team is None:
            raise WorkLogTeamNotFoundError(f"Team '{team_id}' not found.")

        member = (
            db.query(TeamMember)
            .filter(TeamMember.team_id == team_id, TeamMember.user_id == user_id)
            .first()
        )
        if member is None:
            raise WorkLogMemberNotFoundError(
                f"User '{user_id}' is not a registered member of team '{team_id}'."
            )

        record = ManualWorkLog(
            id=str(uuid.uuid4()),
            team_id=team_id,
            member_id=member.id,
            title=payload.title,
            category=payload.category,
            description=payload.description,
            hours=payload.hours,
            work_date=payload.work_date,
            evidence_url=payload.evidence_url,
            status="pending",
        )
        db.add(record)
        try:
            db.commit()
            db.refresh(record)
        except IntegrityError as exc:
            db.rollback()
            raise WorkLogDuplicateError(
                f"Duplicate work log for member '{member.id}' on {payload.work_date.isoformat()} "
                f"with title '{payload.title}'."
            ) from exc

        self.audit.log_action(
            actor_id=user_id,
            action="WORK_LOG_SUBMITTED",
            target=f"team:{team_id}:work_log:{record.id}",
            details={
                "member_id": member.id,
                "category": record.category,
                "hours": record.hours,
                "work_date": record.work_date.isoformat(),
            },
        )
        return record

    def list_work_logs(
        self,
        *,
        team_id: str,
        db: Session,
        member_id: Optional[str] = None,
        status_filter: Optional[str] = None,
    ) -> List[ManualWorkLog]:
        team = db.query(Team.id).filter(Team.id == team_id).first()
        if team is None:
            raise WorkLogTeamNotFoundError(f"Team '{team_id}' not found.")

        query = db.query(ManualWorkLog).filter(ManualWorkLog.team_id == team_id)
        if member_id:
            query = query.filter(ManualWorkLog.member_id == member_id)
        if status_filter:
            query = query.filter(ManualWorkLog.status == status_filter)
        return query.order_by(ManualWorkLog.work_date.desc(), ManualWorkLog.created_at.desc()).all()

    def review_work_log(
        self,
        *,
        team_id: str,
        log_id: str,
        reviewer_id: str,
        payload: WorkLogReviewRequest,
        db: Session,
    ) -> ManualWorkLog:
        team = db.query(Team.id).filter(Team.id == team_id).first()
        if team is None:
            raise WorkLogTeamNotFoundError(f"Team '{team_id}' not found.")

        record = (
            db.query(ManualWorkLog)
            .filter(ManualWorkLog.id == log_id, ManualWorkLog.team_id == team_id)
            .first()
        )
        if record is None:
            raise WorkLogNotFoundError(
                f"Work log '{log_id}' not found for team '{team_id}'."
            )

        record.status = payload.status
        record.reviewed_by = reviewer_id
        record.review_note = payload.review_note
        record.reviewed_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(record)

        self.audit.log_action(
            actor_id=reviewer_id,
            action="WORK_LOG_REVIEWED",
            target=f"team:{team_id}:work_log:{record.id}",
            details={
                "status": record.status,
                "member_id": record.member_id,
                "review_note": record.review_note,
            },
        )
        return record


_work_log_service_instance: Optional[WorkLogService] = None


def get_work_log_service() -> WorkLogService:
    """Retrieve singleton instance of WorkLogService."""
    global _work_log_service_instance
    if _work_log_service_instance is None:
        _work_log_service_instance = WorkLogService()
    return _work_log_service_instance
