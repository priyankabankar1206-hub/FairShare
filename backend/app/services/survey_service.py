"""Peer Contribution Survey Service (FairShare Section 4, 6.3 & 7.2).

Responsibilities:
  1. Record peer survey submissions where each member evaluates teammates' contributions.
  2. Enforce strict 100% total contribution validation (reject sums != 100.0%).
  3. Validate percentages are within [0.0, 100.0] and forbid self-rating.
  4. Verify team existence, rater roster membership, and ratee roster memberships.
  5. Enforce single submission per rater (reject duplicates with 409 Conflict, allow overwrite with overwrite=True).
  6. Record survey submission events in the audit log (Section 6.6).
  7. Support PostgreSQL persistence with in-memory fallback for test isolation.
"""

import math
import uuid
import logging
from datetime import datetime, timezone
from typing import Optional, List, Dict, Set

from sqlalchemy.orm import Session

from app.models.team import Team, TeamMember
from app.models.analysis import Survey
from app.schemas.survey import (
    PeerRatingItem,
    SurveyRecordResponse,
    SurveySubmissionResponse,
)
from app.services.audit_service import get_audit_service, AuditLogService

logger = logging.getLogger("fairshare.surveys")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)


class SurveyService:
    """Service handling peer contribution surveys and 100% sum validation."""

    def __init__(self, audit_service: Optional[AuditLogService] = None):
        self.audit = audit_service or get_audit_service()
        # In-memory storage for test/standalone mode: {team_id: [SurveyRecordResponse]}
        self._in_memory_surveys: Dict[str, List[SurveyRecordResponse]] = {}
        # Known teams for in-memory mode:
        self._known_teams: Set[str] = {"t_sample_001", "t_001"}
        # Known team members for in-memory mode: {team_id: {member_ids}}
        self._team_members: Dict[str, Set[str]] = {
            "t_sample_001": {"usr_alice", "usr_bob", "usr_github_sample"},
            "t_001": {"usr_student_alice", "usr_student_bob", "usr_student_charlie", "m_1", "m_2"},
        }

    def register_in_memory_team(self, team_id: str, member_ids: Optional[List[str]] = None) -> None:
        """Register a team in the in-memory store for test fixtures."""
        self._known_teams.add(team_id)
        if member_ids:
            self._team_members.setdefault(team_id, set()).update(member_ids)

    def register_in_memory_member(self, team_id: str, member_id: str) -> None:
        """Register a team member in the in-memory store for test fixtures."""
        self._known_teams.add(team_id)
        self._team_members.setdefault(team_id, set()).add(member_id)

    def submit_survey(
        self,
        team_id: str,
        rater_user_id: str,
        ratings: List[PeerRatingItem],
        overwrite: bool = False,
        db: Optional[Session] = None,
    ) -> SurveySubmissionResponse:
        """Submit peer contribution ratings for teammates with 100% sum validation.

        Raises:
            ValueError: If validation fails (sum != 100%, negative/over-100%, self-rating,
                        unknown team, unknown member, or duplicate submission).
        """
        if not ratings:
            raise ValueError("empty_ratings: Survey submission must contain at least one peer rating.")

        # 1. Validate total percentage equals exactly 100.0%
        total_percent = round(sum(r.percent for r in ratings), 4)
        if not math.isclose(total_percent, 100.0, abs_tol=0.01):
            raise ValueError(
                f"invalid_sum: Peer contribution percentages must total exactly 100.0%. Current sum: {total_percent}%."
            )

        # 2. Validate individual percentages
        for r in ratings:
            if r.percent < 0.0 or r.percent > 100.0:
                raise ValueError(
                    f"invalid_percent: Rating for '{r.ratee_member_id}' has invalid value {r.percent}%. Must be between 0.0% and 100.0%."
                )

        now = datetime.now(timezone.utc)

        # -------------------------------------------------------------
        # Database Mode
        # -------------------------------------------------------------
        if db is not None:
            team = db.query(Team).filter(Team.id == team_id).first()
            if team is not None:
                # 3. Resolve rater member in DB
                rater_member = (
                    db.query(TeamMember)
                    .filter(
                        TeamMember.team_id == team_id,
                        (TeamMember.user_id == rater_user_id) | (TeamMember.id == rater_user_id),
                    )
                    .first()
                )
                if rater_member is None:
                    raise ValueError(f"rater_not_found: Rater '{rater_user_id}' is not a registered member of team '{team_id}'.")

                rater_member_id = rater_member.id

                # 4. Validate ratees
                resolved_ratings: List[dict] = []
                for item in ratings:
                    ratee_id_input = item.ratee_member_id.strip()
                    # Forbid self-rating
                    if ratee_id_input in {rater_user_id, rater_member.id, rater_member.user_id}:
                        raise ValueError(
                            "self_rating_prohibited: Members cannot rate themselves; ratings must be for teammates."
                        )

                    ratee_member = (
                        db.query(TeamMember)
                        .filter(
                            TeamMember.team_id == team_id,
                            (TeamMember.user_id == ratee_id_input) | (TeamMember.id == ratee_id_input),
                        )
                        .first()
                    )
                    if ratee_member is None:
                        raise ValueError(
                            f"ratee_not_found: Ratee '{ratee_id_input}' is not a registered member of team '{team_id}'."
                        )

                    resolved_ratings.append({
                        "ratee_member_id": ratee_member.id,
                        "percent": item.percent,
                    })

                # 5. Check duplicate submission
                existing = (
                    db.query(Survey)
                    .filter(
                        Survey.team_id == team_id,
                        Survey.rater_member_id == rater_member_id,
                    )
                    .all()
                )
                if existing:
                    if not overwrite:
                        raise ValueError(
                            f"duplicate_submission: Peer survey has already been submitted by member '{rater_user_id}' for team '{team_id}'."
                        )
                    # Overwrite requested: delete prior records
                    for rec in existing:
                        db.delete(rec)
                    db.flush()

                # 6. Insert new survey records
                created_records: List[SurveyRecordResponse] = []
                for r_item in resolved_ratings:
                    rec_id = f"srv_{uuid.uuid4().hex[:12]}"
                    db_survey = Survey(
                        id=rec_id,
                        team_id=team_id,
                        rater_member_id=rater_member_id,
                        ratee_member_id=r_item["ratee_member_id"],
                        percent=r_item["percent"],
                        submitted_at=now,
                    )
                    db.add(db_survey)
                    db.flush()
                    db.refresh(db_survey)
                    created_records.append(SurveyRecordResponse.model_validate(db_survey))

                db.commit()

                # 7. Audit log
                self.audit.log_action(
                    actor_id=rater_user_id,
                    action="PEER_SURVEY_SUBMITTED",
                    target=f"team:{team_id}:rater:{rater_member_id}",
                    details={
                        "team_id": team_id,
                        "rater_member_id": rater_member_id,
                        "ratings_count": len(created_records),
                        "total_percent": total_percent,
                        "overwrite": overwrite,
                    },
                )

                return SurveySubmissionResponse(
                    team_id=team_id,
                    rater_member_id=rater_member_id,
                    submitted_count=len(created_records),
                    total_percent=total_percent,
                    ratings=created_records,
                    submitted_at=now,
                )

            # Team not found in DB: check if it's in known in-memory teams, else 404
            if team_id not in self._known_teams:
                raise ValueError(f"team_not_found: Team '{team_id}' not found.")

        # -------------------------------------------------------------
        # In-Memory Mode
        # -------------------------------------------------------------
        if team_id not in self._known_teams:
            raise ValueError(f"team_not_found: Team '{team_id}' not found.")

        team_roster = self._team_members.get(team_id, set())
        if rater_user_id not in team_roster:
            raise ValueError(f"rater_not_found: Rater '{rater_user_id}' is not a registered member of team '{team_id}'.")

        # Validate ratees
        for item in ratings:
            ratee_id = item.ratee_member_id.strip()
            if ratee_id == rater_user_id:
                raise ValueError(
                    "self_rating_prohibited: Members cannot rate themselves; ratings must be for teammates."
                )
            if ratee_id not in team_roster:
                raise ValueError(
                    f"ratee_not_found: Ratee '{ratee_id}' is not a registered member of team '{team_id}'."
                )

        # Check duplicate submission
        team_surveys = self._in_memory_surveys.get(team_id, [])
        existing_for_rater = [s for s in team_surveys if s.rater_member_id == rater_user_id]
        if existing_for_rater:
            if not overwrite:
                raise ValueError(
                    f"duplicate_submission: Peer survey has already been submitted by member '{rater_user_id}' for team '{team_id}'."
                )
            # Overwrite: filter out prior records
            self._in_memory_surveys[team_id] = [s for s in team_surveys if s.rater_member_id != rater_user_id]

        # Insert new records
        created_records = []
        for item in ratings:
            rec_id = f"srv_{uuid.uuid4().hex[:12]}"
            rec = SurveyRecordResponse(
                id=rec_id,
                team_id=team_id,
                rater_member_id=rater_user_id,
                ratee_member_id=item.ratee_member_id.strip(),
                percent=item.percent,
                submitted_at=now,
            )
            created_records.append(rec)

        self._in_memory_surveys.setdefault(team_id, []).extend(created_records)

        # Audit log
        self.audit.log_action(
            actor_id=rater_user_id,
            action="PEER_SURVEY_SUBMITTED",
            target=f"team:{team_id}:rater:{rater_user_id}",
            details={
                "team_id": team_id,
                "rater_member_id": rater_user_id,
                "ratings_count": len(created_records),
                "total_percent": total_percent,
                "overwrite": overwrite,
            },
        )

        return SurveySubmissionResponse(
            team_id=team_id,
            rater_member_id=rater_user_id,
            submitted_count=len(created_records),
            total_percent=total_percent,
            ratings=created_records,
            submitted_at=now,
        )

    def get_surveys(
        self,
        team_id: str,
        db: Optional[Session] = None,
    ) -> List[SurveyRecordResponse]:
        """Retrieve all peer survey records for a team, ordered by submission date descending."""
        if db is not None:
            team = db.query(Team).filter(Team.id == team_id).first()
            if team is not None:
                records = (
                    db.query(Survey)
                    .filter(Survey.team_id == team_id)
                    .order_by(Survey.submitted_at.desc())
                    .all()
                )
                return [SurveyRecordResponse.model_validate(r) for r in records]

            if team_id not in self._known_teams:
                raise ValueError(f"team_not_found: Team '{team_id}' not found.")

        # In-Memory Mode
        if team_id not in self._known_teams:
            raise ValueError(f"team_not_found: Team '{team_id}' not found.")

        surveys = self._in_memory_surveys.get(team_id, [])
        return sorted(surveys, key=lambda s: s.submitted_at, reverse=True)

    def purge_team_cache(self, team_id: str) -> None:
        """Evict in-memory survey records and team roster entries for a deleted team."""
        self._in_memory_surveys.pop(team_id, None)
        self._known_teams.discard(team_id)
        self._team_members.pop(team_id, None)

    def clear(self) -> None:
        """Clear in-memory survey records (for test isolation)."""
        self._in_memory_surveys.clear()


_survey_service_instance: Optional[SurveyService] = None


def get_survey_service() -> SurveyService:
    global _survey_service_instance
    if _survey_service_instance is None:
        _survey_service_instance = SurveyService()
    return _survey_service_instance
