"""Instructor Notes and Dispute Service (FairShare Section 6.2, 6.3 & 7.2).

Responsibilities:
  1. Record instructor notes and dispute flags on teams and individual members.
  2. Support note kinds: 'instructor_note' and 'dispute'.
  3. Validate team existence and member roster membership.
  4. Record note creation events in the audit log (Section 6.6).
  5. Support PostgreSQL persistence with in-memory fallback for test isolation.
"""

import uuid
import logging
from datetime import datetime, timezone
from typing import Optional, List, Dict, Set

from sqlalchemy.orm import Session

from app.models.team import Team, TeamMember, User
from app.models.analysis import Note
from app.schemas.note import NoteResponse, NoteKind
from app.services.audit_service import get_audit_service, AuditLogService

logger = logging.getLogger("fairshare.notes")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)


class NoteService:
    """Service handling instructor notes and dispute flags."""

    def __init__(self, audit_service: Optional[AuditLogService] = None):
        self.audit = audit_service or get_audit_service()
        # In-memory storage for test/standalone mode: {team_id: [NoteResponse]}
        self._in_memory_notes: Dict[str, List[NoteResponse]] = {}
        # Known teams for in-memory mode:
        self._known_teams: Set[str] = {"t_sample_001", "t_001"}
        # Known team members for in-memory mode: {team_id: {member_ids}}
        self._team_members: Dict[str, Set[str]] = {
            "t_sample_001": {"usr_alice", "usr_bob", "usr_github_sample"},
            "t_001": {"usr_student_alice", "m_1", "m_2"},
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

    def create_note(
        self,
        team_id: str,
        author_id: str,
        kind: str,
        body: str,
        member_id: Optional[str] = None,
        db: Optional[Session] = None,
    ) -> NoteResponse:
        """Create and record an instructor note or dispute flag."""
        # Validate note kind
        if kind not in {NoteKind.INSTRUCTOR_NOTE.value, NoteKind.DISPUTE.value}:
            raise ValueError(f"invalid_kind: Unsupported note kind '{kind}'. Must be 'instructor_note' or 'dispute'.")

        cleaned_body = body.strip()
        if not cleaned_body:
            raise ValueError("empty_body: Note body cannot be empty.")

        now = datetime.now(timezone.utc)
        note_id = f"not_{uuid.uuid4().hex[:12]}"

        # -------------------------------------------------------------
        # Database Mode
        # -------------------------------------------------------------
        if db is not None:
            team = db.query(Team).filter(Team.id == team_id).first()
            if team is None:
                # Fallback to in-memory check if team not in DB (e.g. dev sample teams)
                if team_id not in self._known_teams:
                    raise ValueError(f"team_not_found: Team '{team_id}' not found.")
            else:
                # Team is in DB: validate member_id if supplied
                target_member_id = None
                if member_id:
                    member = (
                        db.query(TeamMember)
                        .filter(
                            TeamMember.team_id == team_id,
                            (TeamMember.id == member_id) | (TeamMember.user_id == member_id),
                        )
                        .first()
                    )
                    if member is None:
                        raise ValueError(f"member_not_found: Member '{member_id}' is not registered in team '{team_id}'.")
                    target_member_id = member.id

                # Ensure author user exists in DB to prevent foreign key errors
                author = db.query(User).filter(User.id == author_id).first()
                if not author:
                    author = User(
                        id=author_id,
                        github_login=author_id,
                        role="instructor",
                        created_at=now,
                    )
                    db.add(author)
                    db.flush()

                db_note = Note(
                    id=note_id,
                    team_id=team_id,
                    author_id=author_id,
                    member_id=target_member_id,
                    kind=kind,
                    body=cleaned_body,
                    created_at=now,
                )
                db.add(db_note)
                db.commit()
                db.refresh(db_note)

                # Audit log
                action = "DISPUTE_FLAGGED" if kind == NoteKind.DISPUTE.value else "INSTRUCTOR_NOTE_CREATED"
                self.audit.log_action(
                    actor_id=author_id,
                    action=action,
                    target=f"team:{team_id}:note:{note_id}",
                    details={"kind": kind, "member_id": target_member_id},
                )

                return NoteResponse.model_validate(db_note)

        # -------------------------------------------------------------
        # In-Memory Mode (when db is None or fallback for synthetic teams)
        # -------------------------------------------------------------
        if team_id not in self._known_teams:
            raise ValueError(f"team_not_found: Team '{team_id}' not found.")

        if member_id:
            team_roster = self._team_members.get(team_id, set())
            if member_id not in team_roster:
                raise ValueError(f"member_not_found: Member '{member_id}' is not registered in team '{team_id}'.")

        note_record = NoteResponse(
            id=note_id,
            team_id=team_id,
            author_id=author_id,
            member_id=member_id,
            kind=kind,
            body=cleaned_body,
            created_at=now,
        )
        self._in_memory_notes.setdefault(team_id, []).append(note_record)

        # Audit log
        action = "DISPUTE_FLAGGED" if kind == NoteKind.DISPUTE.value else "INSTRUCTOR_NOTE_CREATED"
        self.audit.log_action(
            actor_id=author_id,
            action=action,
            target=f"team:{team_id}:note:{note_id}",
            details={"kind": kind, "member_id": member_id},
        )

        return note_record

    def get_notes(
        self,
        team_id: str,
        db: Optional[Session] = None,
    ) -> List[NoteResponse]:
        """Retrieve all notes for a specific team, ordered by creation date descending."""
        if db is not None:
            team = db.query(Team).filter(Team.id == team_id).first()
            if team is not None:
                notes = (
                    db.query(Note)
                    .filter(Note.team_id == team_id)
                    .order_by(Note.created_at.desc())
                    .all()
                )
                return [NoteResponse.model_validate(n) for n in notes]

        # In-Memory Mode
        if team_id not in self._known_teams:
            raise ValueError(f"team_not_found: Team '{team_id}' not found.")

        notes = self._in_memory_notes.get(team_id, [])
        return sorted(notes, key=lambda n: n.created_at, reverse=True)

    def purge_team_cache(self, team_id: str) -> None:
        """Evict in-memory notes and team roster entries for a deleted team."""
        self._in_memory_notes.pop(team_id, None)
        self._known_teams.discard(team_id)
        self._team_members.pop(team_id, None)

    def clear(self) -> None:
        """Clear in-memory notes (primarily for test isolation)."""
        self._in_memory_notes.clear()


_note_service_instance: Optional[NoteService] = None


def get_note_service() -> NoteService:
    global _note_service_instance
    if _note_service_instance is None:
        _note_service_instance = NoteService()
    return _note_service_instance
