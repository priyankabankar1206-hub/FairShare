"""Team lifecycle and repository attachment service (Section 6.3 & 7.2)."""

import logging
import re
import uuid
from typing import List, Optional

from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.models.team import Team, TeamMember, User
from app.schemas.auth import CurrentUser
from app.schemas.team import TeamCreate, TeamResponse
from app.services.audit_service import AuditLogService, get_audit_service

logger = logging.getLogger("fairshare.teams")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

_GITHUB_HTTPS_PATTERN = re.compile(
    r"^https://github\.com/(?P<owner>[A-Za-z0-9](?:[A-Za-z0-9\-]{0,37}[A-Za-z0-9])?)/"
    r"(?P<repo>[A-Za-z0-9._\-]+?)(?:\.git)?/?$"
)
_GITHUB_SSH_PATTERN = re.compile(
    r"^git@github\.com:(?P<owner>[A-Za-z0-9](?:[A-Za-z0-9\-]{0,37}[A-Za-z0-9])?)/"
    r"(?P<repo>[A-Za-z0-9._\-]+?)(?:\.git)?$"
)


class TeamNotFoundError(Exception):
    """Raised when a requested team does not exist in PostgreSQL."""


def validate_github_repo_url(repo_url: str) -> str:
    """Validate and normalize a GitHub repository URL.

    Accepts standard HTTPS (`https://github.com/owner/repo[.git]`) and SSH
    (`git@github.com:owner/repo[.git]`) GitHub repository URLs.
    """
    if not repo_url or not isinstance(repo_url, str):
        raise ValueError("Repository URL must be a non-empty GitHub repository URL.")

    cleaned = repo_url.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        raise ValueError("Repository URL must not be empty or contain whitespace.")

    match = _GITHUB_HTTPS_PATTERN.match(cleaned) or _GITHUB_SSH_PATTERN.match(cleaned)
    if not match:
        raise ValueError(
            "Invalid GitHub repository URL. Expected format: "
            "'https://github.com/<owner>/<repo>' or 'git@github.com:<owner>/<repo>.git'."
        )

    repo_name = match.group("repo")
    if repo_name in {".", ".."} or ".." in repo_name:
        raise ValueError("Invalid repository name in GitHub URL.")

    # Normalize trailing slash on HTTPS URLs without breaking .git suffix
    if cleaned.startswith("https://") and cleaned.endswith("/"):
        cleaned = cleaned.rstrip("/")
    return cleaned


def _team_to_response(team: Team) -> TeamResponse:
    """Convert SQLAlchemy Team model to TeamResponse schema."""
    return TeamResponse(
        id=team.id,
        name=team.name,
        course=team.course,
        repo_url=team.repo_url,
        created_at=team.created_at,
    )


class TeamService:
    """PostgreSQL-backed team lifecycle management service."""

    def __init__(self, audit_service: Optional[AuditLogService] = None):
        self.audit = audit_service or get_audit_service()

    def _ensure_user(self, db: Session, current_user: CurrentUser) -> User:
        """Ensure the authenticated user exists in PostgreSQL `users` table."""
        existing = db.query(User).filter(User.id == current_user.id).first()
        if existing is not None:
            return existing

        candidate_login = (current_user.github_login or current_user.id).strip()[:100]
        login_conflict = db.query(User).filter(User.github_login == candidate_login).first()
        if login_conflict is not None:
            suffix = f"_{current_user.id[:8]}"
            candidate_login = f"{candidate_login[: 100 - len(suffix)]}{suffix}"

        user = User(
            id=current_user.id,
            github_login=candidate_login,
            role="instructor" if current_user.is_instructor() else "student",
        )
        db.add(user)
        db.flush()
        return user

    def create_team(
        self,
        payload: TeamCreate,
        current_user: CurrentUser,
        db: Session,
    ) -> TeamResponse:
        """Create and persist a team in PostgreSQL.

        For student creators, also creates a `TeamMember` record (`consent_at=None`)
        so the creator can immediately access their newly created team.
        Instructors are never added to `team_members` so consent calculations remain accurate.
        """
        team_name = payload.name.strip()
        if not team_name:
            raise ValueError("Team name must not be empty.")

        # `teams.course` and `teams.repo_url` are NOT NULL in PostgreSQL.
        course = (payload.course or "").strip() or "General"
        raw_repo = (payload.repo_url or "").strip()
        repo_url = validate_github_repo_url(raw_repo) if raw_repo else ""

        team = Team(
            id=str(uuid.uuid4()),
            name=team_name,
            course=course[:100],
            repo_url=repo_url,
            created_by=current_user.id,
        )
        try:
            self._ensure_user(db, current_user)
            db.add(team)
            db.flush()

            if not current_user.is_instructor():
                membership = TeamMember(
                    id=str(uuid.uuid4()),
                    team_id=team.id,
                    user_id=current_user.id,
                    consent_at=None,
                )
                db.add(membership)

            db.commit()
            db.refresh(team)
        except Exception:
            db.rollback()
            raise

        self.audit.log_action(
            actor_id=current_user.id,
            action="TEAM_CREATED",
            target=f"team:{team.id}",
            details={
                "name": team.name,
                "course": team.course,
                "repo_url": team.repo_url,
                "created_by": team.created_by,
            },
        )
        return _team_to_response(team)

    def list_teams(self, current_user: CurrentUser, db: Session) -> List[TeamResponse]:
        """Retrieve teams from PostgreSQL accessible to the logged-in user."""
        if current_user.is_instructor():
            if "*" in current_user.managed_team_ids:
                teams = db.query(Team).order_by(Team.created_at.desc()).all()
            else:
                conditions = [Team.created_by == current_user.id]
                if current_user.managed_team_ids:
                    conditions.append(Team.id.in_(current_user.managed_team_ids))
                teams = (
                    db.query(Team)
                    .filter(or_(*conditions))
                    .order_by(Team.created_at.desc())
                    .all()
                )
            return [_team_to_response(team) for team in teams]

        member_team_ids_subq = (
            db.query(TeamMember.team_id)
            .filter(TeamMember.user_id == current_user.id)
        )
        conditions = [Team.id.in_(member_team_ids_subq)]
        if current_user.team_ids:
            conditions.append(Team.id.in_(current_user.team_ids))

        teams = (
            db.query(Team)
            .filter(or_(*conditions))
            .order_by(Team.created_at.desc())
            .all()
        )
        return [_team_to_response(team) for team in teams]

    def get_team(self, team_id: str, db: Session) -> TeamResponse:
        """Retrieve a single team by ID from PostgreSQL."""
        team = db.query(Team).filter(Team.id == team_id).first()
        if team is None:
            raise TeamNotFoundError(f"Team '{team_id}' not found.")
        return _team_to_response(team)

    def attach_repository(
        self,
        team_id: str,
        repo_url: str,
        current_user: CurrentUser,
        db: Session,
    ) -> TeamResponse:
        """Validate and persist a GitHub repository URL on an existing team."""
        validated_url = validate_github_repo_url(repo_url)

        team = db.query(Team).filter(Team.id == team_id).first()
        if team is None:
            raise TeamNotFoundError(f"Team '{team_id}' not found.")

        team.repo_url = validated_url
        try:
            db.commit()
            db.refresh(team)
        except Exception:
            db.rollback()
            raise

        self.audit.log_action(
            actor_id=current_user.id,
            action="REPO_ATTACHED",
            target=f"team:{team.id}",
            details={"repo_url": validated_url},
        )
        return _team_to_response(team)


_team_service_instance: Optional[TeamService] = None


def get_team_service() -> TeamService:
    """Retrieve singleton instance of TeamService."""
    global _team_service_instance
    if _team_service_instance is None:
        _team_service_instance = TeamService()
    return _team_service_instance
