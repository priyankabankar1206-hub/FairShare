"""Persistent authentication and secure GitHub account-linking service (Task 3).

Responsibilities:
  1. Match existing linked accounts strictly by immutable GitHub user ID (`User.github_id`,
     or legacy `User.id == 'gh_<id>'` with automatic `github_id` backfill).
  2. Never automatically link existing seeded/admin accounts by `github_login`.
  3. Create a separate `student` User for new, unlinked GitHub identities with a
     collision-safe `github_login`.
  4. Handle GitHub username changes on linked accounts without duplicating users or
     altering `User.id` / `User.role`.
  5. Provide explicit, verified account linking (`link_github_account`) with row-level
     locking (`FOR UPDATE`), authoritative DB single-use enforcement, and `IntegrityError`
     concurrency safety.
"""

import logging
import uuid
from typing import List, Optional, Tuple

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.team import Team, TeamMember, User
from app.schemas.auth import CurrentUser, UserResponse, UserRole
from app.services.audit_service import AuditLogService, get_audit_service

logger = logging.getLogger("fairshare.auth")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)


class AccountLinkNotFoundError(Exception):
    """Raised when the target FairShare user for account linking does not exist."""


class AccountLinkConflictError(Exception):
    """Raised when account linking conflicts with an already-bound user or GitHub ID."""


def _normalize_role(role: Optional[str]) -> str:
    """Normalize persisted role to 'instructor' or 'student'."""
    if role and role.strip().lower() == UserRole.INSTRUCTOR.value:
        return UserRole.INSTRUCTOR.value
    return UserRole.STUDENT.value


def _extract_raw_github_id(github_id: str) -> Tuple[str, str]:
    """Return (raw_github_id, canonical_user_id 'gh_<id>')."""
    raw = str(github_id).strip()
    if raw.startswith("gh_"):
        raw = raw[3:]
    if not raw:
        raise ValueError("GitHub user ID must not be empty.")
    return raw, f"gh_{raw}"


class AuthService:
    """PostgreSQL-backed user persistence and membership resolution for authentication."""

    def __init__(self, audit_service: Optional[AuditLogService] = None):
        self.audit = audit_service or get_audit_service()

    def get_user_memberships(
        self,
        db: Session,
        user_id: str,
        role: str,
    ) -> Tuple[List[str], List[str]]:
        """Load actual team_ids (TeamMember) and managed_team_ids (Team.created_by)."""
        member_rows = (
            db.query(TeamMember.team_id)
            .filter(TeamMember.user_id == user_id)
            .all()
        )
        team_ids = list(dict.fromkeys(row[0] for row in member_rows))

        managed_team_ids: List[str] = []
        if _normalize_role(role) == UserRole.INSTRUCTOR.value:
            owned_rows = (
                db.query(Team.id)
                .filter(Team.created_by == user_id)
                .all()
            )
            managed_team_ids = list(dict.fromkeys(row[0] for row in owned_rows))

        return team_ids, managed_team_ids

    def _unique_login(self, db: Session, base_login: str, exclude_user_id: Optional[str] = None) -> str:
        """Return a unique github_login, adding a short suffix only on collision."""
        cleaned = (base_login or "").strip()[:100] or f"user_{uuid.uuid4().hex[:8]}"
        query = db.query(User).filter(User.github_login == cleaned)
        if exclude_user_id is not None:
            query = query.filter(User.id != exclude_user_id)
        if query.first() is None:
            return cleaned

        suffix = f"_{uuid.uuid4().hex[:6]}"
        return f"{cleaned[: 100 - len(suffix)]}{suffix}"

    def _find_by_github_id(self, db: Session, raw_gh_id: str, immutable_id: str) -> Optional[User]:
        """Find user strictly by immutable GitHub ID (or legacy `gh_<id>` primary key)."""
        user = db.query(User).filter(User.github_id == raw_gh_id).first()
        if user is not None:
            return user

        legacy_user = db.query(User).filter(User.id == immutable_id).first()
        if legacy_user is not None and legacy_user.github_id is None:
            legacy_user.github_id = raw_gh_id
            try:
                db.commit()
                db.refresh(legacy_user)
            except IntegrityError:
                db.rollback()
                return db.query(User).filter(User.github_id == raw_gh_id).first()
            except Exception:
                db.rollback()
                raise
        return legacy_user

    def _sync_github_login(self, db: Session, user: User, cleaned_login: str) -> None:
        """Update github_login on handle rename only if no other user holds it."""
        if not cleaned_login or user.github_login == cleaned_login:
            return
        conflict = (
            db.query(User)
            .filter(User.github_login == cleaned_login, User.id != user.id)
            .first()
        )
        if conflict is not None:
            return
        user.github_login = cleaned_login
        try:
            db.commit()
            db.refresh(user)
        except IntegrityError:
            db.rollback()
        except Exception:
            db.rollback()
            raise

    def get_or_create_github_user(
        self,
        db: Session,
        github_id: str,
        github_login: str,
    ) -> UserResponse:
        """Find or create a persistent User strictly by immutable GitHub ID.

        Never automatically links existing seeded/admin accounts by `github_login`.
        """
        raw_gh_id, immutable_id = _extract_raw_github_id(github_id)
        cleaned_login = (github_login or "").strip()[:100] or immutable_id

        user = self._find_by_github_id(db, raw_gh_id, immutable_id)
        if user is not None:
            self._sync_github_login(db, user, cleaned_login)
        else:
            # Create a separate unprivileged student account for new unlinked GitHub identities.
            for attempt in range(2):
                candidate_login = (
                    self._unique_login(db, cleaned_login)
                    if attempt == 0
                    else f"{cleaned_login[:93]}_{uuid.uuid4().hex[:6]}"
                )
                new_user = User(
                    id=immutable_id,
                    github_id=raw_gh_id,
                    github_login=candidate_login,
                    role=UserRole.STUDENT.value,
                )
                try:
                    db.add(new_user)
                    db.commit()
                    db.refresh(new_user)
                    user = new_user
                    break
                except IntegrityError:
                    db.rollback()
                    existing = self._find_by_github_id(db, raw_gh_id, immutable_id)
                    if existing is not None:
                        user = existing
                        break
                    if attempt == 1:
                        raise

        if user is None:
            raise RuntimeError("Failed to resolve or create GitHub user.")

        team_ids, managed_team_ids = self.get_user_memberships(db, user.id, user.role)
        return UserResponse(
            id=user.id,
            github_login=user.github_login,
            role=_normalize_role(user.role),
            team_ids=team_ids,
            managed_team_ids=managed_team_ids,
            created_at=user.created_at,
        )

    def link_github_account(
        self,
        db: Session,
        target_user_id: str,
        github_id: str,
        github_login: str,
    ) -> UserResponse:
        """Explicitly bind an immutable GitHub ID to an existing unlinked FairShare user.

        Preserves the existing User.id, User.role, TeamMember rows, and Team.created_by.
        Database binding (`target_user.github_id is not None`) enforces single-use.
        """
        raw_gh_id, immutable_id = _extract_raw_github_id(github_id)
        cleaned_login = (github_login or "").strip()[:100]

        target_user = (
            db.query(User)
            .filter(User.id == target_user_id)
            .with_for_update()
            .first()
        )
        if target_user is None:
            raise AccountLinkNotFoundError(f"User '{target_user_id}' not found.")

        if target_user.github_id is not None:
            raise AccountLinkConflictError(
                "FairShare account is already linked to a GitHub identity."
            )

        existing_gh = (
            db.query(User)
            .filter(
                (User.github_id == raw_gh_id) | (User.id == immutable_id),
                User.id != target_user_id,
            )
            .first()
        )
        if existing_gh is not None:
            raise AccountLinkConflictError(
                "GitHub account is already linked to another FairShare user."
            )

        target_user.github_id = raw_gh_id
        # Update login only if it does not conflict with another user
        if cleaned_login and target_user.github_login != cleaned_login:
            login_conflict = (
                db.query(User)
                .filter(User.github_login == cleaned_login, User.id != target_user.id)
                .first()
            )
            if login_conflict is None:
                target_user.github_login = cleaned_login

        try:
            db.commit()
            db.refresh(target_user)
        except IntegrityError as exc:
            db.rollback()
            raise AccountLinkConflictError(
                "GitHub account could not be linked due to an existing identity conflict."
            ) from exc
        except Exception:
            db.rollback()
            raise

        self.audit.log_action(
            actor_id=target_user.id,
            action="GITHUB_ACCOUNT_LINKED",
            target=f"user:{target_user.id}",
            details={"github_id": raw_gh_id},
            db=db,
            actor_login=target_user.github_login,
            actor_role=target_user.role,
        )

        team_ids, managed_team_ids = self.get_user_memberships(db, target_user.id, target_user.role)
        return UserResponse(
            id=target_user.id,
            github_login=target_user.github_login,
            role=_normalize_role(target_user.role),
            team_ids=team_ids,
            managed_team_ids=managed_team_ids,
            created_at=target_user.created_at,
        )

    def get_current_user_profile(
        self,
        db: Optional[Session],
        current_user: CurrentUser,
    ) -> UserResponse:
        """Load current persisted profile and memberships when user exists in PostgreSQL.

        Falls back to stateless JWT claims only when `db is None` or when the user
        is a synthetic test-token subject with no row in `users`.
        """
        if db is not None:
            user = db.query(User).filter(User.id == current_user.id).first()
            if user is not None:
                team_ids, managed_team_ids = self.get_user_memberships(db, user.id, user.role)
                return UserResponse(
                    id=user.id,
                    github_login=user.github_login,
                    role=_normalize_role(user.role),
                    team_ids=team_ids,
                    managed_team_ids=managed_team_ids,
                    created_at=user.created_at,
                )

        return UserResponse(
            id=current_user.id,
            github_login=current_user.github_login,
            role=current_user.role,
            team_ids=current_user.team_ids,
            managed_team_ids=current_user.managed_team_ids,
        )


_auth_service_instance: Optional[AuthService] = None


def get_auth_service() -> AuthService:
    """Retrieve singleton instance of AuthService."""
    global _auth_service_instance
    if _auth_service_instance is None:
        _auth_service_instance = AuthService()
    return _auth_service_instance
