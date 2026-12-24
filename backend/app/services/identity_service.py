"""Identity Mapping Service (Phase 5 — FairShare Section 6.2 & 6.3).

Responsibilities:
  1. Automatically match Git commit author identities to FairShare team members
     using GitHub username, email heuristics, and known member registration data.
  2. Record manual identity corrections submitted by instructors.
  3. Detect and report unmatched (ambiguous) Git identities with commit counts.
  4. Prevent duplicate and conflicting mappings.
  5. Record every manual mapping in the audit log.
  6. PostgreSQL persistence for identities and mappings with restart recovery.
"""

import uuid
import logging
from typing import Optional, Dict, List, Tuple
from datetime import datetime, timezone

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db.session import SessionLocal
from app.models.git_data import Identity, Commit
from app.models.team import TeamMember, User
from app.schemas.identity import (
    IdentityMappingRecord,
    UnmatchedIdentity,
    IdentityMappingListResponse,
)
from app.schemas.aiml_contract import AIMLMemberInput
from app.schemas.github import MinedCommit
from app.services.audit_service import get_audit_service

logger = logging.getLogger("fairshare.identity")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)


def _mapping_key(git_email: str, git_name: str) -> str:
    """Build a stable dict key from email + name for identity uniqueness checks."""
    return f"{git_email.lower().strip()}|{git_name.lower().strip()}"


class IdentityMappingService:
    """Persistent PostgreSQL identity mapping service with in-memory caching and restart recovery.

    Data structures:
        _mappings:  { team_id -> { mapping_key -> IdentityMappingRecord } }
        _rosters:   { team_id -> set of member_id strings }
        _member_meta: { team_id -> { member_id -> { 'email': ..., 'github_login': ... } } }
        _commit_counts: { team_id -> { mapping_key -> int } }
    """

    def __init__(self, db: Optional[Session] = None):
        # team_id → { key → IdentityMappingRecord }
        self._mappings: Dict[str, Dict[str, IdentityMappingRecord]] = {}

        # team_id → { member_id → { 'email': str, 'github_login': str } }
        self._member_meta: Dict[str, Dict[str, Dict[str, str]]] = {}

        # team_id → set(member_id)
        self._rosters: Dict[str, set] = {}

        # team_id → { key → commit_count }
        self._commit_counts: Dict[str, Dict[str, int]] = {}

        # Warm cache from PostgreSQL if available
        self._warm_cache_from_db(db=db)

    def _get_session(self, passed_db: Optional[Session] = None):
        """Provide a session context manager or reuse passed session."""
        class SessionContext:
            def __init__(self, s: Optional[Session]):
                self.passed = s
                self.session = None
                self.should_close = False

            def __enter__(self) -> Optional[Session]:
                if self.passed is not None:
                    return self.passed
                try:
                    self.session = SessionLocal()
                    self.should_close = True
                    return self.session
                except Exception as exc:
                    logger.debug(f"[IdentityService] SessionLocal unavailable: {exc}")
                    return None

            def __exit__(self, exc_type, exc_val, exc_tb):
                if self.should_close and self.session is not None:
                    try:
                        if exc_type is not None:
                            self.session.rollback()
                        self.session.close()
                    except Exception:
                        pass

        return SessionContext(passed_db)

    def _warm_cache_from_db(self, db: Optional[Session] = None) -> None:
        """Load persistent identities and commit counts from PostgreSQL into cache."""
        with self._get_session(db) as session:
            if session is None:
                return
            try:
                db_identities = session.query(Identity).all()
                for ident in db_identities:
                    key = _mapping_key(ident.git_email, ident.git_name)
                    # For bot identities or resolved member mappings:
                    if ident.is_bot or ident.member_id:
                        record = IdentityMappingRecord(
                            id=ident.id,
                            team_id=ident.team_id,
                            git_name=ident.git_name,
                            git_email=ident.git_email,
                            member_id=ident.member_id or "",
                            mapped_by=ident.mapped_by or "system",
                            mapped_at=ident.mapped_at or datetime.now(timezone.utc),
                            is_bot=ident.is_bot,
                            is_manual=ident.is_manual,
                        )
                        self._mappings.setdefault(ident.team_id, {})[key] = record

                    if ident.member_id:
                        self._rosters.setdefault(ident.team_id, set()).add(ident.member_id)

                # Warm commit counts from commits table
                db_commits = session.query(Commit).all()
                for c in db_commits:
                    if c.identity:
                        c_key = _mapping_key(c.identity.git_email, c.identity.git_name)
                        self._commit_counts.setdefault(c.team_id, {})
                        self._commit_counts[c.team_id][c_key] = (
                            self._commit_counts[c.team_id].get(c_key, 0) + 1
                        )

                # Warm rosters from team_members table
                db_members = session.query(TeamMember).all()
                for tm in db_members:
                    self._rosters.setdefault(tm.team_id, set()).add(tm.id)
                    login = tm.user.github_login if tm.user else ""
                    self._member_meta.setdefault(tm.team_id, {}).setdefault(tm.id, {
                        "email": "",
                        "github_login": login.lower().strip() if login else "",
                    })

                logger.debug(
                    f"[IdentityService] Warmed cache: {len(db_identities)} identities, "
                    f"{len(db_members)} members."
                )
            except Exception as exc:
                logger.debug(f"[IdentityService] Cache warm failed: {exc}")

    # ------------------------------------------------------------------
    # Roster Management
    # ------------------------------------------------------------------

    def register_team_member(
        self,
        team_id: str,
        member_id: str,
        github_login: str = "",
        email: str = "",
    ) -> None:
        """Register a team member so their identity can be used in auto-matching."""
        self._rosters.setdefault(team_id, set()).add(member_id)
        self._member_meta.setdefault(team_id, {})[member_id] = {
            "email": email.lower().strip(),
            "github_login": github_login.lower().strip(),
        }
        logger.debug(
            f"[IdentityService] Registered member '{member_id}' in team '{team_id}' "
            f"(github={github_login}, email={email})"
        )

    def _get_roster(self, team_id: str, db: Optional[Session] = None) -> set:
        """Return the known member IDs for a team, consulting cache and DB."""
        roster = self._rosters.get(team_id, set())
        with self._get_session(db) as session:
            if session is not None:
                try:
                    db_members = (
                        session.query(TeamMember)
                        .filter(TeamMember.team_id == team_id)
                        .all()
                    )
                    for m in db_members:
                        roster.add(m.id)
                        self._rosters.setdefault(team_id, set()).add(m.id)
                        if m.id not in self._member_meta.setdefault(team_id, {}):
                            login = m.user.github_login if m.user else ""
                            self._member_meta[team_id][m.id] = {
                                "email": "",
                                "github_login": login.lower().strip() if login else "",
                            }
                except Exception as exc:
                    logger.debug(f"[IdentityService] DB roster query failed: {exc}")
        return roster

    def _member_is_in_team(
        self,
        team_id: str,
        member_id: str,
        db: Optional[Session] = None,
    ) -> bool:
        """Return True if member_id is registered in the team roster (in-memory or DB)."""
        return member_id in self._get_roster(team_id, db=db)

    # ------------------------------------------------------------------
    # Auto-Matching
    # ------------------------------------------------------------------

    def auto_match_from_commits(
        self,
        team_id: str,
        commits: List[MinedCommit],
        db: Optional[Session] = None,
    ) -> int:
        """Attempt to automatically match commit authors to known team members.

        Matching strategy (in priority order):
          1. Exact email match against registered member email.
          2. Case-insensitive GitHub login match against commit author name.

        Persists newly resolved mappings to PostgreSQL identities table.
        """
        created = 0
        team_roster = self._get_roster(team_id, db=db)
        team_meta = self._member_meta.get(team_id, {})

        for commit in commits:
            if not commit.author:
                continue

            git_name = (commit.author.name or "").strip()
            git_email = (commit.author.email or "").lower().strip()
            if not git_email and not git_name:
                continue

            key = _mapping_key(git_email, git_name)

            # Track commit count per author key
            self._commit_counts.setdefault(team_id, {})
            self._commit_counts[team_id][key] = (
                self._commit_counts[team_id].get(key, 0) + 1
            )

            # Skip if already mapped
            if key in self._mappings.get(team_id, {}):
                continue

            # Try to find a matching member
            matched_member_id: Optional[str] = None
            for member_id in team_roster:
                meta = team_meta.get(member_id, {})
                member_email = meta.get("email", "")
                member_login = meta.get("github_login", "")

                # Priority 1: exact email match
                if member_email and git_email and git_email == member_email:
                    matched_member_id = member_id
                    break

                # Priority 2: GitHub login matches commit author name (case-insensitive)
                if (
                    member_login
                    and git_name
                    and git_name.lower() == member_login.lower()
                ):
                    matched_member_id = member_id
                    break

            if matched_member_id:
                rec_id = f"idmap_{uuid.uuid4().hex[:12]}"
                now = datetime.now(timezone.utc)
                record = IdentityMappingRecord(
                    id=rec_id,
                    team_id=team_id,
                    git_name=git_name,
                    git_email=git_email,
                    member_id=matched_member_id,
                    mapped_by="system:auto_match",
                    mapped_at=now,
                    is_bot=False,
                    is_manual=False,
                )

                # Persist to PostgreSQL if database is available
                with self._get_session(db) as session:
                    if session is not None:
                        try:
                            # Check if identity row already exists
                            db_ident = (
                                session.query(Identity)
                                .filter(
                                    Identity.team_id == team_id,
                                    func.lower(Identity.git_email) == git_email,
                                    func.lower(Identity.git_name) == git_name.lower(),
                                )
                                .first()
                            )
                            if db_ident is not None:
                                db_ident.member_id = matched_member_id
                                db_ident.mapped_by = "system:auto_match"
                                db_ident.mapped_at = now
                                db_ident.is_manual = False
                                record.id = db_ident.id
                            else:
                                new_ident = Identity(
                                    id=rec_id,
                                    team_id=team_id,
                                    git_name=git_name,
                                    git_email=git_email,
                                    member_id=matched_member_id,
                                    is_bot=False,
                                    mapped_by="system:auto_match",
                                    mapped_at=now,
                                    is_manual=False,
                                )
                                session.add(new_ident)
                            session.commit()
                            logger.debug(f"[IdentityService] Persisted auto-match to DB: {record.id}")
                        except Exception as exc:
                            logger.debug(f"[IdentityService] DB auto-match persist failed: {exc}")
                            try:
                                session.rollback()
                            except Exception:
                                pass

                self._mappings.setdefault(team_id, {})[key] = record
                created += 1
                logger.info(
                    f"[IdentityService] Auto-matched '{git_name}' <{git_email}> "
                    f"→ member '{matched_member_id}' in team '{team_id}'"
                )

        if created > 0:
            try:
                from app.services.aiml.service import invalidate_cached_analysis
                invalidate_cached_analysis(team_id)
            except Exception as exc:
                logger.debug(f"[IdentityService] Could not invalidate cache for team '{team_id}': {exc}")

        return created

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def get_all_mappings(
        self,
        team_id: str,
        db: Optional[Session] = None,
    ) -> List[IdentityMappingRecord]:
        """Return all resolved identity mappings for the given team from DB/cache."""
        with self._get_session(db) as session:
            if session is not None:
                try:
                    db_identities = (
                        session.query(Identity)
                        .filter(Identity.team_id == team_id)
                        .all()
                    )
                    for r in db_identities:
                        key = _mapping_key(r.git_email, r.git_name)
                        if r.is_bot or r.member_id:
                            rec = IdentityMappingRecord(
                                id=r.id,
                                team_id=r.team_id,
                                git_name=r.git_name,
                                git_email=r.git_email,
                                member_id=r.member_id or "",
                                mapped_by=r.mapped_by or "system",
                                mapped_at=r.mapped_at or datetime.now(timezone.utc),
                                is_bot=r.is_bot,
                                is_manual=r.is_manual,
                            )
                            self._mappings.setdefault(team_id, {})[key] = rec
                except Exception as exc:
                    logger.debug(f"[IdentityService] DB query failed in get_all_mappings: {exc}")

        return list(self._mappings.get(team_id, {}).values())

    def get_unmatched(
        self,
        team_id: str,
        db: Optional[Session] = None,
    ) -> List[UnmatchedIdentity]:
        """Return git identities seen in commits that have no mapping."""
        # Sync mappings first
        self.get_all_mappings(team_id, db=db)

        mapped_keys = set(self._mappings.get(team_id, {}).keys())
        counts = dict(self._commit_counts.get(team_id, {}))
        team_meta = self._member_meta.get(team_id, {})

        # Also check DB for unmapped identities and commit counts
        with self._get_session(db) as session:
            if session is not None:
                try:
                    db_unmatched_identities = (
                        session.query(Identity)
                        .filter(
                            Identity.team_id == team_id,
                            Identity.member_id.is_(None),
                            Identity.is_bot.is_(False),
                        )
                        .all()
                    )
                    for ident in db_unmatched_identities:
                        key = _mapping_key(ident.git_email, ident.git_name)
                        if key not in counts:
                            c_count = (
                                session.query(Commit)
                                .filter(Commit.team_id == team_id, Commit.identity_id == ident.id)
                                .count()
                            )
                            counts[key] = c_count
                except Exception as exc:
                    logger.debug(f"[IdentityService] DB unmatched query failed: {exc}")

        unmatched: List[UnmatchedIdentity] = []
        for key, count in counts.items():
            if key in mapped_keys:
                continue

            parts = key.split("|", 1)
            git_email = parts[0] if len(parts) > 0 else ""
            git_name = parts[1] if len(parts) > 1 else ""

            # Suggest possible members (simple heuristic: shared email domain or username similarity)
            possible: List[str] = []
            for member_id, meta in team_meta.items():
                m_email = meta.get("email", "")
                m_login = meta.get("github_login", "")
                if git_email and m_email:
                    git_domain = git_email.split("@")[-1] if "@" in git_email else ""
                    m_domain = m_email.split("@")[-1] if "@" in m_email else ""
                    if git_domain and git_domain == m_domain:
                        possible.append(member_id)
                        continue
                if m_login and git_name and m_login.lower() in git_name.lower():
                    possible.append(member_id)

            unmatched.append(
                UnmatchedIdentity(
                    git_name=git_name,
                    git_email=git_email,
                    commit_count=count,
                    possible_members=list(set(possible)),
                )
            )

        return unmatched

    def get_mapping_list_response(
        self,
        team_id: str,
        db: Optional[Session] = None,
    ) -> IdentityMappingListResponse:
        """Build the full IdentityMappingListResponse for a team."""
        all_mappings = self.get_all_mappings(team_id, db=db)
        unmatched = self.get_unmatched(team_id, db=db)
        return IdentityMappingListResponse(
            team_id=team_id,
            total_mappings=len(all_mappings),
            total_unmatched=len(unmatched),
            mappings=all_mappings,
            unmatched=unmatched,
        )

    def get_team_aiml_members(
        self,
        team_id: str,
        db: Optional[Session] = None,
    ) -> List[AIMLMemberInput]:
        """Aggregate actual registered team members and their mapped non-bot Git emails.

        Rules:
          - Only returns actually registered members in the team roster.
          - Never fabricates or invents fake members.
          - Excludes any identities flagged as is_bot=True.
          - Collects all mapped Git emails and registered profile emails.
          - Returns an empty list if no members are registered.
        """
        roster = sorted(self._get_roster(team_id, db=db))
        if not roster:
            return []

        team_mappings = self._mappings.get(team_id, {})
        team_meta = self._member_meta.get(team_id, {})

        member_emails: Dict[str, set] = {m_id: set() for m_id in roster}
        for record in team_mappings.values():
            if record.is_bot:
                continue
            if record.member_id in member_emails and record.git_email:
                email = record.git_email.strip().lower()
                if email:
                    member_emails[record.member_id].add(email)

        for m_id in roster:
            meta_email = team_meta.get(m_id, {}).get("email", "").strip().lower()
            if meta_email:
                member_emails[m_id].add(meta_email)

        return [
            AIMLMemberInput(
                member_id=m_id,
                emails=sorted(member_emails[m_id]),
            )
            for m_id in roster
        ]

    # ------------------------------------------------------------------
    # Manual Mapping (Instructor Action)
    # ------------------------------------------------------------------

    def apply_manual_mapping(
        self,
        team_id: str,
        git_name: str,
        git_email: str,
        member_id: str,
        actor_id: str,
        is_bot: bool = False,
        db: Optional[Session] = None,
    ) -> Tuple[IdentityMappingRecord, bool]:
        """Apply an instructor-submitted manual identity mapping with DB persistence.

        Validation rules enforced:
          1. member_id must exist in the team roster (422 if not).
          2. Same git identity already mapped to the SAME member → idempotent, return existing record.
          3. Same git identity mapped to a DIFFERENT member → 409 Conflict.
        """
        # Validation 1: member must be in roster
        if not self._member_is_in_team(team_id, member_id, db=db):
            raise ValueError(
                f"member_not_in_team|member_id={member_id}|team_id={team_id}"
            )

        key = _mapping_key(git_email, git_name)
        existing = self._mappings.get(team_id, {}).get(key)

        now = datetime.now(timezone.utc)
        record_id = f"idmap_{uuid.uuid4().hex[:12]}"

        # Check DB for existing mapping if session available
        with self._get_session(db) as session:
            if session is not None:
                try:
                    db_ident = (
                        session.query(Identity)
                        .filter(
                            Identity.team_id == team_id,
                            func.lower(Identity.git_email) == git_email.lower().strip(),
                            func.lower(Identity.git_name) == git_name.lower().strip(),
                        )
                        .first()
                    )
                    if db_ident is not None:
                        # Existing record in DB
                        if db_ident.member_id == member_id and db_ident.is_bot == is_bot:
                            logger.info(
                                f"[IdentityService] Duplicate manual mapping ignored (idempotent DB): "
                                f"'{git_name}' <{git_email}> → '{member_id}' in team '{team_id}'"
                            )
                            existing_rec = IdentityMappingRecord(
                                id=db_ident.id,
                                team_id=db_ident.team_id,
                                git_name=db_ident.git_name,
                                git_email=db_ident.git_email,
                                member_id=db_ident.member_id or "",
                                mapped_by=db_ident.mapped_by or actor_id,
                                mapped_at=db_ident.mapped_at or now,
                                is_bot=db_ident.is_bot,
                                is_manual=db_ident.is_manual,
                            )
                            self._mappings.setdefault(team_id, {})[key] = existing_rec
                            return existing_rec, False

                        if db_ident.member_id and db_ident.member_id != member_id:
                            raise ValueError(
                                f"conflict|git_email={git_email}|current_member={db_ident.member_id}|"
                                f"requested_member={member_id}"
                            )

                        # Update existing identity row with manual mapping
                        db_ident.member_id = member_id
                        db_ident.mapped_by = actor_id
                        db_ident.mapped_at = now
                        db_ident.is_bot = is_bot
                        db_ident.is_manual = True
                        record_id = db_ident.id
                        session.commit()
                    else:
                        # Insert new identity row into DB
                        new_ident = Identity(
                            id=record_id,
                            team_id=team_id,
                            git_name=git_name,
                            git_email=git_email,
                            member_id=member_id,
                            is_bot=is_bot,
                            mapped_by=actor_id,
                            mapped_at=now,
                            is_manual=True,
                        )
                        session.add(new_ident)
                        session.commit()

                    logger.debug(f"[IdentityService] Persisted manual mapping to DB: {record_id}")
                except ValueError:
                    raise
                except Exception as exc:
                    logger.debug(f"[IdentityService] DB manual mapping persist failed: {exc}")
                    try:
                        session.rollback()
                    except Exception:
                        pass

        # Validation 2: duplicate in cache (same target member) → idempotent
        if existing is not None and existing.member_id == member_id:
            logger.info(
                f"[IdentityService] Duplicate manual mapping ignored (idempotent): "
                f"'{git_name}' <{git_email}> → '{member_id}' in team '{team_id}'"
            )
            return existing, False

        # Validation 3: conflict in cache (same git identity → different member)
        if existing is not None and existing.member_id and existing.member_id != member_id:
            raise ValueError(
                f"conflict|git_email={git_email}|current_member={existing.member_id}|"
                f"requested_member={member_id}"
            )

        # Create new mapping record
        record = IdentityMappingRecord(
            id=record_id,
            team_id=team_id,
            git_name=git_name,
            git_email=git_email,
            member_id=member_id,
            mapped_by=actor_id,
            mapped_at=now,
            is_bot=is_bot,
            is_manual=True,
        )
        self._mappings.setdefault(team_id, {})[key] = record

        # Audit log — mandatory for all manual corrections (Section 6.6)
        audit_service = get_audit_service()
        audit_service.log_action(
            actor_id=actor_id,
            action="IDENTITY_MAPPED_MANUALLY",
            target=f"team:{team_id}",
            details={
                "mapping_id": record.id,
                "git_name": git_name,
                "git_email": git_email,
                "member_id": member_id,
                "is_bot": is_bot,
            },
        )

        logger.info(
            f"[IdentityService] Manual mapping created: '{git_name}' <{git_email}> "
            f"→ '{member_id}' in team '{team_id}' by instructor '{actor_id}'"
        )

        # Invalidate any cached analysis scores since member attribution has changed
        try:
            from app.services.aiml.service import invalidate_cached_analysis
            invalidate_cached_analysis(team_id)
        except Exception as exc:
            logger.debug(f"[IdentityService] Could not invalidate cache for team '{team_id}': {exc}")

        return record, True

    def purge_team_cache(self, team_id: str) -> None:
        """Evict cached identity mappings and rosters for a deleted team."""
        self._mappings.pop(team_id, None)
        self._rosters.pop(team_id, None)
        self._member_meta.pop(team_id, None)
        self._commit_counts.pop(team_id, None)

    def clear_team(self, team_id: str, db: Optional[Session] = None) -> None:
        """Remove in-memory data for a team. For test teams, also cleans DB rows."""
        self._mappings.pop(team_id, None)
        self._rosters.pop(team_id, None)
        self._member_meta.pop(team_id, None)
        self._commit_counts.pop(team_id, None)

        # Only clean up database rows if this is a temporary test team
        if team_id.startswith("t_") or "test" in team_id:
            with self._get_session(db) as session:
                if session is not None:
                    try:
                        session.query(Identity).filter(Identity.team_id == team_id).delete()
                        session.commit()
                    except Exception:
                        try:
                            session.rollback()
                        except Exception:
                            pass

        try:
            from app.services.aiml.service import invalidate_cached_analysis
            invalidate_cached_analysis(team_id)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Singleton factory
# ---------------------------------------------------------------------------

_identity_service_instance: Optional[IdentityMappingService] = None


def get_identity_service() -> IdentityMappingService:
    """Return the application-wide singleton IdentityMappingService."""
    global _identity_service_instance
    if _identity_service_instance is None:
        _identity_service_instance = IdentityMappingService()
    return _identity_service_instance
