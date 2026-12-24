"""Team Data Cleanup and Deletion Service (Section 6.6 & Section 7.3).

Executes comprehensive team data purging on request:
1. Validates team_id against path traversal and verifies team existence in PostgreSQL.
2. Deletes relational records from PostgreSQL inside a committed transaction using
   ON DELETE CASCADE across all team-owned child/grandchild tables (preserving
   `users` and `audit_log` records).
3. Deletes filesystem storage strictly after DB commit:
   - `data/{team_id}/` (`raw/`, `features/`, `graphs/`, `analysis/`)
   - Exact team-scoped temporary clone folders under `temp_repos/`
4. Purges in-memory caches for consent, jobs, identities, notes, surveys, and reports.
5. Records an audit log entry (`TEAM_DATA_DELETED`) and reports filesystem status honestly.
"""

import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

from sqlalchemy.orm import Session

from app.models.team import Team
from app.schemas.consent import TeamDeletionResponse
from app.services.aiml.service import validate_safe_team_id
from app.services.audit_service import AuditLogService, get_audit_service
from app.services.consent_service import ConsentService, get_consent_service
from app.services.team_service import TeamNotFoundError

logger = logging.getLogger("fairshare.cleanup")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)


class TeamDataCleanupService:
    """Orchestrates safe team data deletion across PostgreSQL, filesystem, and caches."""

    def __init__(
        self,
        base_data_dir: Optional[str] = None,
        temp_repos_dir: Optional[str] = None,
        audit_service: Optional[AuditLogService] = None,
        consent_service: Optional[ConsentService] = None,
    ):
        self.base_data_dir = Path(base_data_dir or "data")
        self.temp_repos_dir = Path(temp_repos_dir or "temp_repos")
        self.audit = audit_service or get_audit_service()
        self.consent = consent_service or get_consent_service()

    def _collect_temp_repo_dirs(self, safe_team_id: str) -> List[Path]:
        """Return only directories inside temp_repos_dir strictly belonging to safe_team_id."""
        if not self.temp_repos_dir.exists():
            return []

        temp_root = self.temp_repos_dir.resolve()
        exact_names = {safe_team_id, f"fairshare_clone_{safe_team_id}"}
        prefixes = (f"{safe_team_id}_", f"fairshare_clone_{safe_team_id}_")

        matches: List[Path] = []
        for entry in temp_root.iterdir():
            if not entry.is_dir():
                continue
            resolved = entry.resolve()
            if resolved.parent != temp_root:
                continue
            if entry.name in exact_names or entry.name.startswith(prefixes):
                matches.append(resolved)
        return matches

    def purge_team_filesystem_checked(self, team_id: str) -> Tuple[List[str], List[str]]:
        """Delete filesystem artifacts for a team and return (deleted_paths, failed_paths)."""
        safe_team_id = validate_safe_team_id(team_id)
        deleted_paths: List[str] = []
        failed_paths: List[str] = []

        base_root = self.base_data_dir.resolve()
        team_data_path = (base_root / safe_team_id).resolve()
        if team_data_path.parent != base_root:
            raise ValueError(f"Unsafe resolved path for team '{team_id}'.")

        candidates: List[Path] = []
        if team_data_path.exists():
            candidates.append(team_data_path)
        candidates.extend(self._collect_temp_repo_dirs(safe_team_id))

        for target in candidates:
            try:
                shutil.rmtree(target)
                if target.exists():
                    failed_paths.append(str(target))
                else:
                    deleted_paths.append(str(target))
            except OSError as exc:
                logger.warning(f"[Cleanup] Failed to delete '{target}' for team '{safe_team_id}': {exc}")
                failed_paths.append(str(target))

        return deleted_paths, failed_paths

    def purge_team_filesystem(self, team_id: str) -> List[str]:
        """Safely delete all file storage and exact-scoped temporary clones for a team."""
        deleted_paths, _ = self.purge_team_filesystem_checked(team_id)
        return deleted_paths

    def _purge_in_memory_caches(self, safe_team_id: str) -> None:
        """Clear in-memory caches associated with the deleted team."""
        from app.services.identity_service import get_identity_service
        from app.services.job_service import get_job_service
        from app.services.note_service import get_note_service
        from app.services.report_service import get_report_service
        from app.services.survey_service import get_survey_service

        self.consent.delete_team_consent(safe_team_id, db=None)
        get_job_service().purge_team_cache(safe_team_id)
        get_identity_service().purge_team_cache(safe_team_id)
        get_note_service().purge_team_cache(safe_team_id)
        get_survey_service().purge_team_cache(safe_team_id)
        get_report_service().purge_team_cache(safe_team_id)

    def cleanup_orphaned_clones(self, max_age_seconds: int = 3600) -> dict:
        """Safely clean up orphaned temporary repository clones and report status accurately."""
        from app.services.storage import storage_manager

        return storage_manager.cleanup_orphaned_clones(max_age_seconds=max_age_seconds)

    def delete_team_data(
        self,
        team_id: str,
        actor_id: str,
        db: Optional[Session] = None,
        actor_login: Optional[str] = None,
        actor_role: Optional[str] = None,
    ) -> TeamDeletionResponse:
        """Delete a team from PostgreSQL (ON DELETE CASCADE), then purge filesystem & caches."""
        safe_team_id = validate_safe_team_id(team_id)
        if db is None:
            raise RuntimeError("Database session is required for team data deletion.")

        team = db.query(Team).filter(Team.id == safe_team_id).first()
        if team is None:
            raise TeamNotFoundError(f"Team '{safe_team_id}' not found.")

        # Commit relational deletion before removing filesystem artifacts
        try:
            db.delete(team)
            db.commit()
        except Exception:
            db.rollback()
            raise

        deleted_paths, failed_paths = self.purge_team_filesystem_checked(safe_team_id)
        self._purge_in_memory_caches(safe_team_id)

        filesystem_cleaned = len(failed_paths) == 0
        db_status = "cascaded_database_deletion_executed"
        overall_status = "completed" if filesystem_cleaned else "partially_completed"

        audit_id = self.audit.log_action(
            actor_id=actor_id,
            action="TEAM_DATA_DELETED",
            target=f"team:{safe_team_id}",
            details={
                "deleted_paths": deleted_paths,
                "failed_paths": failed_paths,
                "db_status": db_status,
                "overall_status": overall_status,
                "filesystem_cleaned": filesystem_cleaned,
            },
            db=db,
            actor_login=actor_login,
            actor_role=actor_role,
        )

        return TeamDeletionResponse(
            team_id=safe_team_id,
            status=overall_status,
            database_status=db_status,
            filesystem_cleaned=filesystem_cleaned,
            deleted_paths=deleted_paths,
            audit_log_id=audit_id,
            deleted_at=datetime.now(timezone.utc),
        )


_cleanup_service_instance: Optional[TeamDataCleanupService] = None


def get_cleanup_service() -> TeamDataCleanupService:
    global _cleanup_service_instance
    if _cleanup_service_instance is None:
        _cleanup_service_instance = TeamDataCleanupService()
    return _cleanup_service_instance
