"""PostgreSQL session-level advisory lock for multi-instance sync safety (Task 7)."""

import hashlib
import logging
from typing import Optional

from sqlalchemy import text
from sqlalchemy.engine import Connection, Engine

from app.db.session import get_engine

logger = logging.getLogger("fairshare.github.sync_lock")


def team_advisory_lock_key(team_id: str) -> int:
    """Compute a deterministic signed 64-bit PostgreSQL advisory lock key for team_id."""
    digest = hashlib.sha256(f"fairshare_sync:{team_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=True)


class TeamSyncAdvisoryLock:
    """Holds a PostgreSQL session-level advisory lock on a dedicated, pinned connection."""

    def __init__(self, team_id: str, engine: Optional[Engine] = None):
        self.team_id = team_id
        self.lock_key = team_advisory_lock_key(team_id)
        self._engine = engine
        self._conn: Optional[Connection] = None
        self._acquired = False

    @property
    def is_acquired(self) -> bool:
        return self._acquired

    def acquire(self) -> bool:
        """Attempt non-blocking pg_try_advisory_lock on a pinned connection."""
        if self._acquired:
            return True
        engine = self._engine or get_engine()
        conn: Optional[Connection] = None
        try:
            conn = engine.connect()
            acquired = bool(
                conn.execute(
                    text("SELECT pg_try_advisory_lock(:key)"),
                    {"key": self.lock_key},
                ).scalar()
            )
            if not acquired:
                conn.close()
                return False
            self._conn = conn
            self._acquired = True
            return True
        except Exception as exc:
            logger.warning(
                f"[SyncLock] Failed to acquire advisory lock for team '{self.team_id}': {exc}"
            )
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            return False

    def release(self) -> None:
        """Release the advisory lock and close the pinned connection."""
        conn = self._conn
        was_acquired = self._acquired
        self._conn = None
        self._acquired = False
        if conn is None:
            return
        try:
            if was_acquired:
                conn.execute(
                    text("SELECT pg_advisory_unlock(:key)"),
                    {"key": self.lock_key},
                )
        except Exception as exc:
            logger.warning(
                f"[SyncLock] Failed to unlock advisory lock for team '{self.team_id}': {exc}"
            )
            try:
                conn.invalidate()
            except Exception:
                pass
        finally:
            try:
                conn.close()
            except Exception:
                pass


def is_team_sync_locked(team_id: str, engine: Optional[Engine] = None) -> bool:
    """Return True if another PostgreSQL session currently holds the team's sync advisory lock."""
    lock = TeamSyncAdvisoryLock(team_id, engine=engine)
    if lock.acquire():
        lock.release()
        return False
    return True
