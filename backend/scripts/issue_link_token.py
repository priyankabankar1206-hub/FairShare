"""Admin-only CLI for issuing short-lived, single-use GitHub account-link tokens.

Usage:
    python scripts/issue_link_token.py --user-id <existing_user_id> [--expires-minutes 15]

Security:
  - Requires direct server/database access (never exposed via public HTTP endpoints).
  - Refuses to issue tokens for non-existent users or users already linked to a GitHub ID.
  - Prints the token once to stdout for out-of-band delivery and never logs it.
"""

import argparse
import os
import sys

from sqlalchemy.orm import Session

sys.path.insert(0, os.path.realpath(os.path.join(os.path.dirname(__file__), "..")))

from app.core.security import create_link_verification_token
from app.db.session import SessionLocal
from app.models.team import User


def issue_link_token_for_user(
    db: Session,
    user_id: str,
    expires_minutes: int = 15,
) -> str:
    """Validate an unlinked user in PostgreSQL and mint a short-lived link token."""
    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        raise ValueError(f"User '{user_id}' does not exist.")
    if user.github_id is not None:
        raise ValueError(f"User '{user_id}' is already linked to a GitHub account.")
    if expires_minutes <= 0 or expires_minutes > 60:
        raise ValueError("expires_minutes must be between 1 and 60.")

    return create_link_verification_token(
        user_id=user.id,
        expires_minutes=expires_minutes,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Issue a single-use GitHub account-link verification token for an existing user."
    )
    parser.add_argument("--user-id", required=True, help="Existing FairShare users.id")
    parser.add_argument(
        "--expires-minutes",
        type=int,
        default=15,
        help="Token lifetime in minutes (1-60, default 15)",
    )
    args = parser.parse_args()

    db = SessionLocal()
    try:
        token = issue_link_token_for_user(
            db=db,
            user_id=args.user_id.strip(),
            expires_minutes=args.expires_minutes,
        )
        print(token)
        return 0
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
