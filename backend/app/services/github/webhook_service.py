"""GitHub Webhook verification, idempotency tracking, and sync dispatch service (Task 6)."""

import hashlib
import hmac
import logging
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.operational import WebhookDelivery
from app.models.team import Team
from app.services.consent_service import ConsentService, get_consent_service
from app.services.github.client import parse_repo_url
from app.services.job_service import JobService, get_job_service

logger = logging.getLogger("fairshare.github.webhooks")

SUPPORTED_WEBHOOK_EVENTS = frozenset(
    {
        "ping",
        "push",
        "pull_request",
        "pull_request_review",
        "pull_request_review_comment",
        "issues",
    }
)

_PLACEHOLDER_MARKERS = (
    "placeholder",
    "change_me",
    "change_in_production",
    "insecure",
    "your_webhook_secret",
)


@dataclass
class WebhookDispatchItem:
    """Single asynchronous ingestion dispatch queued from a webhook delivery."""

    team_id: str
    job_id: str
    repo_url: str


@dataclass
class WebhookProcessResult:
    """Structured outcome returned by GitHubWebhookService.process_delivery."""

    status: str
    http_status: int
    delivery_id: str
    event_type: str
    message: str
    dispatches: List[WebhookDispatchItem] = field(default_factory=list)


def is_webhook_secret_configured(secret: Optional[str]) -> bool:
    """Return True only when a non-empty, non-placeholder webhook secret is configured."""
    if not secret or not isinstance(secret, str):
        return False
    cleaned = secret.strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    return not any(marker in lowered for marker in _PLACEHOLDER_MARKERS)


def verify_github_signature(
    raw_body: bytes,
    signature_header: Optional[str],
    secret: str,
) -> bool:
    """Verify GitHub X-Hub-Signature-256 HMAC SHA-256 signature using constant-time compare."""
    if not signature_header or not isinstance(signature_header, str):
        return False
    if not signature_header.startswith("sha256="):
        return False
    if not is_webhook_secret_configured(secret):
        return False

    provided_digest = signature_header[len("sha256=") :].strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", provided_digest):
        return False

    expected_digest = hmac.new(
        secret.encode("utf-8"),
        raw_body,
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected_digest, provided_digest)


def normalize_repo_full_name(url_or_name: Optional[str]) -> Optional[str]:
    """Normalize a GitHub repository URL or 'owner/repo' string to lowercase 'owner/repo'."""
    if not url_or_name or not isinstance(url_or_name, str):
        return None
    cleaned = url_or_name.strip().rstrip("/")
    if not cleaned:
        return None

    # Use existing parser when given a URL
    if "://" in cleaned or cleaned.startswith("github.com/"):
        try:
            owner, repo = parse_repo_url(cleaned)
            return f"{owner.lower()}/{repo.lower()}"
        except Exception:
            pass

    if cleaned.endswith(".git"):
        cleaned = cleaned[:-4]

    match = re.fullmatch(r"([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+)", cleaned)
    if match:
        return f"{match.group(1).lower()}/{match.group(2).lower()}"
    return None


def extract_repo_info(payload: Dict[str, Any]) -> tuple[Optional[str], Optional[str]]:
    """Extract normalized (repo_full_name, repo_url) from a GitHub webhook JSON payload."""
    repo_obj = payload.get("repository")
    if not isinstance(repo_obj, dict):
        return None, None

    full_name = normalize_repo_full_name(repo_obj.get("full_name"))
    html_url = repo_obj.get("html_url")
    clone_url = repo_obj.get("clone_url")
    raw_url = html_url or clone_url

    if not full_name and isinstance(raw_url, str):
        full_name = normalize_repo_full_name(raw_url)

    repo_url: Optional[str] = None
    if isinstance(raw_url, str) and raw_url.strip():
        repo_url = raw_url.strip()
        if repo_url.endswith(".git"):
            repo_url = repo_url[:-4]
    elif full_name:
        repo_url = f"https://github.com/{full_name}"

    return full_name, repo_url


class GitHubWebhookService:
    """Handles idempotent recording, matching, consent checking, and job dispatch for webhooks."""

    def __init__(
        self,
        job_service: Optional[JobService] = None,
        consent_service: Optional[ConsentService] = None,
    ):
        self.jobs = job_service or get_job_service()
        self.consent = consent_service or get_consent_service()

    def find_matching_teams(self, repo_full_name: str, db: Session) -> List[Team]:
        """Return all PostgreSQL Team records whose normalized repo_url matches repo_full_name."""
        target = normalize_repo_full_name(repo_full_name)
        if not target:
            return []
        teams = db.query(Team).all()
        return [
            team
            for team in teams
            if normalize_repo_full_name(team.repo_url) == target
        ]

    def _claim_delivery(
        self,
        delivery_id: str,
        event_type: str,
        repo_full_name: Optional[str],
        initial_status: str,
        db: Session,
    ) -> Optional[WebhookDelivery]:
        """Atomically insert a WebhookDelivery row. Returns None on duplicate delivery_id."""
        record = WebhookDelivery(
            id=str(uuid.uuid4()),
            delivery_id=delivery_id,
            event_type=event_type,
            repo_full_name=repo_full_name,
            status=initial_status,
        )
        db.add(record)
        try:
            db.commit()
            db.refresh(record)
            return record
        except IntegrityError:
            db.rollback()
            logger.info(
                f"[Webhook] Duplicate delivery '{delivery_id}' for event '{event_type}' ignored."
            )
            return None

    def _update_delivery(
        self,
        record: WebhookDelivery,
        db: Session,
        *,
        status: str,
        team_id: Optional[str] = None,
        job_id: Optional[str] = None,
    ) -> None:
        record.status = status
        if team_id is not None:
            record.team_id = team_id
        if job_id is not None:
            record.job_id = job_id
        db.commit()

    def process_delivery(
        self,
        *,
        delivery_id: str,
        event_type: str,
        payload: Dict[str, Any],
        db: Session,
    ) -> WebhookProcessResult:
        """Process a verified GitHub webhook delivery idempotently."""
        normalized_event = event_type.strip().lower()
        repo_full_name, payload_repo_url = extract_repo_info(payload)

        # 1. Atomically claim delivery_id to enforce idempotency across concurrent requests
        delivery = self._claim_delivery(
            delivery_id=delivery_id,
            event_type=normalized_event,
            repo_full_name=repo_full_name,
            initial_status="processing",
            db=db,
        )
        if delivery is None:
            return WebhookProcessResult(
                status="duplicate",
                http_status=200,
                delivery_id=delivery_id,
                event_type=normalized_event,
                message="Duplicate webhook delivery already processed.",
            )

        try:
            # 2. Ping event: acknowledge without creating a job
            if normalized_event == "ping":
                self._update_delivery(delivery, db, status="ping")
                return WebhookProcessResult(
                    status="ping",
                    http_status=200,
                    delivery_id=delivery_id,
                    event_type=normalized_event,
                    message="Pong.",
                )

            # 3. Unsupported event: safely ignore
            if normalized_event not in SUPPORTED_WEBHOOK_EVENTS:
                self._update_delivery(delivery, db, status="ignored")
                return WebhookProcessResult(
                    status="ignored",
                    http_status=200,
                    delivery_id=delivery_id,
                    event_type=normalized_event,
                    message=f"Unsupported event '{normalized_event}' ignored.",
                )

            # 4. Repository matching
            if not repo_full_name:
                self._update_delivery(delivery, db, status="skipped_no_repo")
                return WebhookProcessResult(
                    status="skipped_no_repo",
                    http_status=200,
                    delivery_id=delivery_id,
                    event_type=normalized_event,
                    message="Webhook payload missing valid repository information.",
                )

            matching_teams = self.find_matching_teams(repo_full_name, db)
            if not matching_teams:
                self._update_delivery(delivery, db, status="skipped_no_team")
                return WebhookProcessResult(
                    status="skipped_no_team",
                    http_status=200,
                    delivery_id=delivery_id,
                    event_type=normalized_event,
                    message=f"No registered team matched repository '{repo_full_name}'.",
                )

            if len(matching_teams) > 1:
                logger.warning(
                    f"[Webhook] Ambiguous repository '{repo_full_name}' matched "
                    f"{len(matching_teams)} teams for delivery '{delivery_id}'; skipping sync."
                )
                self._update_delivery(delivery, db, status="ambiguous_repository")
                return WebhookProcessResult(
                    status="ambiguous_repository",
                    http_status=200,
                    delivery_id=delivery_id,
                    event_type=normalized_event,
                    message=(
                        f"Repository '{repo_full_name}' matched multiple teams; "
                        "sync skipped due to ambiguous ownership."
                    ),
                )

            # 5. Consent verification & job creation for the single matching team
            team = matching_teams[0]
            if not self.consent.is_team_consented(team.id, db=db):
                logger.info(
                    f"[Webhook] Skipping team '{team.id}' for delivery '{delivery_id}': missing consent."
                )
                self._update_delivery(
                    delivery,
                    db,
                    status="skipped_no_consent",
                    team_id=team.id,
                )
                return WebhookProcessResult(
                    status="skipped_no_consent",
                    http_status=200,
                    delivery_id=delivery_id,
                    event_type=normalized_event,
                    message="Matching team lacks full member consent; sync skipped.",
                )

            sync_repo_url = payload_repo_url or team.repo_url
            job = self.jobs.acquire_sync_job(
                team_id=team.id,
                details={
                    "step": "queued",
                    "source": "github_webhook",
                    "delivery_id": delivery_id,
                    "event": normalized_event,
                    "repo_full_name": repo_full_name,
                },
                db=db,
            )
            if job is None:
                logger.info(
                    f"[Webhook] Skipping team '{team.id}' for delivery '{delivery_id}': sync already in progress."
                )
                self._update_delivery(
                    delivery,
                    db,
                    status="skipped_sync_in_progress",
                    team_id=team.id,
                )
                return WebhookProcessResult(
                    status="skipped_sync_in_progress",
                    http_status=200,
                    delivery_id=delivery_id,
                    event_type=normalized_event,
                    message="Sync already in progress for matching team; webhook skipped.",
                )
            dispatch = WebhookDispatchItem(
                team_id=team.id,
                job_id=job.id,
                repo_url=sync_repo_url,
            )
            self._update_delivery(
                delivery,
                db,
                status="accepted",
                team_id=team.id,
                job_id=job.id,
            )
            return WebhookProcessResult(
                status="accepted",
                http_status=202,
                delivery_id=delivery_id,
                event_type=normalized_event,
                message=f"Queued sync job for repository '{repo_full_name}'.",
                dispatches=[dispatch],
            )
        except Exception as exc:
            logger.warning(
                f"[Webhook] Failed processing delivery '{delivery_id}' ({normalized_event}): {exc}"
            )
            try:
                db.rollback()
                self._update_delivery(delivery, db, status="failed")
            except Exception as inner_exc:
                logger.warning(
                    f"[Webhook] Could not mark delivery '{delivery_id}' as failed: {inner_exc}"
                )
                try:
                    db.rollback()
                except Exception:
                    pass
            raise


_webhook_service_instance: Optional[GitHubWebhookService] = None


def get_webhook_service() -> GitHubWebhookService:
    """Retrieve singleton instance of GitHubWebhookService."""
    global _webhook_service_instance
    if _webhook_service_instance is None:
        _webhook_service_instance = GitHubWebhookService()
    return _webhook_service_instance
