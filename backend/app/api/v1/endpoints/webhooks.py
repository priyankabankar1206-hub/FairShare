"""GitHub Webhook endpoint (Task 6)."""

import json
import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import get_db
from app.services.github.ingestion import get_ingestion_orchestrator
from app.services.github.webhook_service import (
    GitHubWebhookService,
    get_webhook_service,
    is_webhook_secret_configured,
    verify_github_signature,
)

logger = logging.getLogger("fairshare.github.webhooks")
router = APIRouter()


@router.post(
    "/webhooks/github",
    summary="Receive GitHub webhook events",
    description=(
        "Verifies HMAC SHA-256 signature, records delivery idempotently, and "
        "dispatches asynchronous repository sync jobs for consented teams."
    ),
)
async def receive_github_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    db: Optional[Session] = Depends(get_db),
    webhook_service: GitHubWebhookService = Depends(get_webhook_service),
) -> JSONResponse:
    # 1. Fail closed when webhook secret is missing or placeholder
    secret = settings.GITHUB_WEBHOOK_SECRET
    if not is_webhook_secret_configured(secret):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GitHub webhook receiver is not configured.",
        )

    # 2. Verify HMAC SHA-256 signature over raw bytes before parsing payload
    raw_body = await request.body()
    signature_header = request.headers.get("X-Hub-Signature-256")
    if not verify_github_signature(raw_body, signature_header, secret):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing webhook signature.",
        )

    # 3. Validate required GitHub headers
    event_type = (request.headers.get("X-GitHub-Event") or "").strip()
    delivery_id = (request.headers.get("X-GitHub-Delivery") or "").strip()
    if not event_type:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing X-GitHub-Event header.",
        )
    if not delivery_id or len(delivery_id) > 100:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing or invalid X-GitHub-Delivery header.",
        )

    # 4. Parse JSON body
    try:
        payload: Any = json.loads(raw_body.decode("utf-8")) if raw_body else {}
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid JSON webhook payload.",
        ) from exc
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Webhook payload must be a JSON object.",
        )

    # 5. Require database availability for idempotency & team lookup
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while processing GitHub webhook.",
        )

    try:
        result = webhook_service.process_delivery(
            delivery_id=delivery_id,
            event_type=event_type,
            payload=payload,
            db=db,
        )
    except SQLAlchemyError as db_err:
        logger.warning(f"[Webhook] Database error for delivery '{delivery_id}': {db_err}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while processing GitHub webhook.",
        ) from db_err

    # 6. Dispatch asynchronous sync jobs without blocking the HTTP response
    orchestrator = get_ingestion_orchestrator()
    dispatched_jobs: List[Dict[str, str]] = []
    for item in result.dispatches:
        background_tasks.add_task(
            orchestrator.execute_sync,
            job_id=item.job_id,
            team_id=item.team_id,
            repo_url=item.repo_url,
            resume=True,
        )
        dispatched_jobs.append({"team_id": item.team_id, "job_id": item.job_id})

    body: Dict[str, Any] = {
        "status": result.status,
        "delivery_id": result.delivery_id,
        "event": result.event_type,
        "message": result.message,
    }
    if dispatched_jobs:
        body["jobs"] = dispatched_jobs

    return JSONResponse(status_code=result.http_status, content=body)
