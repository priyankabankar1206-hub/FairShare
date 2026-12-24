"""API v1 Router aggregator.

Collects and mounts all modular sub-routers under the /api/v1 prefix.
"""

from fastapi import APIRouter
from app.api.v1.endpoints import health, auth, teams, scores, jobs, identities, notes, surveys, reports, webhooks, work_logs, research

api_router = APIRouter()

# Core & Health
api_router.include_router(health.router, tags=["Health"])

# Authentication & Current User
api_router.include_router(auth.router, tags=["Auth"])

# Team & Repository Management
api_router.include_router(teams.router, tags=["Teams"])

# Scores, Evidence & Alerts
api_router.include_router(scores.router, tags=["Scores & Alerts"])

# Jobs & Background Sync
api_router.include_router(jobs.router, tags=["Jobs"])

# Identity Mapping & Manual Correction (Phase 5)
api_router.include_router(identities.router, tags=["Identities"])

# Notes & Disputes (Task B1)
api_router.include_router(notes.router, tags=["Notes & Disputes"])

# Peer Contribution Surveys (Task B2)
api_router.include_router(surveys.router, tags=["Peer Surveys"])

# PDF & CSV Reports Export (Task B3)
api_router.include_router(reports.router, tags=["Reports & Exports"])

# GitHub Webhooks (Task 6)
api_router.include_router(webhooks.router, tags=["Webhooks"])

# Manual Work Logs (Task 8)
api_router.include_router(work_logs.router, tags=["Manual Work Logs"])

# Anonymized Research Export (Task 9)
api_router.include_router(research.router, tags=["Research Export"])
