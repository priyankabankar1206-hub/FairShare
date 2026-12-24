"""FastAPI main application entry point.

Configures application lifecycle, CORS middleware, global error handling,
and mounts API v1 modular routers.
"""

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import settings
from app.api.v1.router import api_router
from app.db.session import get_db
from app.schemas.health import HealthResponse
from app.services.github.daily_sync_service import get_daily_sync_scheduler
from app.services.job_service import get_job_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management for startup and shutdown events."""
    # Startup: logging, interrupted job recovery, and optional daily sync scheduler
    print(f"[FairShare] Starting {settings.APP_NAME} in '{settings.ENVIRONMENT}' mode...")
    get_job_service()
    scheduler = get_daily_sync_scheduler() if settings.ENABLE_DAILY_SYNC else None
    if scheduler is not None:
        scheduler.start()
    yield
    # Shutdown: clean up any remaining temp files or open pools
    if scheduler is not None:
        await scheduler.stop()
    print("[FairShare] Shutting down backend service.")


def create_app(app_settings=settings) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    is_prod = app_settings.ENVIRONMENT.lower() == "production"
    if is_prod and any(origin.strip() == "*" for origin in app_settings.ALLOWED_ORIGINS):
        raise ValueError(
            "Wildcard '*' in ALLOWED_ORIGINS is forbidden in production."
        )

    application = FastAPI(
        title=app_settings.APP_NAME,
        description=(
            "Backend API for FairShare: A contribution analysis platform for team software projects "
            "using code-aware graph neural networks and gaming-resistant metric analysis."
        ),
        version="0.1.0",
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
        lifespan=lifespan,
    )

    # Configure CORS Middleware with explicit allowlists
    if app_settings.ALLOWED_ORIGINS:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=app_settings.ALLOWED_ORIGINS,
            allow_credentials=True,
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=[
                "Authorization",
                "Content-Type",
                "X-Hub-Signature-256",
                "X-GitHub-Event",
                "X-GitHub-Delivery",
            ],
        )

    return application


app = create_app(settings)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """Attach standard HTTP security headers to all API responses."""
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Cache-Control", "no-store")
    if settings.ENVIRONMENT.lower() == "production":
        response.headers.setdefault(
            "Strict-Transport-Security",
            "max-age=31536000; includeSubDomains",
        )
    return response

# Mount API v1 router
app.include_router(api_router, prefix=settings.API_V1_STR)


# Top-level root health endpoint for monitoring convenience
@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Root Health Check",
)
async def root_health() -> HealthResponse:
    """Convenience alias for /api/v1/health."""
    return HealthResponse(
        status="ok",
        app_name=settings.APP_NAME,
        environment=settings.ENVIRONMENT,
        version="0.1.0",
        database_status="pending_database_team",
    )


@app.get(
    "/ready",
    tags=["Health"],
    summary="Database Readiness Check",
    description="Executes a lightweight PostgreSQL SELECT 1 to verify database connectivity.",
)
async def readiness_check(db: Optional[Session] = Depends(get_db)) -> dict:
    """Verify PostgreSQL connectivity without exposing internal details."""
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable.",
        )
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable.",
        )
    return {"status": "ready", "database_status": "connected"}
