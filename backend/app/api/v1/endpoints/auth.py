
"""Authentication and user session routes (Section 6.2 & 6.3)."""

from datetime import timedelta
from typing import Dict, Any, Optional

import httpx
from fastapi import APIRouter, HTTPException, Depends, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.security import (
    create_access_token,
    decode_link_verification_token,
    TokenExpiredError,
    TokenInvalidError,
)
from app.core.config import settings
from app.api.deps import get_current_user
from app.db.session import get_db
from app.schemas.auth import (
    GitHubAuthCallbackRequest,
    GitHubLinkRequest,
    AuthTokenResponse,
    UserResponse,
    CurrentUser,
    DevTokenRequest,
)
from app.services.auth_service import (
    AuthService,
    AccountLinkConflictError,
    AccountLinkNotFoundError,
    get_auth_service,
)

router = APIRouter()


def _is_github_oauth_placeholder() -> bool:
    return (
        not settings.GITHUB_CLIENT_ID
        or not settings.GITHUB_CLIENT_SECRET
        or "placeholder" in settings.GITHUB_CLIENT_ID.lower()
        or "placeholder" in settings.GITHUB_CLIENT_SECRET.lower()
    )


async def _exchange_github_oauth_live(code: str) -> Dict[str, Any]:
    """Exchange OAuth code with GitHub APIs without any development fallback."""
    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            token_resp = await client.post(
                "https://github.com/login/oauth/access_token",
                headers={"Accept": "application/json"},
                data={
                    "client_id": settings.GITHUB_CLIENT_ID,
                    "client_secret": settings.GITHUB_CLIENT_SECRET,
                    "code": code,
                    "redirect_uri": settings.GITHUB_REDIRECT_URI,
                },
            )
        except httpx.RequestError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Could not connect to GitHub OAuth service: {exc}",
            ) from exc

        if token_resp.status_code != 200:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=(
                    "GitHub OAuth service returned "
                    f"HTTP {token_resp.status_code}"
                ),
            )

        token_data = token_resp.json()

        if "error" in token_data:
            err_desc = token_data.get(
                "error_description",
                token_data["error"],
            )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"GitHub OAuth error: {err_desc}",
            )

        access_token = token_data.get("access_token")

        if not access_token:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "GitHub OAuth exchange failed: "
                    "missing access token in response."
                ),
            )

        try:
            user_resp = await client.get(
                "https://api.github.com/user",
                headers={
                    "Authorization": f"Bearer {access_token}",
                    "Accept": "application/vnd.github.v3+json",
                },
            )
        except httpx.RequestError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Could not connect to GitHub User API: {exc}",
            ) from exc

        if user_resp.status_code != 200:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=(
                    "Failed to fetch user profile from GitHub: "
                    f"HTTP {user_resp.status_code}"
                ),
            )

        gh_user = user_resp.json()
        if not isinstance(gh_user, dict):
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="GitHub User API returned an unexpected payload.",
            )

        raw_id_val = gh_user.get("id")
        if isinstance(raw_id_val, bool) or raw_id_val is None:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="GitHub User API response missing a valid numeric user id.",
            )

        raw_gh_id = str(raw_id_val).strip()
        if not raw_gh_id or not raw_gh_id.isdigit() or int(raw_gh_id) <= 0:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="GitHub User API response missing a valid numeric user id.",
            )

        raw_login = gh_user.get("login")
        login = str(raw_login).strip() if raw_login is not None and str(raw_login).strip() else f"gh_{raw_gh_id}"
        user_id = f"gh_{raw_gh_id}"

        return {
            "id": user_id,
            "github_id": raw_gh_id,
            "login": login,
            "role": "student",
            "team_ids": [],
            "managed_team_ids": [],
            "is_dev_fallback": False,
        }


async def exchange_github_oauth_code(code: str) -> Dict[str, Any]:
    """Exchange authorization code with GitHub OAuth API and retrieve user profile.

    Supports:
    1. Real GitHub OAuth exchange when credentials are configured.
    2. Proper HTTP error mapping when GitHub rejects invalid authorization codes.
    3. Production guard: rejects mock authentication in production mode.
    4. Development fallback when credentials are default placeholders.
    """
    if _is_github_oauth_placeholder():
        if (
            settings.ENVIRONMENT.lower() == "production"
            or not settings.ENABLE_DEV_AUTH_FALLBACK
        ):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "GitHub OAuth is not configured on this server. "
                    "GITHUB_CLIENT_ID and GITHUB_CLIENT_SECRET must be set."
                ),
            )

        return {
            "id": "dev_github_sample",
            "login": "developer",
            "role": "student",
            "team_ids": [],
            "managed_team_ids": [],
            "is_dev_fallback": True,
        }

    return await _exchange_github_oauth_live(code)


@router.post(
    "/auth/github/callback",
    response_model=AuthTokenResponse,
    summary="Finish GitHub sign-in",
    description=(
        "Exchanges GitHub OAuth code for a session token "
        "with real signed JWT."
    ),
)
async def github_auth_callback(
    payload: GitHubAuthCallbackRequest,
    db: Optional[Session] = Depends(get_db),
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthTokenResponse:
    """GitHub sign-in callback handler."""

    if not payload.code:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Authorization code is required.",
        )

    user_info = await exchange_github_oauth_code(payload.code)

    if user_info.get("is_dev_fallback"):
        # Development fallback identity: never grant instructor role or hardcoded sample teams,
        # and do not insert synthetic dev fallback users into PostgreSQL.
        user_response = UserResponse(
            id=user_info["id"],
            github_login=user_info["login"],
            role="student",
            team_ids=[],
            managed_team_ids=[],
        )
    else:
        if db is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database unavailable. Cannot persist authenticated user.",
            )
        try:
            user_response = auth_service.get_or_create_github_user(
                db=db,
                github_id=user_info.get("github_id", user_info["id"]),
                github_login=user_info["login"],
            )
        except SQLAlchemyError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database unavailable. Cannot persist authenticated user.",
            ) from exc

    access_token = create_access_token(
        subject=user_response.id,
        role=user_response.role,
        github_login=user_response.github_login,
        team_ids=user_response.team_ids,
        managed_team_ids=user_response.managed_team_ids,
    )

    return AuthTokenResponse(
        access_token=access_token,
        token_type="bearer",
        user=user_response,
    )


@router.post(
    "/auth/link-github",
    response_model=AuthTokenResponse,
    summary="Explicitly link GitHub identity to an existing FairShare account",
    description=(
        "Verifies both an admin-issued single-use link token and a live GitHub OAuth "
        "authorization code before binding an immutable GitHub ID to an unlinked user."
    ),
)
async def link_github_account(
    payload: GitHubLinkRequest,
    db: Optional[Session] = Depends(get_db),
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthTokenResponse:
    """Explicitly link a verified GitHub account to an existing unlinked FairShare user."""
    if _is_github_oauth_placeholder():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "GitHub OAuth is not configured on this server. "
                "Account linking requires real GitHub OAuth verification."
            ),
        )

    try:
        link_claims = decode_link_verification_token(payload.link_token)
    except TokenExpiredError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Account-link verification token has expired.",
        ) from exc
    except TokenInvalidError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid account-link verification token: {exc}",
        ) from exc

    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable. Cannot link GitHub account.",
        )

    user_info = await _exchange_github_oauth_live(payload.code)

    try:
        user_response = auth_service.link_github_account(
            db=db,
            target_user_id=str(link_claims["sub"]),
            github_id=user_info["github_id"],
            github_login=user_info["login"],
        )
    except AccountLinkNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except AccountLinkConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable. Cannot link GitHub account.",
        ) from exc

    access_token = create_access_token(
        subject=user_response.id,
        role=user_response.role,
        github_login=user_response.github_login,
        team_ids=user_response.team_ids,
        managed_team_ids=user_response.managed_team_ids,
    )

    return AuthTokenResponse(
        access_token=access_token,
        token_type="bearer",
        user=user_response,
    )


@router.get(
    "/me",
    response_model=UserResponse,
    summary="Get current user and role",
    description=(
        "Returns the profile and role ('student' or 'instructor') "
        "of the authenticated user."
    ),
)
async def get_current_user_profile(
    current_user: CurrentUser = Depends(get_current_user),
    db: Optional[Session] = Depends(get_db),
    auth_service: AuthService = Depends(get_auth_service),
) -> UserResponse:
    """Retrieve current authenticated user profile and persisted memberships from PostgreSQL."""
    try:
        return auth_service.get_current_user_profile(db=db, current_user=current_user)
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable. Cannot load user profile.",
        ) from exc


@router.post(
    "/auth/dev-token",
    response_model=AuthTokenResponse,
    summary="[DEVELOPMENT ONLY] Generate test JWT token",
    description=(
        "Generates a signed JWT with specified role and team memberships "
        "for local development and testing."
    ),
)
async def generate_dev_token(
    payload: DevTokenRequest,
) -> AuthTokenResponse:
    """Generate a development token only when explicitly enabled."""

    if (
        settings.ENVIRONMENT.lower() != "development"
        or not settings.ENABLE_DEV_TOKEN_ENDPOINT
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Not found.",
        )

    delta = (
        timedelta(minutes=payload.expire_minutes)
        if payload.expire_minutes
        else None
    )

    token = create_access_token(
        subject=payload.user_id,
        role=payload.role.value,
        github_login=payload.github_login,
        team_ids=payload.team_ids,
        managed_team_ids=payload.managed_team_ids,
        expires_delta=delta,
    )

    user_resp = UserResponse(
        id=payload.user_id,
        github_login=payload.github_login,
        role=payload.role.value,
        team_ids=payload.team_ids,
        managed_team_ids=payload.managed_team_ids,
    )

    return AuthTokenResponse(
        access_token=token,
        token_type="bearer",
        user=user_resp,
    )
