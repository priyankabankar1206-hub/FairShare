"""Scoring, evidence, and imbalance alert endpoints (Section 6.3 & 6.4)."""

import logging
from typing import Optional, List
from datetime import datetime, timezone
from fastapi import APIRouter, Query, HTTPException, Depends, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.deps import require_team_consent
from app.db.session import get_db
from app.schemas.auth import CurrentUser
from app.schemas.aiml_contract import (
    AIMLAnalysisRequest,
    AIMLAnalysisResponse,
    MemberScoreReport,
    FacetScores,
    EvidenceItem,
    ImbalanceAssessment,
)
from app.services.aiml.service import (
    get_aiml_service,
    load_cached_analysis,
    save_cached_analysis,
    validate_safe_team_id,
)
from app.services.aiml.interface import (
    AIMLValidationError,
    AIMLServiceError,
    AIMLConnectionError,
    AIMLTimeoutError,
)
from app.services.identity_service import get_identity_service
from app.services.github.ingestion import get_ingestion_orchestrator
from app.services.github.client import get_github_service
from app.services.github.exceptions import GitHubCloningError
from app.services.score_service import (
    ScoreMemberNotFoundError,
    ScoreMemberResolutionError,
    ScoreNotFoundError,
    ScoreService,
    ScoreTeamNotFoundError,
    get_score_service,
)

logger = logging.getLogger("fairshare.scores")
router = APIRouter()


@router.get(
    "/teams/{team_id}/scores",
    response_model=AIMLAnalysisResponse,
    summary="Get team contribution scores",
    description="Returns team shares, facet breakdowns, and gaming flags for the latest week or requested week.",
)
async def get_team_scores(
    team_id: str,
    week: Optional[int] = Query(default=None, description="Optional week number"),
    current_user: CurrentUser = Depends(require_team_consent),
    db: Optional[Session] = Depends(get_db),
    score_service: ScoreService = Depends(get_score_service),
) -> AIMLAnalysisResponse:
    """Retrieve contribution scores following the Section 6.4 contract.

    Checks PostgreSQL for persisted results (or cache for synthetic teams),
    otherwise validates prerequisites, invokes AI/ML analysis, and persists
    results to PostgreSQL when the team exists in the database.
    """
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while retrieving team scores.",
        )

    try:
        safe_team_id = validate_safe_team_id(team_id)
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        ) from val_err

    try:
        team_in_db = score_service.team_exists(safe_team_id, db=db)
        if team_in_db:
            persisted_analysis = score_service.get_team_scores(
                safe_team_id,
                db=db,
                week=week,
            )
            if persisted_analysis is not None:
                return persisted_analysis
    except SQLAlchemyError as db_err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while retrieving team scores.",
        ) from db_err

    # 1. Return cached analysis only for synthetic (non-DB) teams so PostgreSQL stays the source of truth
    if not team_in_db:
        cached_analysis = load_cached_analysis(safe_team_id, week=week)
        if cached_analysis is not None:
            return cached_analysis

    # 2. Gather actual registered team members (never fabricate or invent members)
    identity_service = get_identity_service()
    members = identity_service.get_team_aiml_members(safe_team_id)

    # 3. If no team members are registered, return compliant empty insufficient_data response
    now_iso = datetime.now(timezone.utc).date().isoformat()
    if not members:
        return AIMLAnalysisResponse(
            team_id=safe_team_id,
            model_version="lite-0.1",
            as_of=now_iso,
            members=[],
            imbalance=ImbalanceAssessment(
                gini=0.0,
                label="balanced",
            ),
            warnings=["insufficient_data"],
        )

    # 4. Check repository checkpoint for attached repo_url
    orchestrator = get_ingestion_orchestrator()
    checkpoint = orchestrator.load_checkpoint(safe_team_id)
    if not checkpoint or not checkpoint.repo_url:
        # Team has members registered, but no repository ingested yet -> legitimate insufficient_data
        return AIMLAnalysisResponse(
            team_id=safe_team_id,
            model_version="lite-0.1",
            as_of=now_iso,
            members=[
                MemberScoreReport(
                    member_id=m.member_id,
                    share=0.0,
                    facets=FacetScores(
                        code=0.0,
                        review=0.0,
                        testing=0.0,
                        docs=0.0,
                        coordination=0.0,
                    ),
                    flags=[],
                    evidence=[],
                )
                for m in members
            ],
            imbalance=ImbalanceAssessment(
                gini=0.0,
                label="balanced",
            ),
            warnings=["insufficient_data"],
        )

    # 5. Members exist and repository is known -> verify ML model readiness
    aiml_service = get_aiml_service()
    if not aiml_service.has_model_callable() and aiml_service.mode == "in_process":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "ML inference engine is not ready: No in-process model callable registered. "
                "Model package integration is pending."
            ),
        )

    # 6. Execute analysis with temporary Git clone and guaranteed cleanup
    github_service = get_github_service()
    temp_clone_dir: Optional[str] = None
    try:
        temp_clone_dir = github_service.clone_repository_temporarily(checkpoint.repo_url)
        analysis_request = AIMLAnalysisRequest(
            team_id=safe_team_id,
            repo_path=temp_clone_dir,
            members=members,
            week_number=week,
        )
        result = await aiml_service.analyze_repository(analysis_request)
        if team_in_db:
            try:
                score_service.save_analysis_results(result, db=db, week=week)
            except ScoreMemberResolutionError as res_err:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=str(res_err),
                ) from res_err
            except ScoreTeamNotFoundError as not_found_err:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=str(not_found_err),
                ) from not_found_err
            except SQLAlchemyError as db_err:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Database unavailable while saving team scores.",
                ) from db_err
        try:
            if week is None:
                save_cached_analysis(safe_team_id, result)
            save_cached_analysis(
                safe_team_id,
                result,
                week=week,
                model_version=result.model_version,
            )
        except OSError as cache_err:
            logger.warning(
                f"[Scores] Failed to write analysis cache for team '{safe_team_id}': {cache_err}"
            )
        return result
    except GitHubCloningError as clone_err:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to clone repository for analysis: {clone_err}",
        ) from clone_err
    except AIMLValidationError as val_err:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Model output failed validation contract: {val_err}",
        ) from val_err
    except AIMLConnectionError as conn_err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"AI/ML service unreachable: {conn_err}",
        ) from conn_err
    except AIMLTimeoutError as timeout_err:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=f"AI/ML model execution timed out: {timeout_err}",
        ) from timeout_err
    except AIMLServiceError as srv_err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error executing AI/ML model: {srv_err}",
        ) from srv_err
    finally:
        if temp_clone_dir:
            github_service.cleanup_temporary_clone(temp_clone_dir)


@router.get(
    "/teams/{team_id}/members/{member_id}/evidence",
    response_model=List[EvidenceItem],
    summary="Get member score explanation evidence",
    description="Returns top influential commits and reviews explaining a member's score (Section 5.9).",
)
async def get_member_evidence(
    team_id: str,
    member_id: str,
    week: Optional[int] = Query(default=None, description="Optional week number"),
    current_user: CurrentUser = Depends(require_team_consent),
    db: Optional[Session] = Depends(get_db),
    score_service: ScoreService = Depends(get_score_service),
) -> List[EvidenceItem]:
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while retrieving member evidence.",
        )

    try:
        safe_team_id = validate_safe_team_id(team_id)
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        ) from val_err

    try:
        return score_service.get_member_evidence(
            team_id=safe_team_id,
            member_id=member_id,
            db=db,
            week=week,
        )
    except (ScoreTeamNotFoundError, ScoreMemberNotFoundError, ScoreNotFoundError) as not_found_err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(not_found_err),
        ) from not_found_err
    except SQLAlchemyError as db_err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while retrieving member evidence.",
        ) from db_err


@router.get(
    "/teams/{team_id}/alerts",
    response_model=ImbalanceAssessment,
    summary="Get imbalance alerts",
    description="Returns current team Gini imbalance and warning label (balanced, watch, at risk).",
)
async def get_team_alerts(
    team_id: str,
    week: Optional[int] = Query(default=None, description="Optional week number"),
    current_user: CurrentUser = Depends(require_team_consent),
    db: Optional[Session] = Depends(get_db),
    score_service: ScoreService = Depends(get_score_service),
) -> ImbalanceAssessment:
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while retrieving team alerts.",
        )

    try:
        safe_team_id = validate_safe_team_id(team_id)
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        ) from val_err

    try:
        return score_service.get_team_alerts(
            team_id=safe_team_id,
            db=db,
            week=week,
        )
    except (ScoreTeamNotFoundError, ScoreNotFoundError) as not_found_err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(not_found_err),
        ) from not_found_err
    except SQLAlchemyError as db_err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while retrieving team alerts.",
        ) from db_err
