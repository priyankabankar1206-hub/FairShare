"""AI/ML Service Implementation and Adapter.

Handles dispatching analysis requests to the AI/ML module, enforcing timeouts,
handling errors, and rigorously validating raw responses against Section 6.4.
"""

from typing import Callable, Optional, Dict, Any
import asyncio
import json
import logging
import os
import re
import tempfile
import time
from pathlib import Path
import httpx
from pydantic import ValidationError

from app.core.config import settings

logger = logging.getLogger("fairshare.aiml")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

_SAFE_TEAM_ID_REGEX = re.compile(r"^[a-zA-Z0-9_\-]+$")
_SAFE_MODEL_VERSION_REGEX = re.compile(r"^[a-zA-Z0-9._\-]+$")
from app.schemas.aiml_contract import (
    AIMLAnalysisRequest,
    AIMLAnalysisResponse,
    validate_response_members,
)
from app.services.aiml.interface import (
    BaseAIMLService,
    AIMLServiceError,
    AIMLValidationError,
    AIMLConnectionError,
    AIMLTimeoutError,
)


class AIMLIntegrationService(BaseAIMLService):
    """Concrete AI/ML integration service.

    Supports:
    1. 'in_process': Invokes a Python function provided by the AI/ML teammate.
    2. 'http': Sends an HTTP POST to an external inference endpoint.

    DETAILS PENDING CONFIRMATION WITH AI/ML TEAMMATE:
    - [ ] Execution mode: In-process Python package vs HTTP microservice.
    - [ ] If in-process: exact package/module name (e.g., `from fairshare_ml import score_repository`).
    - [ ] If HTTP: endpoint path (defaults to `/analyze`).
    - [ ] Handling of intermediate progress callbacks during graph construction.
    """

    def __init__(
        self,
        mode: Optional[str] = None,
        service_url: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        in_process_callable: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ):
        self.mode = mode or settings.AIML_INTEGRATION_MODE
        self.service_url = service_url or settings.AIML_SERVICE_URL
        self.timeout_seconds = timeout_seconds or settings.AIML_SERVICE_TIMEOUT_SECONDS
        self._in_process_callable = in_process_callable

    def register_model_callable(self, func: Callable[[Dict[str, Any]], Dict[str, Any]]) -> None:
        """Register the Python function from the AI/ML teammate's package."""
        self._in_process_callable = func

    def has_model_callable(self) -> bool:
        """Return True if an in-process model callable has been registered."""
        return self._in_process_callable is not None

    def validate_raw_response(self, raw_data: Any) -> AIMLAnalysisResponse:
        """Validate raw dictionary data against the Section 6.4 contract.

        Raises AIMLValidationError with descriptive details if parsing fails.
        """
        if not isinstance(raw_data, dict):
            raise AIMLValidationError(f"Expected JSON object/dict from AI/ML module, got {type(raw_data).__name__}")
        try:
            return AIMLAnalysisResponse.model_validate(raw_data)
        except ValidationError as val_err:
            raise AIMLValidationError(
                f"AI/ML response failed contract validation (Section 6.4): {val_err}"
            ) from val_err

    async def _call_http_service(self, request: AIMLAnalysisRequest) -> Dict[str, Any]:
        """Call external AI/ML HTTP endpoint."""
        url = f"{self.service_url.rstrip('/')}/analyze"
        try:
            async with httpx.AsyncClient(timeout=float(self.timeout_seconds)) as client:
                response = await client.post(url, json=request.model_dump())
                response.raise_for_status()
                return response.json()
        except httpx.TimeoutException as exc:
            raise AIMLTimeoutError(
                f"AI/ML service timed out after {self.timeout_seconds}s at {url}"
            ) from exc
        except httpx.RequestError as exc:
            raise AIMLConnectionError(
                f"Could not connect to AI/ML service at {url}: {exc}"
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise AIMLServiceError(
                f"AI/ML service returned HTTP {exc.response.status_code}: {exc.response.text}"
            ) from exc

    async def _call_in_process(self, request: AIMLAnalysisRequest) -> Dict[str, Any]:
        """Call in-process registered Python function in a worker thread with timeout."""
        if self._in_process_callable is None:
            raise AIMLConnectionError(
                "No in-process model callable has been registered by the AI/ML teammate. "
                "Call 'register_model_callable' or set AIML_INTEGRATION_MODE='http'."
            )
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self._in_process_callable, request.model_dump()),
                timeout=float(self.timeout_seconds),
            )
        except asyncio.TimeoutError as exc:
            raise AIMLTimeoutError(
                f"In-process AI/ML model timed out after {self.timeout_seconds}s."
            ) from exc
        except AIMLServiceError:
            raise
        except Exception as exc:
            raise AIMLServiceError(f"Error during AI/ML model execution: {exc}") from exc

    async def analyze_repository(self, request: AIMLAnalysisRequest) -> AIMLAnalysisResponse:
        """Execute model analysis with pre-execution and post-execution validation."""
        if not request.members:
            raise AIMLValidationError(
                "AIMLAnalysisRequest must include at least one team member."
            )
        if self.mode == "in_process" and request.repo_path is not None:
            if not Path(request.repo_path).exists():
                raise AIMLValidationError(
                    f"Local repository path does not exist: '{request.repo_path}'."
                )

        if self.mode == "http":
            raw_result = await self._call_http_service(request)
        elif self.mode == "in_process":
            raw_result = await self._call_in_process(request)
        else:
            raise AIMLServiceError(f"Unsupported AIML_INTEGRATION_MODE: '{self.mode}'")

        validated_response = self.validate_raw_response(raw_result)

        try:
            validate_safe_model_version(validated_response.model_version)
            validate_response_members(request, validated_response)
        except ValueError as exc:
            raise AIMLValidationError(str(exc)) from exc

        return validated_response


# Singleton factory for FastAPI dependency injection
_aiml_service_instance: Optional[AIMLIntegrationService] = None


def get_aiml_service() -> AIMLIntegrationService:
    """Retrieve singleton instance of AIMLIntegrationService."""
    global _aiml_service_instance
    if _aiml_service_instance is None:
        _aiml_service_instance = AIMLIntegrationService()
    return _aiml_service_instance


# ==============================================================================
# Analysis Result Caching Layer (Part A)
# ==============================================================================

def validate_safe_team_id(team_id: str) -> str:
    """Validate team_id against path traversal and illegal characters."""
    if not team_id or not isinstance(team_id, str):
        raise ValueError("Invalid team_id: must be a non-empty string.")
    cleaned = team_id.strip()
    if not _SAFE_TEAM_ID_REGEX.match(cleaned) or ".." in cleaned:
        raise ValueError(f"Invalid team_id '{team_id}': contains unsafe characters.")
    return cleaned


def validate_safe_model_version(model_version: str) -> str:
    """Validate model_version against path traversal and illegal characters."""
    if not model_version or not isinstance(model_version, str):
        raise ValueError("Invalid model_version: must be a non-empty string.")
    cleaned = model_version.strip()
    if not _SAFE_MODEL_VERSION_REGEX.match(cleaned) or ".." in cleaned:
        raise ValueError(f"Invalid model_version '{model_version}': contains unsafe characters.")
    return cleaned


def _resolve_cache_filename(
    week: Optional[int] = None,
    model_version: Optional[str] = None,
) -> str:
    """Build a collision-free cache filename preserving backward compatibility."""
    if week is None and model_version is None:
        return "latest_scores.json"

    parts = ["scores"]
    if week is not None:
        if not isinstance(week, int) or isinstance(week, bool) or week < 0:
            raise ValueError(f"Invalid week '{week}': must be a non-negative integer.")
        parts.append(f"w{week}")
    if model_version is not None:
        safe_ver = validate_safe_model_version(model_version)
        parts.append(f"v{safe_ver}")
    return "_".join(parts) + ".json"


def get_analysis_cache_path(
    team_id: str,
    base_data_dir: str = "data",
    week: Optional[int] = None,
    model_version: Optional[str] = None,
) -> Path:
    """Resolve the filesystem path for cached analysis results."""
    safe_id = validate_safe_team_id(team_id)
    filename = _resolve_cache_filename(week=week, model_version=model_version)
    cache_dir = Path(base_data_dir) / safe_id / "analysis"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / filename


def save_cached_analysis(
    team_id: str,
    response: AIMLAnalysisResponse,
    base_data_dir: str = "data",
    week: Optional[int] = None,
    model_version: Optional[str] = None,
) -> Path:
    """Persist validated AIMLAnalysisResponse atomically to cache with validation."""
    safe_id = validate_safe_team_id(team_id)
    if response.team_id != safe_id:
        raise ValueError(
            f"Response team_id '{response.team_id}' does not match requested team_id '{safe_id}'."
        )
    target_path = get_analysis_cache_path(
        safe_id,
        base_data_dir=base_data_dir,
        week=week,
        model_version=model_version,
    )
    payload = json.dumps(response.model_dump(mode="json"), indent=2)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=".tmp_",
            suffix=".json",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(payload)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError as cleanup_exc:
                logger.warning(
                    f"[AIML Cache] Failed to remove temp cache file '{tmp_path}': {cleanup_exc}"
                )
        raise
    logger.debug(f"[AIML Cache] Cached analysis for team '{safe_id}' at {target_path}")
    return target_path


def _unlink_cache_file(path: Path, safe_id: str) -> bool:
    """Remove a single cache file safely, logging any OSError."""
    try:
        path.unlink()
        return True
    except OSError as exc:
        logger.warning(f"[AIML Cache] Failed to delete cache file '{path}' for '{safe_id}': {exc}")
        return False


def load_cached_analysis(
    team_id: str,
    base_data_dir: str = "data",
    week: Optional[int] = None,
    model_version: Optional[str] = None,
    ttl_seconds: Optional[int] = None,
) -> Optional[AIMLAnalysisResponse]:
    """Retrieve and validate cached analysis from filesystem.

    Validates:
      1. team_id (and optional week/model_version) are safe against path traversal.
      2. Entry exists and has not exceeded SCORE_CACHE_TTL_SECONDS (0 disables TTL).
      3. File parses cleanly via AIMLAnalysisResponse.
      4. Cached team_id matches requested team_id.
    """
    try:
        safe_id = validate_safe_team_id(team_id)
        filename = _resolve_cache_filename(week=week, model_version=model_version)
    except ValueError:
        return None

    cache_dir = Path(base_data_dir) / safe_id / "analysis"
    target_path = cache_dir / filename
    if not target_path.exists():
        # Allow week-scoped lookup without model_version to find latest versioned entry for that week.
        if week is not None and model_version is None and cache_dir.exists():
            candidates = sorted(
                cache_dir.glob(f"scores_w{week}_v*.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not candidates:
                return None
            target_path = candidates[0]
        else:
            return None

    effective_ttl = settings.SCORE_CACHE_TTL_SECONDS if ttl_seconds is None else ttl_seconds
    if effective_ttl > 0:
        try:
            age_seconds = time.time() - target_path.stat().st_mtime
        except OSError as exc:
            logger.warning(f"[AIML Cache] Failed to stat cache file '{target_path}': {exc}")
            return None
        if age_seconds > effective_ttl:
            logger.info(
                f"[AIML Cache] Expired cache entry '{target_path.name}' for team '{safe_id}' "
                f"(age={age_seconds:.1f}s > ttl={effective_ttl}s). Removing."
            )
            _unlink_cache_file(target_path, safe_id)
            return None

    try:
        with open(target_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        cached = AIMLAnalysisResponse.model_validate(raw_data)
        if cached.team_id != safe_id:
            logger.warning(
                f"[AIML Cache] Cache for '{safe_id}' contained mismatched team_id '{cached.team_id}'. Invalidating."
            )
            _unlink_cache_file(target_path, safe_id)
            return None
        return cached
    except Exception as exc:
        logger.warning(f"[AIML Cache] Failed to load/validate cache for '{safe_id}': {exc}")
        _unlink_cache_file(target_path, safe_id)
        return None


def invalidate_cached_analysis(
    team_id: str,
    base_data_dir: str = "data",
) -> bool:
    """Safely invalidate/remove all cached analysis files for a team."""
    try:
        safe_id = validate_safe_team_id(team_id)
    except ValueError:
        return False

    cache_dir = Path(base_data_dir) / safe_id / "analysis"
    if not cache_dir.exists():
        return False

    deleted_any = False
    for cache_file in cache_dir.glob("*.json"):
        if _unlink_cache_file(cache_file, safe_id):
            deleted_any = True
    if deleted_any:
        logger.info(f"[AIML Cache] Invalidated cached analysis for team '{safe_id}'.")
    return deleted_any
