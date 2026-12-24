"""Application Configuration Settings.

Uses pydantic-settings to safely load and validate environment variables.
Sensitive values default to safe placeholders and must be set via .env in production.
"""

from typing import List, Union
from pydantic import AnyHttpUrl, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """FairShare backend settings loaded from environment or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # General App Settings
    ENABLE_DEV_TOKEN_ENDPOINT: bool = False
    ENABLE_DEV_AUTH_FALLBACK: bool = False
    APP_NAME: str = "FairShare Backend"
    ENVIRONMENT: str = "development"
    DEBUG: bool = True
    API_V1_STR: str = "/api/v1"
    PORT: int = 8000
    HOST: str = "0.0.0.0"

    # CORS
    ALLOWED_ORIGINS: Union[str, List[str]] = "http://localhost:3000,http://127.0.0.1:3000"

    @field_validator("ALLOWED_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v: Union[str, List[str]]) -> List[str]:
        if isinstance(v, str):
            return [origin.strip() for origin in v.split(",") if origin.strip()]
        return v

    # Security & Tokens
    SECRET_KEY: str = "insecure_dev_secret_key_change_in_production"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7  # 7 days

    # Fernet encryption key for storing tokens securely at rest (Section 6.6)
    FERNET_KEY: str = "placeholder_fernet_key_override_in_env"

    @model_validator(mode="after")
    def validate_production_secrets(self) -> "Settings":
        """Validate that insecure defaults or placeholders are strictly rejected in production."""
        if self.ENVIRONMENT.lower() == "production":
            insecure_indicators = [
                "insecure",
                "placeholder",
                "change_in_production",
                "change_this",
                "default",
            ]
            if any(ind in self.SECRET_KEY.lower() for ind in insecure_indicators) or len(self.SECRET_KEY) < 32:
                raise ValueError(
                    "Production environment requires a secure, random SECRET_KEY of at least 32 characters. "
                    "Placeholder and dev secrets are forbidden in production."
                )

            if not self.FERNET_KEY or "placeholder" in self.FERNET_KEY.lower():
                raise ValueError(
                    "Production environment requires a valid 32-byte URL-safe base64 FERNET_KEY. "
                    "Placeholder Fernet keys are forbidden in production."
                )

            if self.DEBUG:
                raise ValueError(
                    "Production environment requires DEBUG=False."
                )

            if self.ENABLE_DEV_TOKEN_ENDPOINT or self.ENABLE_DEV_AUTH_FALLBACK:
                raise ValueError(
                    "Development authentication flags (ENABLE_DEV_TOKEN_ENDPOINT, "
                    "ENABLE_DEV_AUTH_FALLBACK) must be False in production."
                )

            db_url = (self.DATABASE_URL or "").strip()
            if (
                not db_url
                or not db_url.startswith(("postgresql://", "postgresql+"))
                or any(ind in db_url.lower() for ind in insecure_indicators)
            ):
                raise ValueError(
                    "Production environment requires a valid, non-placeholder PostgreSQL DATABASE_URL."
                )

            gh_id = (self.GITHUB_CLIENT_ID or "").strip()
            if not gh_id or any(ind in gh_id.lower() for ind in insecure_indicators):
                raise ValueError(
                    "Production environment requires a valid, non-placeholder GITHUB_CLIENT_ID."
                )

            gh_secret = (self.GITHUB_CLIENT_SECRET or "").strip()
            if not gh_secret or any(ind in gh_secret.lower() for ind in insecure_indicators):
                raise ValueError(
                    "Production environment requires a valid, non-placeholder GITHUB_CLIENT_SECRET."
                )
        return self

    # Database Configuration (Placeholder until database teammate provides schema & credentials)
    DATABASE_URL: str = "postgresql://fairshare_user:placeholder_password@localhost:5432/fairshare_db"

    # GitHub OAuth / GitHub App Credentials
    GITHUB_CLIENT_ID: str = "placeholder_client_id"
    GITHUB_CLIENT_SECRET: str = "placeholder_client_secret"
    GITHUB_REDIRECT_URI: str = "http://localhost:8000/api/v1/auth/github/callback"
    GITHUB_WEBHOOK_SECRET: str = ""

    # Automatic Daily GitHub Sync (Task 7)
    ENABLE_DAILY_SYNC: bool = False
    DAILY_SYNC_INTERVAL_SECONDS: int = Field(default=86400, ge=1)
    DAILY_SYNC_MAX_RETRIES: int = Field(default=2, ge=0)

    # AI/ML Integration Settings
    # NOTE: To be confirmed with AI/ML teammate:
    # 'in_process' (direct Python function package import) vs 'http' (separate inference server)
    AIML_INTEGRATION_MODE: str = "in_process"
    AIML_SERVICE_URL: str = "http://localhost:8500"
    AIML_SERVICE_TIMEOUT_SECONDS: int = 60
    SCORE_CACHE_TTL_SECONDS: int = 3600  # 0 disables cache expiration


settings = Settings()
