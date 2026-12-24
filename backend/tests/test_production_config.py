"""Tests for Task 10 Step 1: Production configuration validation."""

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def _valid_prod_kwargs() -> dict:
    return {
        "ENVIRONMENT": "production",
        "DEBUG": False,
        "ENABLE_DEV_TOKEN_ENDPOINT": False,
        "ENABLE_DEV_AUTH_FALLBACK": False,
        "SECRET_KEY": "a_very_strong_random_production_secret_key_64_chars_long_123456",
        "FERNET_KEY": "ZmFrZV9mZXJuZXRfa2V5XzMyX2J5dGVzX2Jhc2U2NA==",
        "DATABASE_URL": "postgresql://prod_user:strong_pw@db.internal:5432/fairshare_prod",
        "GITHUB_CLIENT_ID": "Iv1.prod_client_id_12345",
        "GITHUB_CLIENT_SECRET": "prod_github_client_secret_value_abc",
    }


def test_valid_production_config_accepted() -> None:
    cfg = Settings(**_valid_prod_kwargs())
    assert cfg.ENVIRONMENT == "production"
    assert cfg.DEBUG is False


def test_development_config_defaults_remain_valid() -> None:
    cfg = Settings(ENVIRONMENT="development")
    assert cfg.ENVIRONMENT == "development"
    assert cfg.DEBUG is True


def test_production_rejects_debug_true() -> None:
    kwargs = _valid_prod_kwargs()
    kwargs["DEBUG"] = True
    with pytest.raises(ValidationError, match="DEBUG=False"):
        Settings(**kwargs)


@pytest.mark.parametrize("flag", ["ENABLE_DEV_TOKEN_ENDPOINT", "ENABLE_DEV_AUTH_FALLBACK"])
def test_production_rejects_dev_auth_flags(flag: str) -> None:
    kwargs = _valid_prod_kwargs()
    kwargs[flag] = True
    with pytest.raises(ValidationError, match="Development authentication flags"):
        Settings(**kwargs)


@pytest.mark.parametrize(
    "bad_db",
    [
        "",
        "sqlite:///./local.db",
        "postgresql://fairshare_user:placeholder_password@localhost:5432/fairshare_db",
    ],
)
def test_production_rejects_invalid_or_placeholder_database_url(bad_db: str) -> None:
    kwargs = _valid_prod_kwargs()
    kwargs["DATABASE_URL"] = bad_db
    with pytest.raises(ValidationError, match="DATABASE_URL"):
        Settings(**kwargs)


@pytest.mark.parametrize("bad_val", ["", "placeholder_client_id"])
def test_production_rejects_missing_or_placeholder_github_client_id(bad_val: str) -> None:
    kwargs = _valid_prod_kwargs()
    kwargs["GITHUB_CLIENT_ID"] = bad_val
    with pytest.raises(ValidationError, match="GITHUB_CLIENT_ID"):
        Settings(**kwargs)


@pytest.mark.parametrize("bad_val", ["", "placeholder_client_secret"])
def test_production_rejects_missing_or_placeholder_github_client_secret(bad_val: str) -> None:
    kwargs = _valid_prod_kwargs()
    kwargs["GITHUB_CLIENT_SECRET"] = bad_val
    with pytest.raises(ValidationError, match="GITHUB_CLIENT_SECRET"):
        Settings(**kwargs)


def test_production_still_rejects_weak_secret_and_placeholder_fernet() -> None:
    kwargs = _valid_prod_kwargs()
    kwargs["SECRET_KEY"] = "short"
    with pytest.raises(ValidationError, match="SECRET_KEY"):
        Settings(**kwargs)

    kwargs2 = _valid_prod_kwargs()
    kwargs2["FERNET_KEY"] = "placeholder_fernet_key_override_in_env"
    with pytest.raises(ValidationError, match="FERNET_KEY"):
        Settings(**kwargs2)
