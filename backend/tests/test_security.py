"""Tests for token encryption and security helpers (Section 6.6)."""

import pytest
from cryptography.fernet import Fernet
from app.core.security import (
    encrypt_token,
    decrypt_token,
    get_password_hash,
    verify_password,
    _get_fernet_instance,
    TokenSecurityError,
)
from app.core.config import Settings, settings


def test_fernet_token_encryption_roundtrip():
    """Verify sensitive tokens can be encrypted and decrypted accurately."""
    sample_github_token = "ghp_1234567890abcdefghijklmnopqrstuvwxyzABCD"
    encrypted = encrypt_token(sample_github_token)

    assert encrypted != sample_github_token
    assert len(encrypted) > len(sample_github_token)

    decrypted = decrypt_token(encrypted)
    assert decrypted == sample_github_token


def test_empty_token_encryption():
    """Verify empty or missing tokens return empty string safely."""
    assert encrypt_token("") == ""
    assert decrypt_token("") == ""


def test_pbkdf2_password_hashing():
    """Verify PBKDF2-HMAC-SHA256 password hashing with 100k iterations and salt."""
    pwd = "AStrongPassword@2026!"
    hashed = get_password_hash(pwd)

    assert hashed.startswith("pbkdf2:sha256:100000$")
    assert verify_password(pwd, hashed) is True
    assert verify_password("WrongPassword!", hashed) is False


def test_production_rejects_insecure_secret_key():
    """Verify that Settings validator rejects default or insecure SECRET_KEY in production."""
    with pytest.raises(ValueError, match="SECRET_KEY"):
        Settings(
            ENVIRONMENT="production",
            SECRET_KEY="insecure_dev_secret_key_change_in_production",
            FERNET_KEY=Fernet.generate_key().decode(),
        )

    with pytest.raises(ValueError, match="SECRET_KEY"):
        Settings(
            ENVIRONMENT="production",
            SECRET_KEY="too_short",
            FERNET_KEY=Fernet.generate_key().decode(),
        )


def test_production_rejects_placeholder_fernet_key():
    """Verify that Settings validator rejects placeholder FERNET_KEY in production."""
    with pytest.raises(ValueError, match="FERNET_KEY"):
        Settings(
            ENVIRONMENT="production",
            SECRET_KEY="a" * 32,
            FERNET_KEY="placeholder_fernet_key_override_in_env",
        )


def test_production_accepts_valid_keys():
    """Verify that Settings validator accepts cryptographically secure keys in production."""
    valid_fernet = Fernet.generate_key().decode()
    valid_secret = "c" * 32
    prod_settings = Settings(
        ENVIRONMENT="production",
        DEBUG=False,
        ENABLE_DEV_TOKEN_ENDPOINT=False,
        ENABLE_DEV_AUTH_FALLBACK=False,
        SECRET_KEY=valid_secret,
        FERNET_KEY=valid_fernet,
        DATABASE_URL="postgresql://prod_user:strong_pw@db.internal:5432/fairshare_prod",
        GITHUB_CLIENT_ID="Iv1.prod_client_id_12345",
        GITHUB_CLIENT_SECRET="prod_github_client_secret_value_abc",
    )
    assert prod_settings.ENVIRONMENT == "production"
    assert prod_settings.SECRET_KEY == valid_secret
    assert prod_settings.FERNET_KEY == valid_fernet


def test_production_fernet_instance_rejects_placeholder(monkeypatch):
    """Verify that _get_fernet_instance raises TokenSecurityError if FERNET_KEY is placeholder in production."""
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "FERNET_KEY", "placeholder_fernet_key_override_in_env")

    with pytest.raises(TokenSecurityError, match="Insecure or placeholder FERNET_KEY"):
        _get_fernet_instance()
