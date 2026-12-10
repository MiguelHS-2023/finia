"""Pruebas de app/config.py. Usan solo valores ficticios."""

from pathlib import Path

import pytest

from app.config import (
    DEFAULT_DATABASE_URL,
    REQUIRED_VARS,
    MissingConfigError,
    load_settings,
)

FAKE_VALUE = "valor-ficticio-de-prueba"


@pytest.fixture
def no_env_file(tmp_path: Path) -> Path:
    """Ruta a un .env que no existe, para que la prueba no lea el .env real."""
    return tmp_path / "no-existe.env"


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Borra del entorno las variables del proyecto durante la prueba."""
    for name in (*REQUIRED_VARS, "DATABASE_URL"):
        # setenv + delenv: así monkeypatch recuerda el estado original y lo restaura,
        # incluso si load_dotenv escribe la variable durante la prueba.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    return monkeypatch


def set_all_required(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in REQUIRED_VARS:
        monkeypatch.setenv(name, FAKE_VALUE)


def test_loads_settings_when_all_vars_present(clean_env, no_env_file) -> None:
    set_all_required(clean_env)
    settings = load_settings(no_env_file)
    assert settings.groq_api_key == FAKE_VALUE
    assert settings.database_url == DEFAULT_DATABASE_URL


def test_missing_var_error_names_it(clean_env, no_env_file) -> None:
    set_all_required(clean_env)
    clean_env.delenv("GROQ_API_KEY")
    with pytest.raises(MissingConfigError, match="GROQ_API_KEY"):
        load_settings(no_env_file)


def test_empty_var_counts_as_missing(clean_env, no_env_file) -> None:
    set_all_required(clean_env)
    clean_env.setenv("PHONE_HASH_KEY", "   ")
    with pytest.raises(MissingConfigError, match="PHONE_HASH_KEY"):
        load_settings(no_env_file)


def test_error_message_never_shows_values(clean_env, no_env_file) -> None:
    set_all_required(clean_env)
    clean_env.delenv("WHATSAPP_TOKEN")
    with pytest.raises(MissingConfigError) as error:
        load_settings(no_env_file)
    assert FAKE_VALUE not in str(error.value)


def test_secrets_hidden_when_printed(clean_env, no_env_file) -> None:
    set_all_required(clean_env)
    clean_env.setenv("WHATSAPP_TOKEN", "token-secreto-ficticio")
    settings = load_settings(no_env_file)
    assert "token-secreto-ficticio" not in repr(settings)


def test_reads_values_from_env_file(clean_env, tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    lines = [f"{name}={FAKE_VALUE}" for name in REQUIRED_VARS]
    env_file.write_text("\n".join(lines), encoding="utf-8")
    settings = load_settings(env_file)
    assert settings.whatsapp_verify_token == FAKE_VALUE
