"""Datos compartidos por las pruebas. Todos los valores son ficticios."""

import pytest

from app.config import Settings


@pytest.fixture
def fake_settings() -> Settings:
    return Settings(
        whatsapp_token="token-ficticio",
        whatsapp_phone_number_id="123456789",
        whatsapp_verify_token="verify-ficticio",
        whatsapp_app_secret="secreto-ficticio",
        graph_api_version="v27.0",
        groq_api_key="groq-ficticio",
        wandb_api_key="wandb-ficticio",
        phone_hash_key="hash-ficticio",
        database_url="sqlite://",
    )
