"""Carga la configuración desde .env (con python-dotenv) y valida que esté completa."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Raíz del proyecto (la carpeta que contiene app/), donde vive el archivo .env.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Variables sin las cuales la app no debe arrancar.
REQUIRED_VARS: tuple[str, ...] = (
    "WHATSAPP_TOKEN",
    "WHATSAPP_PHONE_NUMBER_ID",
    "WHATSAPP_VERIFY_TOKEN",
    "WHATSAPP_APP_SECRET",
    "GRAPH_API_VERSION",
    "GROQ_API_KEY",
    "WANDB_API_KEY",
    "PHONE_HASH_KEY",
)

DEFAULT_DATABASE_URL = "sqlite:///./finia.db"


class MissingConfigError(RuntimeError):
    """Falta una o más variables obligatorias. El mensaje nombra variables, nunca valores."""


@dataclass(frozen=True)
class Settings:
    """Configuración de la app. Los secretos usan repr=False para no aparecer si se imprime."""

    whatsapp_token: str = field(repr=False)
    whatsapp_phone_number_id: str
    whatsapp_verify_token: str = field(repr=False)
    whatsapp_app_secret: str = field(repr=False)
    graph_api_version: str
    groq_api_key: str = field(repr=False)
    wandb_api_key: str = field(repr=False)
    phone_hash_key: str = field(repr=False)
    database_url: str


def find_missing_vars() -> list[str]:
    """Devuelve los nombres de las variables obligatorias ausentes o vacías."""
    return [name for name in REQUIRED_VARS if not os.getenv(name, "").strip()]


def load_settings(env_file: Path | None = None) -> Settings:
    """Lee .env, valida las variables obligatorias y devuelve la configuración.

    Las variables que ya existan en el sistema (por ejemplo, en Render) tienen
    prioridad sobre las del archivo .env.
    """
    load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)

    missing = find_missing_vars()
    if missing:
        raise MissingConfigError(
            "Faltan variables obligatorias en .env: "
            + ", ".join(missing)
            + ". Cópialas desde .env.example y rellénalas solo en .env."
        )

    return Settings(
        whatsapp_token=os.environ["WHATSAPP_TOKEN"].strip(),
        whatsapp_phone_number_id=os.environ["WHATSAPP_PHONE_NUMBER_ID"].strip(),
        whatsapp_verify_token=os.environ["WHATSAPP_VERIFY_TOKEN"].strip(),
        whatsapp_app_secret=os.environ["WHATSAPP_APP_SECRET"].strip(),
        graph_api_version=os.environ["GRAPH_API_VERSION"].strip(),
        groq_api_key=os.environ["GROQ_API_KEY"].strip(),
        wandb_api_key=os.environ["WANDB_API_KEY"].strip(),
        phone_hash_key=os.environ["PHONE_HASH_KEY"].strip(),
        database_url=os.getenv("DATABASE_URL", "").strip() or DEFAULT_DATABASE_URL,
    )
