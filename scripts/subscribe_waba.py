"""Suscribe nuestra app a la cuenta de WhatsApp Business (WABA) y lista las apps suscritas.

Sin esta suscripción, Meta no envía los mensajes de la WABA a nuestro webhook.
Uso (desde la raíz del proyecto):  python scripts/subscribe_waba.py

Imprime solo el código HTTP y el cuerpo de cada respuesta; nunca el token.
"""

import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GRAPH_API_BASE_URL = "https://graph.facebook.com"
REQUIRED_VARS = ("GRAPH_API_VERSION", "WHATSAPP_BUSINESS_ACCOUNT_ID", "WHATSAPP_TOKEN")
TIMEOUT_SECONDS = 15.0
REDACTED = "[TOKEN OCULTO]"


def read_config() -> dict[str, str]:
    """Lee .env y devuelve las variables necesarias. Si falta alguna, termina nombrándola."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    missing = [name for name in REQUIRED_VARS if not os.getenv(name, "").strip()]
    if missing:
        sys.exit("Faltan variables en .env: " + ", ".join(missing))
    return {name: os.environ[name].strip() for name in REQUIRED_VARS}


def build_url(config: dict[str, str]) -> str:
    return (
        f"{GRAPH_API_BASE_URL}/{config['GRAPH_API_VERSION']}"
        f"/{config['WHATSAPP_BUSINESS_ACCOUNT_ID']}/subscribed_apps"
    )


def describe(label: str, response: httpx.Response, token: str) -> str:
    """Arma el texto a imprimir: estado y cuerpo, con el token tapado por si apareciera."""
    body = response.text.replace(token, REDACTED)
    return f"{label}: HTTP {response.status_code}\n{body}"


def run(config: dict[str, str], client: httpx.Client) -> list[str]:
    """Hace el POST (suscribir) y luego el GET (listar). Devuelve las líneas a imprimir."""
    url = build_url(config)
    token = config["WHATSAPP_TOKEN"]
    headers = {"Authorization": f"Bearer {token}"}
    output: list[str] = []
    for label, method in (("POST suscribir", "POST"), ("GET apps suscritas", "GET")):
        try:
            response = client.request(method, url, headers=headers)
        except httpx.HTTPError as error:
            # Solo el tipo de error: su texto podría incluir la URL o los encabezados.
            output.append(f"{label}: fallo de red ({type(error).__name__})")
            continue
        output.append(describe(label, response, token))
    return output


def main() -> None:
    config = read_config()
    with httpx.Client(timeout=TIMEOUT_SECONDS) as client:
        for block in run(config, client):
            print(block)


if __name__ == "__main__":
    main()
