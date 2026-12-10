"""Envío de mensajes y lectura de webhooks de la WhatsApp Cloud API.

Formato del payload según la documentación oficial de Meta (Graph API v27.0):
entry[].changes[].value.messages[] con los campos from, id, type, text.body o audio.id.
"""

import asyncio
import hashlib
import hmac
import logging
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)

GRAPH_API_BASE_URL = "https://graph.facebook.com"
MAX_TEXT_LENGTH = 4096  # límite de Meta para text.body
SEND_TIMEOUT_SECONDS = 10.0
SEND_MAX_ATTEMPTS = 2


@dataclass(frozen=True)
class IncomingMessage:
    """Un mensaje recibido. Teléfono e ID van con repr=False para que no salgan en logs."""

    # El ID de Meta (wamid) es base64 y contiene el teléfono: nunca se registra tal cual.
    message_id: str = field(repr=False)
    phone: str = field(repr=False)
    type: str  # "text", "audio" u otro tipo que todavía no manejamos
    text: str | None = field(default=None, repr=False)
    media_id: str | None = None

    @property
    def log_id(self) -> str:
        """Huella corta del ID, segura para logs: identifica el mensaje sin revelar el teléfono."""
        return hashlib.sha256(self.message_id.encode()).hexdigest()[:12]


def verify_signature(raw_body: bytes, signature_header: str | None, app_secret: str) -> bool:
    """Comprueba que el webhook lo envió Meta: HMAC-SHA256 del cuerpo con el App Secret."""
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    received = signature_header.removeprefix("sha256=")
    expected = hmac.new(app_secret.encode(), raw_body, hashlib.sha256).hexdigest()
    # compare_digest compara en tiempo constante (evita ataques por tiempo de respuesta).
    return hmac.compare_digest(received, expected)


def parse_incoming_messages(payload: dict[str, Any]) -> list[IncomingMessage]:
    """Extrae los mensajes del payload. Ignora estados (sent/delivered/read) y datos mal formados."""
    messages: list[IncomingMessage] = []
    if not isinstance(payload, dict):
        return messages
    for entry in payload.get("entry") or []:
        for change in (entry or {}).get("changes") or []:
            value = (change or {}).get("value") or {}
            for raw in value.get("messages") or []:
                message = _parse_one_message(raw)
                if message is not None:
                    messages.append(message)
    return messages


def _parse_one_message(raw: Any) -> IncomingMessage | None:
    """Convierte un mensaje crudo de Meta en IncomingMessage, o None si le faltan datos."""
    if not isinstance(raw, dict):
        return None
    message_id, phone, msg_type = raw.get("id"), raw.get("from"), raw.get("type")
    if not (isinstance(message_id, str) and isinstance(phone, str) and isinstance(msg_type, str)):
        return None

    text: str | None = None
    media_id: str | None = None
    if msg_type == "text":
        text = (raw.get("text") or {}).get("body")
    elif msg_type == "audio":  # las notas de voz también llegan como "audio" (voice: true)
        media_id = (raw.get("audio") or {}).get("id")
    return IncomingMessage(message_id, phone, msg_type, text, media_id)


def describe_graph_error(response: httpx.Response) -> str:
    """Resume el error de Meta (código, subcódigo, texto) para el log, sin datos personales.

    Solo se toman esos campos (no el cuerpo completo) y se tapan las secuencias
    largas de dígitos por si el texto incluyera un número de teléfono.
    """
    try:
        error = response.json().get("error") or {}
    except (ValueError, AttributeError):
        return "(respuesta sin JSON)"
    message = re.sub(r"\d{7,}", "[NUM]", str(error.get("message", "")))
    return f"code={error.get('code')} subcode={error.get('error_subcode')} message={message!r}"


async def send_text(
    to: str,
    body: str,
    settings: Settings,
    client: httpx.AsyncClient | None = None,
) -> bool:
    """Envía un mensaje de texto por WhatsApp. Devuelve True si Meta lo aceptó.

    Nunca lanza excepciones: si falla la red, reintenta una vez y luego devuelve False.
    """
    url = (
        f"{GRAPH_API_BASE_URL}/{settings.graph_api_version}"
        f"/{settings.whatsapp_phone_number_id}/messages"
    )
    headers = {"Authorization": f"Bearer {settings.whatsapp_token}"}
    data = {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": to,
        "type": "text",
        "text": {"body": body[:MAX_TEXT_LENGTH]},
    }

    own_client = client is None
    http = client or httpx.AsyncClient(timeout=SEND_TIMEOUT_SECONDS)
    try:
        for attempt in range(1, SEND_MAX_ATTEMPTS + 1):
            try:
                response = await http.post(url, json=data, headers=headers)
            except httpx.HTTPError as error:
                # Solo el tipo de error: el mensaje podría incluir la URL o encabezados.
                logger.warning("Fallo de red al enviar (intento %d): %s", attempt, type(error).__name__)
            else:
                if response.is_success:
                    return True
                logger.warning(
                    "Meta rechazó el envío (intento %d): HTTP %d %s",
                    attempt, response.status_code, describe_graph_error(response),
                )
                if response.status_code < 500:
                    return False  # error 4xx: reintentar no lo arregla
            if attempt < SEND_MAX_ATTEMPTS:
                await asyncio.sleep(1)
        return False
    finally:
        if own_client:
            await http.aclose()


# --- Descarga de audios (media) ---
# Según Meta: GET /{versión}/{media_id} devuelve una URL que vence en 5 minutos;
# luego se descarga esa URL con el mismo token Bearer. Audios: máximo 16 MB.

MAX_MEDIA_BYTES = 16 * 1024 * 1024
MEDIA_TIMEOUT_SECONDS = 15.0


class MediaDownloadError(RuntimeError):
    """No se pudo obtener el audio desde Meta. El mensaje nunca incluye URLs ni tokens."""


@dataclass(frozen=True)
class MediaInfo:
    """Datos del archivo en Meta. La URL va con repr=False: es temporal y firmada."""

    url: str = field(repr=False)
    mime_type: str
    file_size: int | None


def _auth_headers(settings: Settings) -> dict[str, str]:
    return {"Authorization": f"Bearer {settings.whatsapp_token}"}


async def get_media_info(media_id: str, settings: Settings, client: httpx.AsyncClient) -> MediaInfo:
    """Paso 1: pide a Meta la URL temporal del archivo."""
    url = f"{GRAPH_API_BASE_URL}/{settings.graph_api_version}/{media_id}"
    params = {"phone_number_id": settings.whatsapp_phone_number_id}
    try:
        response = await client.get(url, params=params, headers=_auth_headers(settings))
    except httpx.HTTPError as error:
        raise MediaDownloadError(f"Fallo de red pidiendo la URL del audio ({type(error).__name__})") from None
    if not response.is_success:
        raise MediaDownloadError(
            f"Meta no dio la URL del audio: HTTP {response.status_code} {describe_graph_error(response)}"
        )
    data = response.json()
    media_url = data.get("url")
    if not isinstance(media_url, str) or not media_url.startswith("https://"):
        raise MediaDownloadError("La respuesta de Meta no trae una URL válida")
    file_size = data.get("file_size")
    if isinstance(file_size, int) and file_size > MAX_MEDIA_BYTES:
        raise MediaDownloadError(f"El audio pesa demasiado ({file_size} bytes)")
    return MediaInfo(media_url, str(data.get("mime_type") or "audio/ogg"), file_size)


async def download_media(info: MediaInfo, settings: Settings, client: httpx.AsyncClient) -> bytes:
    """Paso 2: descarga el binario a memoria (nunca a disco)."""
    try:
        response = await client.get(info.url, headers=_auth_headers(settings))
    except httpx.HTTPError as error:
        raise MediaDownloadError(f"Fallo de red descargando el audio ({type(error).__name__})") from None
    if not response.is_success:
        raise MediaDownloadError(f"Meta no entregó el audio: HTTP {response.status_code}")
    if len(response.content) > MAX_MEDIA_BYTES:
        raise MediaDownloadError("El audio descargado pesa demasiado")
    return response.content
