"""Voz a texto: descarga la nota de voz de WhatsApp y la transcribe con Whisper large-v3 en Groq.

Datos verificados en la documentación oficial de Groq:
- Endpoint compatible con OpenAI: POST /openai/v1/audio/transcriptions
- Acepta ogg (las notas de voz de WhatsApp son ogg/opus); máximo 25 MB en el plan gratis.
- El parámetro prompt admite como máximo 224 tokens.

Privacidad: el audio solo vive en memoria. Si hay que convertirlo con ffmpeg, el archivo
temporal se borra apenas termina la conversión. Solo se devuelve el texto.
"""

import asyncio
import logging
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from app.config import Settings
from app.whatsapp import download_media, get_media_info

logger = logging.getLogger(__name__)

GROQ_TRANSCRIPTION_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
STT_MODEL = "whisper-large-v3"
STT_LANGUAGE = "es"
STT_TIMEOUT_SECONDS = 30.0
STT_MAX_ATTEMPTS = 2
MAX_RETRY_WAIT_SECONDS = 10.0
FFMPEG_TIMEOUT_SECONDS = 30

# Vocabulario para orientar a Whisper (solo palabras listadas en CLAUDE.md). Menos de 224 tokens.
VOCABULARY_PROMPT = (
    "Nota de voz de Barranquilla, Colombia, sobre gastos en pesos. "
    "Me tomé un tinto y una empanada por cinco lucas. Pagué la buseta y el mototaxi. "
    "Compré mecato, pedí un domicilio, hice una recarga, pagué el fiado y el gota a gota. "
    "Una luca, mil quinientos, veinte lucas, medio palo, un palo. Rebusque, parche."
)


class SttError(RuntimeError):
    """Falló la descarga, la conversión o la transcripción. Nunca incluye el audio ni secretos."""


@dataclass(frozen=True)
class TranscriptionResult:
    """Texto transcrito y segundos que tomó cada paso."""

    text: str = field(repr=False)  # repr=False: es texto de un usuario real
    t_media_url: float  # pedir a Meta la URL del audio
    t_download: float  # descargar el binario
    t_convert: float  # convertir a wav con ffmpeg (0 si no hizo falta)
    t_stt: float  # transcripción en Groq

    @property
    def t_descarga(self) -> float:
        """Métrica t_descarga de CLAUDE.md: URL + binario."""
        return self.t_media_url + self.t_download

    @property
    def t_total(self) -> float:
        return self.t_media_url + self.t_download + self.t_convert + self.t_stt


async def transcribe_media(
    media_id: str, settings: Settings, client: httpx.AsyncClient | None = None
) -> TranscriptionResult:
    """Media id de WhatsApp -> texto. Lanza SttError si algo falla."""
    own_client = client is None
    http = client or httpx.AsyncClient(timeout=STT_TIMEOUT_SECONDS)
    try:
        t0 = time.perf_counter()
        info = await get_media_info(media_id, settings, http)
        t1 = time.perf_counter()
        audio = await download_media(info, settings, http)
        t2 = time.perf_counter()
        text, t_convert, t_stt = await transcribe_audio(audio, info.mime_type, settings, http)
        del audio  # no conservamos el audio: solo el texto
        return TranscriptionResult(text, t1 - t0, t2 - t1, t_convert, t_stt)
    except SttError:
        raise
    except Exception as error:  # MediaDownloadError u otro: lo unificamos
        raise SttError(str(error) if str(error) else type(error).__name__) from None
    finally:
        if own_client:
            await http.aclose()


async def transcribe_audio(
    audio: bytes, mime_type: str, settings: Settings, client: httpx.AsyncClient
) -> tuple[str, float, float]:
    """Bytes de audio -> (texto, t_convert, t_stt). Si Groq rechaza el ogg, reintenta en wav 16 kHz.

    Es la misma función que usará eval/run_eval.py, para medir el pipeline de producción.
    """
    content_type = mime_type.split(";")[0].strip() or "audio/ogg"
    t_convert = 0.0

    t0 = time.perf_counter()
    response = await _post_to_groq(audio, _filename_for(content_type), content_type, settings, client)
    t_stt = time.perf_counter() - t0

    if response.status_code == 400 and content_type != "audio/wav":
        # Groq no documenta el texto exacto de este error; ante un 400 probamos una vez con wav.
        logger.info("Groq rechazó el audio (HTTP 400); se reintenta convertido a wav 16 kHz")
        tc = time.perf_counter()
        wav = await asyncio.to_thread(convert_to_wav_16k, audio)
        t_convert = time.perf_counter() - tc
        t1 = time.perf_counter()
        response = await _post_to_groq(wav, "audio.wav", "audio/wav", settings, client)
        t_stt += time.perf_counter() - t1
        del wav

    if not response.is_success:
        raise SttError(f"Groq no transcribió el audio: HTTP {response.status_code} {_describe_groq_error(response)}")
    text = response.json().get("text")
    if not isinstance(text, str):
        raise SttError("La respuesta de Groq no trae el campo text")
    return text.strip(), t_convert, t_stt


async def _post_to_groq(
    audio: bytes, filename: str, content_type: str, settings: Settings, client: httpx.AsyncClient
) -> httpx.Response:
    """Envía el audio a Groq. Reintenta una vez ante fallos de red, 429 (límite) o 5xx."""
    headers = {"Authorization": f"Bearer {settings.groq_api_key}"}
    data = {
        "model": STT_MODEL,
        "language": STT_LANGUAGE,
        "prompt": VOCABULARY_PROMPT,
        "response_format": "json",
        "temperature": "0",
    }
    for attempt in range(1, STT_MAX_ATTEMPTS + 1):
        try:
            response = await client.post(
                GROQ_TRANSCRIPTION_URL,
                headers=headers,
                data=data,
                files={"file": (filename, audio, content_type)},
                timeout=STT_TIMEOUT_SECONDS,
            )
        except httpx.HTTPError as error:
            if attempt == STT_MAX_ATTEMPTS:
                raise SttError(f"Fallo de red con Groq ({type(error).__name__})") from None
            logger.warning("Fallo de red con Groq (intento %d): %s", attempt, type(error).__name__)
            await asyncio.sleep(1)
            continue
        retriable = response.status_code == 429 or response.status_code >= 500
        if not retriable or attempt == STT_MAX_ATTEMPTS:
            return response
        logger.warning("Groq respondió HTTP %d (intento %d); se reintenta", response.status_code, attempt)
        await asyncio.sleep(_retry_wait(response))
    raise SttError("No se pudo contactar a Groq")  # no debería llegar aquí


def convert_to_wav_16k(audio: bytes) -> bytes:
    """Convierte el audio a wav mono 16 kHz con ffmpeg. El archivo temporal se borra al terminar."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SttError("Hace falta convertir el audio pero ffmpeg no está instalado")
    with tempfile.TemporaryDirectory(prefix="finia_") as tmp:  # se borra al salir del with
        output = Path(tmp) / "audio.wav"
        # Lista de argumentos (sin shell=True): no hay riesgo de inyección de comandos.
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
                   "-ar", "16000", "-ac", "1", "-y", str(output)]
        try:
            result = subprocess.run(command, input=audio, capture_output=True, timeout=FFMPEG_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            raise SttError("ffmpeg tardó demasiado convirtiendo el audio") from None
        if result.returncode != 0 or not output.exists():
            raise SttError(f"ffmpeg no pudo convertir el audio (código {result.returncode})")
        return output.read_bytes()


def _filename_for(content_type: str) -> str:
    """Groq reconoce el formato por la extensión del nombre del archivo."""
    extension = {"audio/ogg": "ogg", "audio/mpeg": "mp3", "audio/mp4": "m4a",
                 "audio/wav": "wav", "audio/webm": "webm"}.get(content_type, "ogg")
    return f"audio.{extension}"


def _retry_wait(response: httpx.Response) -> float:
    """Segundos a esperar antes de reintentar: usa Retry-After si Groq lo envía (con tope)."""
    try:
        return min(float(response.headers.get("retry-after", "1")), MAX_RETRY_WAIT_SECONDS)
    except ValueError:
        return 1.0


def _describe_groq_error(response: httpx.Response) -> str:
    """Resume el error de Groq (tipo y texto) para logs, tapando números largos."""
    try:
        error = response.json().get("error") or {}
    except (ValueError, AttributeError):
        return "(respuesta sin JSON)"
    message = re.sub(r"\d{7,}", "[NUM]", str(error.get("message", "")))[:200]
    return f"type={error.get('type')} message={message!r}"
