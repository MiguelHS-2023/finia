"""Servidor FastAPI: rutas /health, GET /webhook y POST /webhook."""

import hmac
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, FastAPI, Query, Request, Response
from fastapi.responses import PlainTextResponse

from app import messages
from app.config import Settings, load_settings
from app.idempotency import SeenMessageIds
from app.intent_router import RouterDecision, route
from app.stt import SttError, transcribe_media
from app.whatsapp import IncomingMessage, parse_webhook, send_text, verify_signature

logger = logging.getLogger(__name__)

seen_message_ids = SeenMessageIds()


class HideQueryStringFilter(logging.Filter):
    """Quita los parámetros de la URL en el log de accesos de uvicorn.

    Sin esto, la verificación de Meta dejaría hub.verify_token escrito en el log.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        # Formato de uvicorn.access: (cliente, método, ruta, versión_http, código)
        if isinstance(args, tuple) and len(args) == 5 and isinstance(args[2], str):
            record.args = (args[0], args[1], args[2].split("?", 1)[0], args[3], args[4])
        return True


def configure_app_logging() -> None:
    """Muestra en consola los logs INFO de nuestro código (paquete app), con el estilo de uvicorn."""
    app_logger = logging.getLogger("app")
    if not app_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s:     %(name)s - %(message)s"))
        app_logger.addHandler(handler)
    app_logger.setLevel(logging.INFO)
    app_logger.propagate = False


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Al arrancar, carga y valida la configuración; si falta algo, la app no inicia."""
    logging.getLogger("uvicorn.access").addFilter(HideQueryStringFilter())
    configure_app_logging()
    app.state.settings = load_settings()
    yield


app = FastAPI(title="FinIA", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    """Confirma que el servidor está encendido y respondiendo."""
    return {"status": "ok"}


@app.get("/webhook")
def verify_webhook(
    request: Request,
    mode: str | None = Query(default=None, alias="hub.mode"),
    verify_token: str | None = Query(default=None, alias="hub.verify_token"),
    challenge: str | None = Query(default=None, alias="hub.challenge"),
) -> Response:
    """Verificación de Meta: si el token coincide, devolvemos hub.challenge tal cual."""
    settings: Settings = request.app.state.settings
    token_ok = verify_token is not None and hmac.compare_digest(
        verify_token.encode(), settings.whatsapp_verify_token.encode()
    )
    if mode == "subscribe" and token_ok and challenge is not None:
        return PlainTextResponse(challenge)
    return PlainTextResponse("Forbidden", status_code=403)


@app.post("/webhook")
async def receive_webhook(request: Request, background_tasks: BackgroundTasks) -> Response:
    """Recibe mensajes de Meta: valida la firma, responde 200 de inmediato y procesa en segundo plano."""
    settings: Settings = request.app.state.settings
    raw_body = await request.body()

    signature = request.headers.get("X-Hub-Signature-256")
    if not verify_signature(raw_body, signature, settings.whatsapp_app_secret):
        logger.warning("Webhook rechazado: firma inválida")
        return PlainTextResponse("Invalid signature", status_code=401)

    try:
        payload = json.loads(raw_body)
    except ValueError:
        # Respondemos 200 igual: si devolvemos error, Meta reintentaría el mismo cuerpo roto.
        logger.warning("Webhook con JSON inválido; se ignora")
        return PlainTextResponse("ok")

    parsed = parse_webhook(payload)
    logger.info(
        "Webhook: %d mensaje(s), %d estado(s), %d descartado(s)",
        len(parsed.messages), parsed.statuses, len(parsed.skipped),
    )
    for reason in parsed.skipped:
        logger.warning("Mensaje descartado: %s", reason)

    for message in parsed.messages:
        if not seen_message_ids.check_and_add(message.message_id):
            logger.info("Mensaje repetido ignorado: %s", message.log_id)
            continue
        background_tasks.add_task(process_message, message, settings)

    return PlainTextResponse("ok")


async def process_message(message: IncomingMessage, settings: Settings) -> None:
    """Procesa un mensaje en segundo plano: texto o audio -> Intent Router -> respuesta."""
    try:
        logger.info("Procesando mensaje %s de tipo %s", message.log_id, message.type)
        started = time.perf_counter()
        if message.type == "text" and message.text:
            reply = await reply_for_text(message.text, message, settings, started)
        elif message.type == "audio" and message.media_id:
            reply = await reply_for_audio(message, settings, started)
        else:
            reply = messages.UNSUPPORTED_TYPE
        sent = await send_text(message.reply_address, reply, settings)
        if sent:
            logger.info("Respuesta enviada para el mensaje %s", message.log_id)
        else:
            logger.warning("No se pudo enviar la respuesta para el mensaje %s", message.log_id)
    except Exception:  # nunca dejamos que un error tumbe el servidor
        logger.exception("Error procesando el mensaje %s", message.log_id)


async def reply_for_audio(message: IncomingMessage, settings: Settings, started: float) -> str:
    """Transcribe la nota de voz y la pasa al Intent Router. Registra tiempos, nunca el texto."""
    try:
        result = await transcribe_media(message.media_id or "", settings)
    except SttError as error:
        logger.warning("No se pudo transcribir el mensaje %s: %s", message.log_id, error)
        return messages.AUDIO_FAILED
    logger.info(
        "Audio %s transcrito: t_descarga=%.2fs t_convert=%.2fs t_stt=%.2fs",
        message.log_id, result.t_descarga, result.t_convert, result.t_stt,
    )
    if not result.text:
        return messages.AUDIO_EMPTY
    # En pruebas mostramos lo que escuchó Whisper para detectar errores de voz.
    heard = messages.HEARD_AUDIO.format(text=result.text)
    return heard + "\n" + await reply_for_text(result.text, message, settings, started)


async def reply_for_text(text: str, message: IncomingMessage, settings: Settings, started: float) -> str:
    """Pasa el texto por el Intent Router, registra la decisión y arma la respuesta."""
    decision = await route(text, settings)
    log_decision(message, decision, time.perf_counter() - started)
    return messages.reply_for_decision(decision)


def log_decision(message: IncomingMessage, decision: RouterDecision, t_total: float) -> None:
    """Registra la decisión como JSON. Solo campos estructurados: nunca el texto ni la descripción."""
    extraction = decision.extraction
    summary = {
        "intent": extraction.intent if extraction else None,
        "accion": decision.action,
        "gastos_llm": [{"monto_cop": g.monto_cop, "categoria": g.categoria} for g in extraction.gastos]
        if extraction else [],
        "monto_cop": decision.monto_cop,
        "candidatos": list(decision.candidatos),
        "motivo": decision.motivo,
        "t_llm": round(decision.t_llm, 2),
        "t_total": round(t_total, 2),
    }
    logger.info("Decisión %s: %s", message.log_id, json.dumps(summary, ensure_ascii=False))
