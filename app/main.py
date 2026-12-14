"""Servidor FastAPI: rutas /health, GET /webhook y POST /webhook."""

import hmac
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, FastAPI, Query, Request, Response
from fastapi.responses import PlainTextResponse

from sqlalchemy import Engine

from app import db
from app.config import Settings, load_settings
from app.conversation import handle_message
from app.monitoring import GOAL_EXTREMO_SECONDS, GOAL_REGISTRO_SECONDS, MessageTrace, Monitor
from app.nlp import LLM_MODEL
from app.privacy import hash_message_id
from app.stt import STT_MODEL
from app.whatsapp import IncomingMessage, parse_webhook, send_text, verify_signature

logger = logging.getLogger(__name__)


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
    """Al arrancar, carga y valida la configuración y abre la base de datos; si falta algo, no inicia."""
    logging.getLogger("uvicorn.access").addFilter(HideQueryStringFilter())
    configure_app_logging()
    app.state.settings = load_settings()
    app.state.engine = db.create_db_engine(app.state.settings.database_url)
    app.state.monitor = Monitor.start({
        "stt_model": STT_MODEL, "llm_model": LLM_MODEL,
        "meta_registro_s": GOAL_REGISTRO_SECONDS, "meta_extremo_s": GOAL_EXTREMO_SECONDS,
    })
    yield
    app.state.monitor.finish()
    app.state.engine.dispose()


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
    # El tiempo de registro empieza aquí, apenas llega el webhook.
    received_at, received_wall = time.perf_counter(), time.time()
    settings: Settings = request.app.state.settings
    monitor: Monitor = request.app.state.monitor
    engine: Engine = request.app.state.engine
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
        # Idempotencia: si Meta reenvía un mensaje que ya recibimos, se ignora.
        if not db.mark_message_processed(engine, hash_message_id(message.message_id, settings.phone_hash_key)):
            logger.info("Mensaje repetido ignorado: %s", message.log_id)
            continue
        trace = MessageTrace(tipo=message.type, sent_at=message.sent_at,
                             received_at=received_at, received_wall=received_wall)
        background_tasks.add_task(process_message, message, settings, engine, monitor, trace)

    return PlainTextResponse("ok")


async def process_message(
    message: IncomingMessage, settings: Settings, engine: Engine, monitor: Monitor, trace: MessageTrace
) -> None:
    """Procesa un mensaje en segundo plano, envía la respuesta y registra los tiempos.

    Nunca deja escapar una excepción.
    """
    try:
        logger.info("Procesando mensaje %s de tipo %s", message.log_id, message.type)
        reply = await handle_message(message, settings, engine, trace)
        sent = await send_text(message.reply_address, reply, settings)
        trace.mark_replied()
        monitor.log_message(trace, sent, message.log_id)
        if sent:
            logger.info("Respuesta enviada para el mensaje %s", message.log_id)
        else:
            logger.warning("No se pudo enviar la respuesta para el mensaje %s", message.log_id)
    except Exception:  # nunca dejamos que un error tumbe el servidor
        logger.exception("Error procesando el mensaje %s", message.log_id)
