"""Flujo de un mensaje: consentimiento -> texto -> confirmación pendiente -> Intent Router -> base de datos.

Privacidad: antes de que el usuario acepte el aviso, su mensaje no se transcribe ni se envía
a Groq; solo se revisa si escribió SÍ o NO. Los logs llevan IDs con hash, nunca texto ni teléfono.
"""

import json
import logging
import time

from sqlalchemy import Engine
from sqlmodel import Session

from app import db, messages, privacy
from app.config import Settings
from app.intent_router import RouterDecision, route
from app.monitoring import MessageTrace
from app.stt import SttError, transcribe_media
from app.whatsapp import IncomingMessage

logger = logging.getLogger(__name__)


async def handle_message(
    message: IncomingMessage, settings: Settings, engine: Engine, trace: MessageTrace | None = None
) -> str:
    """Procesa un mensaje y devuelve el texto de respuesta. Anota tiempos y resultado en `trace`."""
    trace = trace or MessageTrace(tipo=message.type)
    started = time.perf_counter()
    user_hash = privacy.hash_user(message.phone, message.user_id, settings.phone_hash_key)
    msg_hash = privacy.hash_message_id(message.message_id, settings.phone_hash_key)

    with Session(engine) as session:
        user = db.get_user(session, user_hash)
        if user is None or user.consent_at is None:
            trace.accion = "consentimiento"
            return consent_reply(session, user, user_hash, message)
        pending = db.get_pending(user)

    if not (message.type == "text" and message.text) and not (message.type == "audio" and message.media_id):
        trace.accion = "tipo_no_soportado"
        return messages.UNSUPPORTED_TYPE
    text, heard = await get_text(message, settings, trace)
    if text is None:
        trace.accion = "audio_fallido"
        return heard  # aquí `heard` trae el mensaje de error del audio

    if pending == "borrar_datos":
        reply = resolve_pending_delete(engine, user_hash, text)
        if reply is not None:
            trace.accion = "respuesta_borrado"
            return heard + reply

    decision = await route(text, settings)
    record_decision(trace, decision)
    log_decision(message, decision, time.perf_counter() - started)
    with Session(engine) as session:
        user = db.get_user(session, user_hash)
        if user is None:  # borró sus datos mientras procesábamos este mensaje
            return messages.CONSENT_DECLINED
        return heard + apply_decision(session, user, decision, msg_hash)


def consent_reply(session: Session, user: db.User | None, user_hash: str, message: IncomingMessage) -> str:
    """Usuario nuevo o sin aceptar: muestra el aviso y espera un SÍ o NO escrito."""
    short_id = user_hash[:12]
    if user is None:
        db.create_user_with_notice(session, user_hash)
        logger.info("Usuario %s: aviso de privacidad enviado", short_id)
        return messages.PRIVACY_NOTICE
    answer = message.text if message.type == "text" else None
    if privacy.is_yes(answer):
        db.give_consent(session, user)
        logger.info("Usuario %s: aceptó el aviso de privacidad", short_id)
        return messages.CONSENT_THANKS
    if privacy.is_no(answer):
        db.delete_user_data(session, user)  # no guardamos nada de quien no acepta
        logger.info("Usuario %s: no aceptó; se borró su registro", short_id)
        return messages.CONSENT_DECLINED
    return messages.PRIVACY_NOTICE


async def get_text(
    message: IncomingMessage, settings: Settings, trace: MessageTrace | None = None
) -> tuple[str | None, str]:
    """Devuelve (texto, prefijo de respuesta). Para audios el prefijo es «Escuché: …».

    Si el audio falla, devuelve (None, mensaje de error para el usuario).
    """
    if message.type == "text":
        return message.text, ""
    try:
        result = await transcribe_media(message.media_id or "", settings)
    except SttError as error:
        logger.warning("No se pudo transcribir el mensaje %s: %s", message.log_id, error)
        return None, messages.AUDIO_FAILED
    logger.info(
        "Audio %s transcrito: t_descarga=%.2fs t_convert=%.2fs t_stt=%.2fs",
        message.log_id, result.t_descarga, result.t_convert, result.t_stt,
    )
    if trace is not None:
        trace.t_descarga, trace.t_convert, trace.t_stt = result.t_descarga, result.t_convert, result.t_stt
    if not result.text:
        return None, messages.AUDIO_EMPTY
    return result.text, messages.HEARD_AUDIO.format(text=result.text) + "\n"


def resolve_pending_delete(engine: Engine, user_hash: str, text: str) -> str | None:
    """El usuario pidió borrar sus datos: SÍ borra, NO cancela. Otra cosa cancela y sigue normal (None)."""
    with Session(engine) as session:
        user = db.get_user(session, user_hash)
        if user is None:
            return messages.DELETED
        if privacy.is_yes(text):
            deleted = db.delete_user_data(session, user)
            logger.info("Usuario %s: borró sus datos (%d gastos)", user_hash[:12], deleted)
            return messages.DELETED
        db.clear_pending(session, user)
        return messages.DELETE_CANCELLED if privacy.is_no(text) else None


def apply_decision(session: Session, user: db.User, decision: RouterDecision, msg_hash: str) -> str:
    """Ejecuta la decisión del router. Solo aquí se escribe en la base de datos."""
    action = decision.action
    if action == "guardar_gasto":
        rows = db.add_expenses(session, user, msg_hash, decision.gastos)
        return messages.expenses_saved([(r.monto_cop, r.categoria) for r in rows], db.weekly_total(session, user))
    if action == "consultar_acumulado":
        return messages.week_summary(db.weekly_totals(session, user))
    if action == "corregir":
        return correction_reply(session, user, decision)
    if action == "confirmar_borrado":  # borrar nunca es inmediato: primero se pide un SÍ
        db.set_pending(session, user, "borrar_datos")
        return messages.DELETE_CONFIRM
    return messages.reply_for_decision(decision)


def correction_reply(session: Session, user: db.User, decision: RouterDecision) -> str:
    result = db.correct_last_expenses(session, user, decision.gastos)
    if result.status == "sin_gastos":
        return messages.NOTHING_TO_CORRECT
    lines = [(e.monto_cop, e.categoria) for e in result.expenses]
    if result.status == "ambiguo":
        return messages.correction_ambiguous(lines)
    return messages.corrected(lines, db.weekly_total(session, user))


def record_decision(trace: MessageTrace, decision: RouterDecision) -> None:
    """Anota en la ficha de medición lo que decidió el router (solo etiquetas, nunca texto)."""
    extraction = decision.extraction
    trace.pipeline = True
    trace.t_llm = decision.t_llm
    trace.intent = extraction.intent if extraction else ""
    trace.accion = decision.action
    gastos = decision.gastos or (tuple(extraction.gastos) if extraction else ())
    trace.categorias = [g.categoria for g in gastos if g.categoria]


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
