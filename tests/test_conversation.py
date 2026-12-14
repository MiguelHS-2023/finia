"""Pruebas del flujo de conversación (app/conversation.py) con base en memoria y Groq simulado."""

import asyncio
import itertools

import pytest
from sqlmodel import Session, select

from app import conversation, db, messages
from app.intent_router import RouterDecision
from app.monitoring import MessageTrace
from app.nlp import Expense, Extraction
from app.stt import SttError, TranscriptionResult
from app.whatsapp import IncomingMessage

FAKE_PHONE = "573000000000"


def gasto(monto: int, categoria: str | None, descripcion: str = "dato ficticio") -> Expense:
    return Expense(monto_cop=monto, categoria=categoria, descripcion=descripcion)


def save(*gastos: Expense) -> RouterDecision:
    extraction = Extraction(intent="registrar_gasto", gastos=list(gastos))
    return RouterDecision("guardar_gasto", extraction, tuple(gastos), sum(g.monto_cop for g in gastos))


def correct(*gastos: Expense) -> RouterDecision:
    return RouterDecision("corregir", Extraction(intent="corregir", gastos=list(gastos)), tuple(gastos))


def intent_only(action: str, intent: str) -> RouterDecision:
    return RouterDecision(action, Extraction(intent=intent, gastos=[]))


# Lo que "respondería" el LLM a cada texto de prueba.
DECISIONS: dict[str, RouterDecision] = {
    "un tinto de dos mil": save(gasto(2000, "Comida y antojos", "tinto")),
    "buseta de tres mil": save(gasto(3000, "Transporte", "buseta")),
    "pasaje y empanada": save(gasto(3700, "Transporte", "pasaje"), gasto(2500, "Comida y antojos", "empanada")),
    "¿cuánto llevo?": intent_only("consultar_acumulado", "consultar_acumulado"),
    "no, eran cuatro lucas": correct(gasto(4000, None)),
    "no, el pasaje fue 3.800": correct(gasto(3800, "Transporte")),
    "borra mis datos": intent_only("confirmar_borrado", "borrar_datos"),
    "hola": intent_only("ayuda", "ayuda"),
}


class FakeBot:
    """Envía mensajes ficticios a handle_message y guarda lo que pasó."""

    def __init__(self, settings, engine) -> None:
        self.settings = settings
        self.engine = engine
        self.router_calls: list[str] = []
        self.stt_calls: list[str] = []
        self.transcription: str | None = "un tinto de dos mil"
        self._ids = itertools.count(1)

    def send(self, text: str, phone: str = FAKE_PHONE, message_id: str | None = None) -> str:
        message = IncomingMessage(message_id=message_id or f"wamid.{next(self._ids)}", type="text",
                                  phone=phone, text=text)
        return asyncio.run(conversation.handle_message(message, self.settings, self.engine))

    def send_audio(self, phone: str = FAKE_PHONE) -> str:
        message = IncomingMessage(message_id=f"wamid.{next(self._ids)}", type="audio", phone=phone, media_id="MEDIA1")
        return asyncio.run(conversation.handle_message(message, self.settings, self.engine))

    def accept(self, phone: str = FAKE_PHONE) -> None:
        assert self.send("hola", phone) == messages.PRIVACY_NOTICE
        assert self.send("Sí", phone) == messages.CONSENT_THANKS

    def users(self) -> list[db.User]:
        with Session(self.engine) as session:
            return list(session.exec(select(db.User)).all())

    def expenses(self) -> list[tuple[int, str]]:
        with Session(self.engine) as session:
            return [(e.monto_cop, e.categoria) for e in session.exec(select(db.Expense).order_by(db.Expense.id)).all()]


@pytest.fixture
def bot(fake_settings, monkeypatch) -> FakeBot:
    fake = FakeBot(fake_settings, db.create_db_engine("sqlite://"))

    async def fake_route(text: str, settings, client=None) -> RouterDecision:
        fake.router_calls.append(text)
        return DECISIONS.get(text, RouterDecision("no_entendido"))

    async def fake_transcribe(media_id: str, settings, client=None) -> TranscriptionResult:
        fake.stt_calls.append(media_id)
        if fake.transcription is None:
            raise SttError("Groq no transcribió: HTTP 500")
        return TranscriptionResult(fake.transcription, 0.1, 0.2, 0.0, 0.5)

    monkeypatch.setattr(conversation, "route", fake_route)
    monkeypatch.setattr(conversation, "transcribe_media", fake_transcribe)
    return fake


# --- Consentimiento ---

def test_first_message_gets_privacy_notice_and_is_not_processed(bot) -> None:
    assert bot.send("un tinto de dos mil") == messages.PRIVACY_NOTICE
    assert bot.router_calls == []
    [user] = bot.users()
    assert user.notice_sent_at is not None and user.consent_at is None
    assert bot.expenses() == []


def test_audio_before_consent_is_not_transcribed(bot) -> None:
    bot.send("hola")
    assert bot.send_audio() == messages.PRIVACY_NOTICE
    assert bot.stt_calls == [] and bot.router_calls == []


def test_other_text_before_consent_repeats_notice(bot) -> None:
    bot.send("hola")
    assert bot.send("un tinto de dos mil") == messages.PRIVACY_NOTICE
    assert bot.router_calls == []


def test_yes_gives_consent(bot) -> None:
    bot.accept()
    [user] = bot.users()
    assert user.consent_at is not None


def test_no_declines_and_removes_record(bot) -> None:
    bot.send("hola")
    assert bot.send("No") == messages.CONSENT_DECLINED
    assert bot.users() == []


def test_yes_without_seeing_notice_does_not_count(bot) -> None:
    assert bot.send("sí") == messages.PRIVACY_NOTICE
    assert bot.users()[0].consent_at is None


def test_phone_is_never_stored(bot) -> None:
    bot.accept()
    bot.send("un tinto de dos mil")
    [user] = bot.users()
    assert FAKE_PHONE not in user.user_hash and len(user.user_hash) == 64


# --- Registro de gastos y acumulado semanal ---

def test_expense_is_saved_without_weekly_total(bot) -> None:
    bot.accept()
    assert bot.send("un tinto de dos mil") == "Anoté $2.000 en Comida y antojos."
    assert bot.send("buseta de tres mil") == "Anoté $3.000 en Transporte."
    assert bot.expenses() == [(2000, "Comida y antojos"), (3000, "Transporte")]


def test_weekly_total_only_when_asked(bot) -> None:
    bot.accept()
    assert "esta semana" not in bot.send("un tinto de dos mil")
    assert bot.send("¿cuánto llevo?") == "Esta semana llevas $2.000:\n• Comida y antojos: $2.000"


def test_several_expenses_are_saved(bot) -> None:
    bot.accept()
    reply = bot.send("pasaje y empanada")
    assert reply == "Anoté 2 gastos:\n• $3.700 en Transporte\n• $2.500 en Comida y antojos"
    assert bot.expenses() == [(3700, "Transporte"), (2500, "Comida y antojos")]


def test_same_message_twice_is_saved_once(bot) -> None:
    bot.accept()
    bot.send("un tinto de dos mil", message_id="wamid.MISMO")
    bot.send("un tinto de dos mil", message_id="wamid.MISMO")
    assert bot.expenses() == [(2000, "Comida y antojos")]


def test_weekly_summary_by_category(bot) -> None:
    bot.accept()
    bot.send("pasaje y empanada")
    bot.send("buseta de tres mil")
    assert bot.send("¿cuánto llevo?") == (
        "Esta semana llevas $9.200:\n• Transporte: $6.700\n• Comida y antojos: $2.500")


def test_weekly_summary_when_empty(bot) -> None:
    bot.accept()
    assert bot.send("¿cuánto llevo?") == messages.WEEK_EMPTY


def test_users_do_not_see_each_other(bot) -> None:
    bot.accept()
    bot.accept(phone="573111111111")
    bot.send("un tinto de dos mil")
    assert bot.send("¿cuánto llevo?", phone="573111111111") == messages.WEEK_EMPTY


# --- Corrección del último gasto ---

def test_correct_last_expense(bot) -> None:
    bot.accept()
    bot.send("buseta de tres mil")
    bot.send("un tinto de dos mil")
    reply = bot.send("no, eran cuatro lucas")
    assert reply == "Listo, lo corregí: $4.000 en Comida y antojos."
    assert bot.expenses() == [(3000, "Transporte"), (4000, "Comida y antojos")]
    assert bot.send("¿cuánto llevo?").startswith("Esta semana llevas $7.000")


def test_correct_one_of_several_by_category(bot) -> None:
    bot.accept()
    bot.send("pasaje y empanada")
    assert bot.send("no, el pasaje fue 3.800").startswith("Listo, lo corregí: $3.800 en Transporte.")


def test_ambiguous_correction_asks_which(bot) -> None:
    bot.accept()
    bot.send("pasaje y empanada")
    reply = bot.send("no, eran cuatro lucas")
    assert reply.startswith("Tu último mensaje tenía varios gastos ($3.700 en Transporte y $2.500 en Comida y antojos)")
    assert bot.expenses() == [(3700, "Transporte"), (2500, "Comida y antojos")]


def test_correction_without_expenses(bot) -> None:
    bot.accept()
    assert bot.send("no, eran cuatro lucas") == messages.NOTHING_TO_CORRECT


# --- Borrado de datos ---

def test_delete_requires_confirmation_then_deletes_everything(bot) -> None:
    bot.accept()
    bot.send("un tinto de dos mil")
    assert bot.send("borra mis datos") == messages.DELETE_CONFIRM
    assert bot.expenses() != []  # todavía no borra nada
    calls_before = len(bot.router_calls)
    assert bot.send("SÍ") == messages.DELETED
    assert len(bot.router_calls) == calls_before  # el SÍ no pasa por el LLM
    assert bot.expenses() == [] and bot.users() == []
    assert bot.send("hola") == messages.PRIVACY_NOTICE  # vuelve a empezar desde el aviso


def test_delete_cancelled_with_no(bot) -> None:
    bot.accept()
    bot.send("un tinto de dos mil")
    bot.send("borra mis datos")
    assert bot.send("no") == messages.DELETE_CANCELLED
    assert bot.expenses() == [(2000, "Comida y antojos")]
    assert bot.send("sí") != messages.DELETED  # la confirmación ya no está pendiente


def test_other_message_cancels_pending_delete_and_is_processed(bot) -> None:
    bot.accept()
    bot.send("borra mis datos")
    assert bot.send("buseta de tres mil").startswith("Anoté $3.000 en Transporte.")
    assert bot.users()[0].pending_action is None


# --- Audio, otros tipos y privacidad de los logs ---

def test_audio_is_transcribed_and_saved(bot) -> None:
    bot.accept()
    reply = bot.send_audio()
    assert reply == ("Escuché: «un tinto de dos mil»\n"
                     "Anoté $2.000 en Comida y antojos.")
    assert bot.stt_calls == ["MEDIA1"]


def test_audio_failure_asks_to_resend(bot) -> None:
    bot.accept()
    bot.transcription = None
    assert bot.send_audio() == messages.AUDIO_FAILED
    assert bot.router_calls == []


def test_empty_transcription_asks_to_resend(bot) -> None:
    bot.accept()
    bot.transcription = ""
    assert bot.send_audio() == messages.AUDIO_EMPTY


def test_unsupported_type_after_consent(bot) -> None:
    bot.accept()
    image = IncomingMessage(message_id="wamid.IMG", type="image", phone=FAKE_PHONE)
    assert asyncio.run(conversation.handle_message(image, bot.settings, bot.engine)) == messages.UNSUPPORTED_TYPE


def test_logs_have_no_text_phone_or_description(bot, caplog) -> None:
    with caplog.at_level("INFO", logger="app"):
        bot.accept()
        bot.send("pasaje y empanada")
    assert '"gastos_llm": [{"monto_cop": 3700, "categoria": "Transporte"}' in caplog.text
    assert "pasaje y empanada" not in caplog.text
    assert '"empanada"' not in caplog.text
    assert FAKE_PHONE not in caplog.text


# --- Ficha de medición para W&B (Fase 9) ---

def run_traced(bot, message: IncomingMessage) -> MessageTrace:
    trace = MessageTrace(tipo=message.type)
    asyncio.run(conversation.handle_message(message, bot.settings, bot.engine, trace))
    return trace


def test_trace_of_audio_expense_has_times_and_category(bot) -> None:
    bot.accept()
    trace = run_traced(bot, IncomingMessage(message_id="wamid.A9", type="audio", phone=FAKE_PHONE, media_id="M"))
    assert trace.t_descarga == pytest.approx(0.3)  # 0,1 s URL + 0,2 s descarga (TranscriptionResult falso)
    assert trace.t_stt == 0.5
    assert trace.pipeline and trace.accion == "guardar_gasto" and trace.intent == "registrar_gasto"
    assert trace.categorias == ["Comida y antojos"]


def test_trace_of_several_expenses_keeps_all_categories(bot) -> None:
    bot.accept()
    trace = run_traced(bot, IncomingMessage(message_id="wamid.T9", type="text", phone=FAKE_PHONE,
                                            text="pasaje y empanada"))
    assert trace.categorias == ["Transporte", "Comida y antojos"]


def test_trace_before_consent_is_not_full_pipeline(bot) -> None:
    trace = run_traced(bot, IncomingMessage(message_id="wamid.C9", type="text", phone=FAKE_PHONE, text="hola"))
    assert trace.accion == "consentimiento" and not trace.pipeline


def test_trace_of_failed_audio(bot) -> None:
    bot.accept()
    bot.transcription = None
    trace = run_traced(bot, IncomingMessage(message_id="wamid.F9", type="audio", phone=FAKE_PHONE, media_id="M"))
    assert trace.accion == "audio_fallido" and not trace.pipeline
