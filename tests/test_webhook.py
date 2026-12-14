"""Pruebas de las rutas GET y POST /webhook de app/main.py.

El flujo de conversación (handle_message) se simula aquí; se prueba en test_conversation.py.
"""

import hashlib
import hmac
import json
import time

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app import db
from app.monitoring import Monitor

FAKE_PHONE = "573000000000"


@pytest.fixture
def client(fake_settings, monkeypatch):
    """Cliente de prueba: configuración ficticia, base en memoria, conversación y envío simulados."""
    sent: list[tuple[str, str]] = []
    handled: list[str] = []

    async def fake_handle_message(message, settings, engine, trace=None) -> str:
        handled.append(message.message_id)
        return "respuesta de prueba"

    async def fake_send_text(to: str, body: str, settings, client=None) -> bool:
        sent.append((to, body))
        return True

    monkeypatch.setattr(main, "handle_message", fake_handle_message)
    monkeypatch.setattr(main, "send_text", fake_send_text)
    main.app.state.settings = fake_settings
    main.app.state.engine = db.create_db_engine("sqlite://")
    main.app.state.monitor = Monitor(None)  # sin W&B: solo acumula los tiempos en memoria
    test_client = TestClient(main.app)  # sin "with": no ejecuta load_settings() ni lee .env
    test_client.sent = sent
    test_client.handled = handled
    return test_client


def post_signed(client, payload: dict, secret: str = "secreto-ficticio"):
    body = json.dumps(payload).encode()
    signature = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return client.post("/webhook", content=body,
                       headers={"X-Hub-Signature-256": signature, "Content-Type": "application/json"})


def payload_with(*messages: dict) -> dict:
    return {"object": "whatsapp_business_account",
            "entry": [{"changes": [{"field": "messages", "value": {"messages": list(messages)}}]}]}


def text_msg(msg_id: str = "wamid.T1", body: str = "hola") -> dict:
    return {"from": FAKE_PHONE, "id": msg_id, "type": "text", "text": {"body": body}}


# --- GET /webhook (verificación) ---

def test_verify_returns_challenge(client) -> None:
    params = {"hub.mode": "subscribe", "hub.verify_token": "verify-ficticio", "hub.challenge": "1158201444"}
    response = client.get("/webhook", params=params)
    assert response.status_code == 200
    assert response.text == "1158201444"


@pytest.mark.parametrize("params", [
    {"hub.mode": "subscribe", "hub.verify_token": "otro", "hub.challenge": "1"},
    {"hub.mode": "unsubscribe", "hub.verify_token": "verify-ficticio", "hub.challenge": "1"},
    {},
])
def test_verify_rejects_bad_requests(client, params) -> None:
    assert client.get("/webhook", params=params).status_code == 403


def test_access_log_filter_hides_query_string() -> None:
    import logging
    record = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d',
                               ("127.0.0.1:1", "GET", "/webhook?hub.verify_token=secreto", "1.1", 200), None)
    main.HideQueryStringFilter().filter(record)
    assert "secreto" not in record.getMessage()
    assert "/webhook" in record.getMessage()


# --- POST /webhook ---

def test_message_is_handled_and_answered(client) -> None:
    response = post_signed(client, payload_with(text_msg(body="un tinto")))
    assert response.status_code == 200
    assert client.handled == ["wamid.T1"]
    assert client.sent == [(FAKE_PHONE, "respuesta de prueba")]


def test_duplicate_message_is_processed_once(client) -> None:
    post_signed(client, payload_with(text_msg("wamid.REPETIDO")))
    post_signed(client, payload_with(text_msg("wamid.REPETIDO")))
    assert len(client.sent) == 1


def test_processed_message_ids_are_stored_hashed(client) -> None:
    from sqlmodel import Session, select
    post_signed(client, payload_with(text_msg("wamid.GUARDADO")))
    with Session(main.app.state.engine) as session:
        stored = [row.msg_hash for row in session.exec(select(db.ProcessedMessage)).all()]
    assert len(stored) == 1
    assert "wamid" not in stored[0] and len(stored[0]) == 64


def test_handler_error_does_not_crash_webhook(client, monkeypatch) -> None:
    async def broken_handler(*args):
        raise RuntimeError("falla inesperada")

    monkeypatch.setattr(main, "handle_message", broken_handler)
    response = post_signed(client, payload_with(text_msg()))
    assert response.status_code == 200
    assert client.sent == []


def test_bad_signature_is_rejected(client) -> None:
    response = post_signed(client, payload_with(text_msg()), secret="secreto-equivocado")
    assert response.status_code == 401
    assert client.sent == []


def test_missing_signature_is_rejected(client) -> None:
    response = client.post("/webhook", json=payload_with(text_msg()))
    assert response.status_code == 401


def test_invalid_json_still_returns_200(client) -> None:
    body = b"esto no es json"
    signature = "sha256=" + hmac.new(b"secreto-ficticio", body, hashlib.sha256).hexdigest()
    response = client.post("/webhook", content=body, headers={"X-Hub-Signature-256": signature})
    assert response.status_code == 200
    assert client.sent == []


def test_status_only_payload_returns_200_without_reply(client) -> None:
    payload = {"entry": [{"changes": [{"value": {"statuses": [{"id": "wamid.S", "status": "read"}]}}]}]}
    assert post_signed(client, payload).status_code == 200
    assert client.sent == []


# --- Medición de tiempos (Fase 9) ---

def test_reply_times_are_measured(client, monkeypatch) -> None:
    logged = []
    monkeypatch.setattr(main.app.state.monitor, "log_message",
                        lambda trace, enviado, log_id="": logged.append((trace, enviado)))
    sent_at = int(time.time()) - 3  # el usuario lo envió hace 3 segundos
    post_signed(client, payload_with({**text_msg(), "timestamp": str(sent_at)}))
    [(trace, enviado)] = logged
    assert enviado is True
    assert trace.tipo == "text" and trace.sent_at == sent_at
    assert 0 <= trace.t_total < 3  # registro: desde que llegó el webhook
    assert 3 <= trace.t_extremo < 6  # extremo a extremo: desde que el usuario lo envió


def test_message_without_timestamp_has_no_end_to_end_time(client, monkeypatch) -> None:
    logged = []
    monkeypatch.setattr(main.app.state.monitor, "log_message",
                        lambda trace, enviado, log_id="": logged.append(trace))
    post_signed(client, payload_with(text_msg()))
    assert logged[0].t_total is not None and logged[0].t_extremo is None
