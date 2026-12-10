"""Pruebas de las rutas GET y POST /webhook de app/main.py."""

import hashlib
import hmac
import json

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.idempotency import SeenMessageIds

FAKE_PHONE = "573000000000"


@pytest.fixture
def client(fake_settings, monkeypatch):
    """Cliente de prueba con configuración ficticia y send_text simulado."""
    sent: list[tuple[str, str]] = []

    async def fake_send_text(to: str, body: str, settings, client=None) -> bool:
        sent.append((to, body))
        return True

    monkeypatch.setattr(main, "send_text", fake_send_text)
    monkeypatch.setattr(main, "seen_message_ids", SeenMessageIds())
    main.app.state.settings = fake_settings
    test_client = TestClient(main.app)  # sin "with": no ejecuta load_settings() ni lee .env
    test_client.sent = sent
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

def test_text_message_gets_echo(client) -> None:
    response = post_signed(client, payload_with(text_msg(body="un tinto")))
    assert response.status_code == 200
    assert client.sent == [(FAKE_PHONE, "Eco: un tinto")]


def test_audio_message_gets_reply(client) -> None:
    audio = {"from": FAKE_PHONE, "id": "wamid.A1", "type": "audio", "audio": {"id": "MEDIA1", "voice": True}}
    post_signed(client, payload_with(audio))
    assert len(client.sent) == 1
    assert "nota de voz" in client.sent[0][1]


def test_duplicate_message_is_processed_once(client) -> None:
    post_signed(client, payload_with(text_msg("wamid.REPETIDO")))
    post_signed(client, payload_with(text_msg("wamid.REPETIDO")))
    assert len(client.sent) == 1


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

