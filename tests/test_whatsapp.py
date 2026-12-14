"""Pruebas de app/whatsapp.py: firma, lectura del payload y send_text."""

import hashlib
import hmac
import json

import httpx
import pytest

from app.whatsapp import parse_incoming_messages, send_text, verify_signature

FAKE_PHONE = "573000000000"


def make_payload(*messages: dict) -> dict:
    """Arma un payload con la forma documentada por Meta."""
    return {
        "object": "whatsapp_business_account",
        "entry": [{
            "id": "WABA_ID",
            "changes": [{
                "field": "messages",
                "value": {
                    "messaging_product": "whatsapp",
                    "metadata": {"display_phone_number": "15550000000", "phone_number_id": "123"},
                    "messages": list(messages),
                },
            }],
        }],
    }


def text_msg(msg_id: str = "wamid.TEXT1", body: str = "un tinto por dos lucas") -> dict:
    return {"from": FAKE_PHONE, "id": msg_id, "timestamp": "1765000000",
            "type": "text", "text": {"body": body}}


def audio_msg(msg_id: str = "wamid.AUDIO1") -> dict:
    return {"from": FAKE_PHONE, "id": msg_id, "timestamp": "1765000000", "type": "audio",
            "audio": {"id": "MEDIA123", "mime_type": "audio/ogg; codecs=opus", "voice": True}}


def sign(body: bytes, secret: str) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


# --- Firma ---

def test_valid_signature_is_accepted() -> None:
    body = b'{"a": 1}'
    assert verify_signature(body, sign(body, "secreto"), "secreto")


@pytest.mark.parametrize("header", [None, "", "sha1=abc", "sha256=deadbeef"])
def test_invalid_signature_is_rejected(header: str | None) -> None:
    assert not verify_signature(b'{"a": 1}', header, "secreto")


def test_signature_fails_if_body_changes() -> None:
    header = sign(b'{"monto": 2000}', "secreto")
    assert not verify_signature(b'{"monto": 9000}', header, "secreto")


# --- Lectura del payload ---

def test_parses_text_message() -> None:
    [msg] = parse_incoming_messages(make_payload(text_msg()))
    assert (msg.message_id, msg.phone, msg.type) == ("wamid.TEXT1", FAKE_PHONE, "text")
    assert msg.text == "un tinto por dos lucas"
    assert msg.media_id is None


def test_parses_audio_message() -> None:
    [msg] = parse_incoming_messages(make_payload(audio_msg()))
    assert msg.type == "audio"
    assert msg.media_id == "MEDIA123"
    assert msg.text is None


def test_status_updates_are_ignored() -> None:
    payload = make_payload()
    payload["entry"][0]["changes"][0]["value"].pop("messages")
    payload["entry"][0]["changes"][0]["value"]["statuses"] = [{"id": "wamid.X", "status": "delivered"}]
    assert parse_incoming_messages(payload) == []


@pytest.mark.parametrize("payload", [{}, {"entry": None}, {"entry": [{"changes": [{}]}]}, []])
def test_malformed_payload_returns_empty(payload) -> None:
    assert parse_incoming_messages(payload) == []


FAKE_BSUID = "CO.13491208655302741918"


def test_message_with_only_bsuid_is_accepted() -> None:
    """Si el usuario tiene nombre de usuario, Meta puede omitir "from" y mandar solo el BSUID."""
    raw = text_msg()
    raw.pop("from")
    raw["from_user_id"] = FAKE_BSUID
    [msg] = parse_incoming_messages(make_payload(raw))
    assert msg.phone is None
    assert msg.reply_address == FAKE_BSUID
    assert FAKE_BSUID not in repr(msg)


def test_phone_is_preferred_over_bsuid() -> None:
    raw = text_msg()
    raw["from_user_id"] = FAKE_BSUID
    [msg] = parse_incoming_messages(make_payload(raw))
    assert msg.reply_address == FAKE_PHONE


def test_skipped_message_reason_names_fields_not_values() -> None:
    from app.whatsapp import parse_webhook
    raw = text_msg()
    raw.pop("from")
    parsed = parse_webhook(make_payload(raw))
    assert parsed.messages == []
    [reason] = parsed.skipped
    assert "from/from_user_id" in reason
    assert "un tinto" not in reason and "wamid" not in reason


def test_parse_webhook_counts_statuses() -> None:
    from app.whatsapp import parse_webhook
    payload = make_payload()
    payload["entry"][0]["changes"][0]["value"]["statuses"] = [{"id": "a"}, {"id": "b"}]
    assert parse_webhook(payload).statuses == 2


def test_send_text_to_bsuid_uses_recipient_field(fake_settings) -> None:
    import asyncio
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await send_text(FAKE_BSUID, "Hola", fake_settings, client)

    assert asyncio.run(go()) is True
    assert seen["body"]["recipient"] == FAKE_BSUID
    assert "to" not in seen["body"]


def test_message_without_id_is_skipped() -> None:
    broken = text_msg()
    broken.pop("id")
    assert parse_incoming_messages(make_payload(broken)) == []


def test_phone_not_in_repr() -> None:
    [msg] = parse_incoming_messages(make_payload(text_msg()))
    assert FAKE_PHONE not in repr(msg)


def test_log_id_hides_wamid() -> None:
    """El wamid es base64 y contiene el teléfono: en logs solo va una huella corta."""
    import base64
    wamid = "wamid." + base64.b64encode(f"\x1c\x18\x0c{FAKE_PHONE}xyz".encode()).decode()
    [msg] = parse_incoming_messages(make_payload(text_msg(msg_id=wamid)))
    assert len(msg.log_id) == 12
    assert wamid not in repr(msg) and wamid[6:] not in msg.log_id
    assert msg.log_id == parse_incoming_messages(make_payload(text_msg(msg_id=wamid)))[0].log_id


# --- send_text (con un transporte falso: no se llama a Meta) ---

async def run_send(fake_settings, handler) -> bool:
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        return await send_text(FAKE_PHONE, "Hola", fake_settings, client)


def test_send_text_builds_request(fake_settings) -> None:
    import asyncio
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["Authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"messages": [{"id": "wamid.OUT"}]})

    assert asyncio.run(run_send(fake_settings, handler)) is True
    assert seen["url"] == "https://graph.facebook.com/v27.0/123456789/messages"
    assert seen["auth"] == "Bearer token-ficticio"
    assert seen["body"] == {"messaging_product": "whatsapp", "recipient_type": "individual",
                            "to": FAKE_PHONE, "type": "text", "text": {"body": "Hola"}}


def test_send_text_returns_false_on_4xx_without_retry(fake_settings) -> None:
    import asyncio
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(400, json={"error": {"message": "bad"}})

    assert asyncio.run(run_send(fake_settings, handler)) is False
    assert len(calls) == 1


def test_graph_error_is_summarized_without_phone() -> None:
    from app.whatsapp import describe_graph_error
    response = httpx.Response(400, json={"error": {
        "message": f"Recipient {FAKE_PHONE} not in allowed list", "code": 131030, "error_subcode": None}})
    summary = describe_graph_error(response)
    assert "code=131030" in summary
    assert FAKE_PHONE not in summary
    assert describe_graph_error(httpx.Response(502, text="Bad gateway")) == "(respuesta sin JSON)"


def test_send_text_retries_on_network_error(fake_settings, monkeypatch) -> None:
    import asyncio

    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr("app.whatsapp.asyncio.sleep", no_sleep)
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectError("sin red")
        return httpx.Response(200, json={})

    assert asyncio.run(run_send(fake_settings, handler)) is True
    assert len(calls) == 2


def test_timestamp_is_parsed_as_unix_seconds() -> None:
    raw = {"from": "573000000000", "id": "wamid.TS", "type": "text", "timestamp": "1765700000",
           "text": {"body": "hola"}}
    payload = {"entry": [{"changes": [{"value": {"messages": [raw]}}]}]}
    [message] = parse_incoming_messages(payload)
    assert message.sent_at == 1765700000


def test_bad_or_missing_timestamp_is_none() -> None:
    raw = {"from": "573000000000", "id": "wamid.TS", "type": "text", "timestamp": "ayer", "text": {"body": "hola"}}
    payload = {"entry": [{"changes": [{"value": {"messages": [raw]}}]}]}
    assert parse_incoming_messages(payload)[0].sent_at is None
