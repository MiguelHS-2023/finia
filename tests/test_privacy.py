"""Pruebas de app/privacy.py: HMAC del teléfono y respuestas de consentimiento."""

import hashlib

import pytest

from app.privacy import hash_message_id, hash_user, is_no, is_yes, normalize_answer

KEY = "clave-ficticia"
PHONE = "573000000000"


def test_user_hash_is_hmac_not_plain_sha256() -> None:
    digest = hash_user(PHONE, None, KEY)
    assert len(digest) == 64
    assert PHONE not in digest
    assert digest != hashlib.sha256(PHONE.encode()).hexdigest()  # un SHA-256 simple sería reversible


def test_user_hash_depends_on_key() -> None:
    assert hash_user(PHONE, None, KEY) != hash_user(PHONE, None, "otra-clave")


def test_user_hash_ignores_phone_formatting() -> None:
    assert hash_user("+57 300 000 0000", None, KEY) == hash_user(PHONE, None, KEY)


def test_user_hash_uses_bsuid_when_phone_is_missing() -> None:
    by_bsuid = hash_user(None, "CO.123", KEY)
    assert by_bsuid != hash_user(PHONE, None, KEY)
    assert by_bsuid == hash_user("", "CO.123", KEY)


def test_user_hash_without_identifiers_fails() -> None:
    with pytest.raises(ValueError):
        hash_user(None, None, KEY)


def test_message_hash_differs_from_user_hash() -> None:
    assert hash_message_id("wamid.X", KEY) != hash_user(None, "wamid.X", KEY)
    assert len(hash_message_id("wamid.X", KEY)) == 64


def test_normalize_answer() -> None:
    assert normalize_answer("¡Sí, ACEPTO!") == "si acepto"
    assert normalize_answer("  Sí.  ") == "si"


@pytest.mark.parametrize("text", ["SÍ", "si", "Sí.", "acepto", "Sí, acepto", "claro que sí"])
def test_yes_answers(text: str) -> None:
    assert is_yes(text)
    assert not is_no(text)


@pytest.mark.parametrize("text", ["NO", "no.", "No acepto", "no gracias"])
def test_no_answers(text: str) -> None:
    assert is_no(text)
    assert not is_yes(text)


@pytest.mark.parametrize("text", [
    "me tomé un tinto por mil, sí", "si me gasté cinco lucas", "", None, "sí no", "ok",
])
def test_other_messages_are_neither_yes_nor_no(text) -> None:
    assert not is_yes(text)
    assert not is_no(text)
