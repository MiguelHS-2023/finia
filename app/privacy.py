"""Privacidad (Ley 1581 de 2012): seudonimización del teléfono y respuestas de consentimiento.

HMAC-SHA256 es un "hash con llave": sin PHONE_HASH_KEY nadie puede recalcularlo, así que no
se puede revertir probando todos los números de celular (como sí pasaría con un SHA-256 simple).
"""

import hashlib
import hmac
import re
import unicodedata

_NON_LETTERS_RE = re.compile(r"[^a-z ]+")
_SPACES_RE = re.compile(r"\s+")

# Respuestas aceptadas. Se comparan con el mensaje completo ya normalizado (sin tildes ni signos),
# para que una frase larga que solo contenga "sí" no cuente como aceptación.
YES_ANSWERS = frozenset({"si", "acepto", "si acepto", "si claro", "claro que si"})
NO_ANSWERS = frozenset({"no", "no acepto", "no gracias"})


def hmac_sha256(value: str, key: str) -> str:
    """HMAC-SHA256 en hexadecimal (64 caracteres)."""
    return hmac.new(key.encode(), value.encode(), hashlib.sha256).hexdigest()


def hash_user(phone: str | None, user_id: str | None, key: str) -> str:
    """Identificador seudónimo del usuario. Nunca se guarda ni se registra el teléfono en claro.

    Se usa el teléfono (solo dígitos). Si Meta no lo envía, se usa el BSUID con un prefijo
    para que nunca choque con un teléfono.
    """
    digits = re.sub(r"\D", "", phone or "")
    if digits:
        return hmac_sha256(digits, key)
    if user_id:
        return hmac_sha256("bsuid:" + user_id.strip(), key)
    raise ValueError("El mensaje no trae teléfono ni BSUID")


def hash_message_id(message_id: str, key: str) -> str:
    """Huella del ID de mensaje de Meta (el wamid lleva el teléfono codificado dentro)."""
    return hmac_sha256("msg:" + message_id, key)


def normalize_answer(text: str | None) -> str:
    """«¡Sí, ACEPTO!» -> "si acepto": minúsculas, sin tildes ni signos, espacios simples."""
    decomposed = unicodedata.normalize("NFD", (text or "").lower())
    without_accents = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return _SPACES_RE.sub(" ", _NON_LETTERS_RE.sub(" ", without_accents)).strip()


def is_yes(text: str | None) -> bool:
    return normalize_answer(text) in YES_ANSWERS


def is_no(text: str | None) -> bool:
    return normalize_answer(text) in NO_ANSWERS
