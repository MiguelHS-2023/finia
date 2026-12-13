"""Parser determinista de montos en pesos colombianos (sin LLM).

Corre en paralelo al LLM como doble verificación: si ambos no coinciden, el bot pide confirmación.
Entiende cifras («5.000», «$20000», «5 mil»), palabras («mil quinientos») y la jerga aprobada
en CLAUDE.md: «luca(s)» = 1.000, «palo(s)» = 1.000.000, «medio palo» = 500.000.
"""

import re
import unicodedata

UNITS = {
    "cero": 0, "un": 1, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4,
    "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9,
}
TEENS_AND_TWENTIES = {
    "diez": 10, "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15,
    "dieciseis": 16, "diecisiete": 17, "dieciocho": 18, "diecinueve": 19, "veinte": 20,
    "veintiun": 21, "veintiuno": 21, "veintiuna": 21, "veintidos": 22, "veintitres": 23,
    "veinticuatro": 24, "veinticinco": 25, "veintiseis": 26, "veintisiete": 27,
    "veintiocho": 28, "veintinueve": 29,
}
TENS = {
    "treinta": 30, "cuarenta": 40, "cincuenta": 50, "sesenta": 60,
    "setenta": 70, "ochenta": 80, "noventa": 90,
}
HUNDREDS = {
    "cien": 100, "ciento": 100, "doscientos": 200, "doscientas": 200, "trescientos": 300,
    "trescientas": 300, "cuatrocientos": 400, "cuatrocientas": 400, "quinientos": 500,
    "quinientas": 500, "seiscientos": 600, "seiscientas": 600, "setecientos": 700,
    "setecientas": 700, "ochocientos": 800, "ochocientas": 800, "novecientos": 900,
    "novecientas": 900,
}
NUMBER_WORDS = {**UNITS, **TEENS_AND_TWENTIES, **TENS, **HUNDREDS}

THOUSAND_WORDS = {"mil", "luca", "lucas"}  # «luca» = mil pesos
MILLION_WORDS = {"millon", "millones", "palo", "palos"}  # «palo» = un millón
HALF_WORDS = {"medio", "media"}  # solo cuenta antes de palo/millón: «medio palo»
CURRENCY_WORDS = {"peso", "pesos"}
# «un»/«una» solo siguen un número si después viene mil o millón («doscientos un mil»).
ARTICLE_WORDS = {"un", "una"}

# Por debajo de esto no es un monto: suele ser un artículo o una cantidad («un tinto», «dos empanadas»).
MIN_AMOUNT_VALUE = 100

_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)*|[a-z]+")
_THOUSANDS_RE = re.compile(r"^\d{1,3}(?:[.,]\d{3})+$")  # 5.000 / 1,500,000
_DECIMAL_RE = re.compile(r"^\d+[.,]\d+$")  # 1,5 (millones)


def _normalize(text: str) -> str:
    """Minúsculas y sin tildes: «Millón» -> «millon»."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _digits_value(token: str) -> float:
    """«5.000» -> 5000; «1,5» -> 1.5; «20000» -> 20000."""
    if _THOUSANDS_RE.match(token):
        return float(re.sub(r"[.,]", "", token))
    if _DECIMAL_RE.match(token):
        return float(token.replace(",", "."))
    return float(token)


class _Span:
    """Acumula un número que se está leyendo palabra por palabra."""

    def __init__(self) -> None:
        self.total = 0.0  # parte ya cerrada por «mil» o «millón»
        self.current = 0.0  # parte en construcción
        self.active = False
        self.last_word = ""

    def value(self) -> int:
        return round(self.total + self.current)


def parse_amounts(text: str) -> list[int]:
    """Devuelve los montos (enteros, COP) que aparecen en el texto, en orden."""
    tokens = _TOKEN_RE.findall(_normalize(text))
    amounts: list[int] = []
    span = _Span()

    def close_span() -> None:
        nonlocal span
        if span.active and span.value() >= MIN_AMOUNT_VALUE:
            amounts.append(span.value())
        span = _Span()

    for index, token in enumerate(tokens):
        next_token = tokens[index + 1] if index + 1 < len(tokens) else ""

        if token[0].isdigit():
            if span.active:  # dos cifras seguidas son dos montos distintos
                close_span()
            span.current = _digits_value(token)
            span.active = True
        elif token in NUMBER_WORDS:
            if span.active and span.last_word in UNITS and token in UNITS:
                close_span()  # «uno dos» no forma un número
            elif span.active and token in ARTICLE_WORDS and next_token not in THOUSAND_WORDS | MILLION_WORDS:
                close_span()  # «dos mil quinientos, un tinto»: ese «un» es un artículo, no parte del número
            span.current += NUMBER_WORDS[token]
            span.active = True
        elif token == "y" and span.active and span.last_word in TENS and next_token in UNITS:
            pass  # «treinta y cinco»: la «y» es parte del número
        elif token in HALF_WORDS and next_token in MILLION_WORDS:
            if span.active:
                close_span()
            span.current = 0.5
            span.active = True
        elif token in THOUSAND_WORDS:
            if token in {"luca", "lucas"} and not span.active:
                span = _Span()  # «unas lucas» sin número: no sabemos cuánto
                continue
            span.total += (span.current or 1) * 1000
            span.current = 0
            span.active = True
            if token in {"luca", "lucas"}:
                close_span()  # «cinco lucas» se cierra ahí
                continue
        elif token in MILLION_WORDS:
            if token in {"palo", "palos"} and not span.active:
                span = _Span()
                continue
            span.total = (span.total + span.current or 1) * 1_000_000
            span.current = 0
            span.active = True
            if token in {"palo", "palos"}:
                close_span()
                continue
        elif token in CURRENCY_WORDS:
            close_span()
            continue
        else:
            close_span()
            continue
        span.last_word = token

    close_span()
    return amounts


def parse_total_amount(text: str) -> int | None:
    """Suma de todos los montos del texto, o None si no hay ninguno."""
    amounts = parse_amounts(text)
    return sum(amounts) if amounts else None
