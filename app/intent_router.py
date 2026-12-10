"""Intent Router: sanitiza el texto, consulta al LLM y al parser, y decide la acción.

La salida del LLM nunca ejecuta nada por sí misma: este módulo solo devuelve una decisión
(RouterDecision) que Python valida. Las acciones sensibles (borrar datos) siempre piden confirmación.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Literal

import httpx

from app.amount_parser import parse_amounts
from app.config import Settings
from app.nlp import Extraction, extract

MAX_INPUT_CHARS = 500
MIN_AMOUNT_COP = 100
MAX_AMOUNT_COP = 5_000_000

Action = Literal[
    "guardar_gasto",  # todo cuadra: se puede guardar
    "confirmar_monto",  # LLM y parser no coinciden, o el monto está fuera de rango
    "pedir_monto",  # es un gasto pero nadie encontró monto
    "pedir_categoria",  # hay monto pero la categoría es dudosa
    "consultar_acumulado",
    "corregir",
    "confirmar_borrado",  # borrar datos SIEMPRE requiere confirmación explícita
    "ayuda",
    "otro",
    "no_entendido",  # texto vacío o el LLM falló / devolvió algo inválido
]

# Caracteres que pueden "romper" los delimitadores del prompt: < y > repetidos.
_DELIMITER_RE = re.compile(r"<{2,}|>{2,}")
_SPACES_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class RouterDecision:
    action: Action
    extraction: Extraction | None = field(default=None, repr=False)
    monto_cop: int | None = None  # monto propuesto para guardar o confirmar
    candidatos: tuple[int, ...] = ()  # montos en conflicto, para preguntar al usuario
    motivo: str = ""  # explicación interna (sin texto del usuario), útil para logs y evaluación
    t_llm: float = 0.0


def sanitize(text: str) -> str:
    """Limpia el texto antes de mandarlo al LLM.

    - Normaliza Unicode (NFKC): convierte letras "disfrazadas" (p. ej. de ancho completo) a normales.
    - Elimina caracteres de control e invisibles (saltos raros, caracteres de ancho cero).
    - Quita secuencias como <<< o >>> para que nadie imite nuestros delimitadores.
    - Recorta a 500 caracteres.
    """
    normalized = unicodedata.normalize("NFKC", text or "")
    visible = "".join(
        " " if ch in "\n\r\t" else ch
        for ch in normalized
        if ch in "\n\r\t" or unicodedata.category(ch)[0] != "C"
    )
    without_delimiters = _DELIMITER_RE.sub(" ", visible)
    return _SPACES_RE.sub(" ", without_delimiters).strip()[:MAX_INPUT_CHARS].strip()


def decide(extraction: Extraction | None, parser_amounts: list[int], t_llm: float = 0.0) -> RouterDecision:
    """Reglas de decisión (función pura, sin red). Aquí se aplica la doble verificación de montos."""
    if extraction is None:
        return RouterDecision("no_entendido", motivo="el LLM falló o su salida no validó", t_llm=t_llm)

    simple_actions: dict[str, Action] = {
        "consultar_acumulado": "consultar_acumulado",
        "borrar_datos": "confirmar_borrado",
        "ayuda": "ayuda",
        "otro": "otro",
    }
    if extraction.intent in simple_actions:
        return RouterDecision(simple_actions[extraction.intent], extraction, t_llm=t_llm)

    # registrar_gasto o corregir: hay que verificar el monto.
    is_correction = extraction.intent == "corregir"
    amount_check = check_amount(extraction.monto_cop, parser_amounts, is_correction)
    if amount_check is not None:
        action, monto, candidatos, motivo = amount_check
        return RouterDecision(action, extraction, monto, candidatos, motivo, t_llm)

    monto = extraction.monto_cop
    if is_correction:
        return RouterDecision("corregir", extraction, monto, motivo="corrección con monto verificado", t_llm=t_llm)
    if extraction.categoria is None:
        return RouterDecision("pedir_categoria", extraction, monto, motivo="categoría dudosa", t_llm=t_llm)
    return RouterDecision("guardar_gasto", extraction, monto, motivo="LLM y parser coinciden", t_llm=t_llm)


def check_amount(
    llm_amount: int | None, parser_amounts: list[int], is_correction: bool = False
) -> tuple[Action, int | None, tuple[int, ...], str] | None:
    """Doble verificación. Devuelve None si el monto es confiable; si no, la acción a tomar.

    En un gasto, el monto del LLM debe ser igual a la suma de los montos del parser
    («un tinto de mil y una empanada de dos mil» = 3.000). En una corrección
    («eran cuatro lucas, no tres lucas») basta con que sea uno de los montos encontrados.
    """
    parser_total = sum(parser_amounts) if parser_amounts else None

    if llm_amount is None and parser_total is None:
        return "pedir_monto", None, (), "ni el LLM ni el parser encontraron monto"
    if llm_amount is None:
        return "confirmar_monto", parser_total, (parser_total,), "solo el parser encontró monto"
    if parser_total is None:
        return "confirmar_monto", llm_amount, (llm_amount,), "solo el LLM encontró monto"
    agrees = llm_amount in parser_amounts if is_correction else llm_amount == parser_total
    if not agrees:
        others = tuple(parser_amounts) if is_correction else (parser_total,)
        candidatos = tuple(dict.fromkeys((llm_amount, *others)))  # sin repetidos, en orden
        return "confirmar_monto", None, candidatos, "el LLM y el parser no coinciden"
    if not MIN_AMOUNT_COP <= llm_amount <= MAX_AMOUNT_COP:
        return "confirmar_monto", llm_amount, (llm_amount,), "monto fuera del rango 100 a 5.000.000"
    return None


async def route(text: str, settings: Settings, client: httpx.AsyncClient | None = None) -> RouterDecision:
    """Texto del usuario (transcrito o escrito) -> decisión. Nunca lanza excepciones por el LLM."""
    clean = sanitize(text)
    if not clean:
        return RouterDecision("no_entendido", motivo="texto vacío tras sanitizar")
    result = await extract(clean, settings, client)
    return decide(result.extraction, parse_amounts(clean), result.t_llm)
