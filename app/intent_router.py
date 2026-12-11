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
from app.nlp import Expense, Extraction, extract

MAX_INPUT_CHARS = 500
MIN_AMOUNT_COP = 100
MAX_AMOUNT_COP = 5_000_000
MAX_EXPENSES_PER_MESSAGE = 5

Action = Literal[
    "guardar_gasto",  # todo cuadra: se pueden guardar todos los gastos del mensaje
    "confirmar_monto",  # LLM y parser no coinciden, o un monto está fuera de rango
    "pedir_monto",  # es un gasto pero falta el monto (de todo el mensaje o de uno de sus gastos)
    "pedir_categoria",  # hay montos pero la categoría de algún gasto es dudosa
    "demasiados_gastos",  # más de 5 gastos en un mensaje: se pide dividirlo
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
    gastos: tuple[Expense, ...] = field(default=(), repr=False)  # gastos verificados (guardar o corregir)
    monto_cop: int | None = None  # total a guardar, o el monto sobre el que se pregunta
    candidatos: tuple[int, ...] = ()  # montos en conflicto, para preguntar al usuario
    pendiente: str = field(default="", repr=False)  # descripción del gasto dudoso (viene del LLM: no va a logs)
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
    if len(extraction.gastos) > MAX_EXPENSES_PER_MESSAGE:
        return RouterDecision("demasiados_gastos", extraction, motivo="más de 5 gastos", t_llm=t_llm)
    if extraction.intent == "corregir":
        return _decide_correction(extraction, parser_amounts, t_llm)
    return _decide_expenses(extraction, parser_amounts, t_llm)


def _decide_expenses(extraction: Extraction, parser_amounts: list[int], t_llm: float) -> RouterDecision:
    """registrar_gasto: todo o nada. Si algún gasto tiene una duda, no se guarda ninguno y se pregunta."""
    gastos = tuple(extraction.gastos)
    missing = [g for g in gastos if g.monto_cop is None]
    if len(gastos) > 1 and missing:
        return RouterDecision("pedir_monto", extraction, pendiente=missing[0].descripcion,
                              motivo="un gasto de la lista no tiene monto", t_llm=t_llm)

    llm_total = sum(g.monto_cop or 0 for g in gastos) if gastos and not missing else None
    amount_check = check_amount(llm_total, parser_amounts)
    if amount_check is not None:
        action, monto, candidatos, motivo = amount_check
        return RouterDecision(action, extraction, monto_cop=monto, candidatos=candidatos, motivo=motivo, t_llm=t_llm)

    out_of_range = _first_out_of_range(g.monto_cop for g in gastos)
    if out_of_range is not None:
        return RouterDecision("confirmar_monto", extraction, monto_cop=out_of_range, candidatos=(out_of_range,),
                              motivo="monto fuera del rango 100 a 5.000.000", t_llm=t_llm)

    doubtful = [g for g in gastos if g.categoria is None]
    if doubtful:
        return RouterDecision("pedir_categoria", extraction, monto_cop=doubtful[0].monto_cop,
                              pendiente=doubtful[0].descripcion, motivo="categoría dudosa", t_llm=t_llm)
    return RouterDecision("guardar_gasto", extraction, gastos, llm_total,
                          motivo="LLM y parser coinciden", t_llm=t_llm)


def _decide_correction(extraction: Extraction, parser_amounts: list[int], t_llm: float) -> RouterDecision:
    """corregir: cada monto corregido debe ser uno de los que encontró el parser
    («eran cuatro lucas, no tres lucas»: el parser ve 4.000 y 3.000; el LLM debe elegir uno de ellos)."""
    gastos = tuple(extraction.gastos)
    amounts = [g.monto_cop for g in gastos]
    candidatos = tuple(dict.fromkeys(parser_amounts))  # sin repetidos, en orden
    if not amounts or None in amounts:
        if not parser_amounts:
            return RouterDecision("pedir_monto", extraction, motivo="corrección sin monto", t_llm=t_llm)
        monto = candidatos[0] if len(candidatos) == 1 else None
        return RouterDecision("confirmar_monto", extraction, monto_cop=monto, candidatos=candidatos,
                              motivo="solo el parser encontró monto", t_llm=t_llm)
    if not parser_amounts:
        return RouterDecision("confirmar_monto", extraction, candidatos=tuple(dict.fromkeys(amounts)),
                              motivo="solo el LLM encontró monto", t_llm=t_llm)
    if any(m not in parser_amounts for m in amounts):
        return RouterDecision("confirmar_monto", extraction, candidatos=tuple(dict.fromkeys((*amounts, *candidatos))),
                              motivo="el LLM y el parser no coinciden", t_llm=t_llm)
    out_of_range = _first_out_of_range(amounts)
    if out_of_range is not None:
        return RouterDecision("confirmar_monto", extraction, monto_cop=out_of_range, candidatos=(out_of_range,),
                              motivo="monto fuera del rango 100 a 5.000.000", t_llm=t_llm)
    monto = amounts[0] if len(amounts) == 1 else None
    return RouterDecision("corregir", extraction, gastos, monto, motivo="corrección con monto verificado", t_llm=t_llm)


def check_amount(
    llm_total: int | None, parser_amounts: list[int]
) -> tuple[Action, int | None, tuple[int, ...], str] | None:
    """Doble verificación por suma. Devuelve None si el total es confiable; si no, la acción a tomar.

    La suma de los montos del LLM debe ser igual a la suma de los montos del parser:
    «un tinto de mil y una empanada de dos mil» -> LLM [1.000, 2.000], parser [1.000, 2.000] -> 3.000 = 3.000.
    """
    parser_total = sum(parser_amounts) if parser_amounts else None
    if llm_total is None and parser_total is None:
        return "pedir_monto", None, (), "ni el LLM ni el parser encontraron monto"
    if llm_total is None:
        return "confirmar_monto", parser_total, (parser_total,), "solo el parser encontró monto"
    if parser_total is None:
        return "confirmar_monto", llm_total, (llm_total,), "solo el LLM encontró monto"
    if llm_total != parser_total:
        return "confirmar_monto", None, (llm_total, parser_total), "el LLM y el parser no coinciden"
    return None


def _first_out_of_range(amounts) -> int | None:
    """Primer monto fuera del rango permitido (100 a 5.000.000 COP), o None si todos están bien."""
    return next((m for m in amounts if m is not None and not MIN_AMOUNT_COP <= m <= MAX_AMOUNT_COP), None)


async def route(text: str, settings: Settings, client: httpx.AsyncClient | None = None) -> RouterDecision:
    """Texto del usuario (transcrito o escrito) -> decisión. Nunca lanza excepciones por el LLM."""
    clean = sanitize(text)
    if not clean:
        return RouterDecision("no_entendido", motivo="texto vacío tras sanitizar")
    result = await extract(clean, settings, client)
    return decide(result.extraction, parse_amounts(clean), result.t_llm)
