"""Funciones puras de la evaluación (sin red): normalización para WER, emparejamiento de gastos,
F1 macro e intervalos de confianza. Las usa eval/run_eval.py y se prueban en tests/test_eval_metrics.py.
"""

import math
import random
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from typing import TypeVar

import jiwer

NO_CATEGORY = "(sin categoría)"  # el sistema encontró el gasto pero no le puso categoría
NO_MATCH = "(sin pareja)"  # el sistema no devolvió ningún gasto con ese monto
NO_INTENT = "(sin respuesta)"  # el LLM falló o su salida no validó

T = TypeVar("T")

# ---------------------------------------------------------------------------
# Números a palabras (para escribir todos los números de una sola forma en el WER)
# ---------------------------------------------------------------------------

_BELOW_30 = (
    "cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince "
    "dieciséis diecisiete dieciocho diecinueve veinte veintiuno veintidós veintitrés veinticuatro "
    "veinticinco veintiséis veintisiete veintiocho veintinueve"
).split()
_TENS = {3: "treinta", 4: "cuarenta", 5: "cincuenta", 6: "sesenta", 7: "setenta", 8: "ochenta", 9: "noventa"}
_HUNDREDS = {1: "ciento", 2: "doscientos", 3: "trescientos", 4: "cuatrocientos", 5: "quinientos",
             6: "seiscientos", 7: "setecientos", 8: "ochocientos", 9: "novecientos"}


def _below_thousand(n: int) -> str:
    if n < 30:
        return _BELOW_30[n]
    if n < 100:
        tens, unit = divmod(n, 10)
        return _TENS[tens] + ("" if unit == 0 else f" y {_BELOW_30[unit]}")
    if n == 100:
        return "cien"
    hundreds, rest = divmod(n, 100)
    return _HUNDREDS[hundreds] + ("" if rest == 0 else f" {_below_thousand(rest)}")


def _apocope(words: str) -> str:
    """Antes de «mil» o «millones», «uno» se acorta: «veintiún mil», «treinta y un mil»."""
    if words.endswith("veintiuno"):
        return words[: -len("veintiuno")] + "veintiún"
    if words.endswith("uno"):
        return words[:-3] + "un"
    return words


def number_to_words(n: int) -> str:
    """2600 -> «dos mil seiscientos»; 1000000 -> «un millón»."""
    if n < 0:
        raise ValueError("Solo se admiten enteros no negativos")
    if n < 1000:
        return _below_thousand(n)
    if n < 1_000_000:
        thousands, rest = divmod(n, 1000)
        head = "mil" if thousands == 1 else f"{_apocope(_below_thousand(thousands))} mil"
        return head if rest == 0 else f"{head} {_below_thousand(rest)}"
    millions, rest = divmod(n, 1_000_000)
    head = "un millón" if millions == 1 else f"{_apocope(number_to_words(millions))} millones"
    return head if rest == 0 else f"{head} {number_to_words(rest)}"


# ---------------------------------------------------------------------------
# Normalización y WER
# ---------------------------------------------------------------------------

# «2.600», «1,000,000» o «2600». Una coma decimal («1,5») queda como dos números sueltos.
_NUMBER_RE = re.compile(r"\d{1,3}(?:[.,]\d{3})+(?!\d)|\d+")
_NOT_LETTER_RE = re.compile(r"[^a-zñ ]+")
_SPACES_RE = re.compile(r"\s+")


def _strip_accents(text: str) -> str:
    """Quita tildes pero conserva la ñ («Pagué» -> «pague», «ñame» -> «ñame»)."""
    out: list[str] = []
    for ch in unicodedata.normalize("NFD", text):
        if unicodedata.category(ch) == "Mn":
            if ch == "̃" and out and out[-1] == "n":
                out[-1] = "ñ"
            continue
        out.append(ch)
    return "".join(out)


def normalize_for_wer(text: str) -> str:
    """Minúsculas, números en palabras, sin tildes y sin puntuación.

    «Pagué $2.600 del pasaje.» y «pague dos mil seiscientos del pasaje» quedan iguales.
    """
    lowered = (text or "").lower()
    spelled = _NUMBER_RE.sub(lambda m: f" {number_to_words(int(re.sub(r'[.,]', '', m.group())))} ", lowered)
    plain = _NOT_LETTER_RE.sub(" ", _strip_accents(spelled))
    return _SPACES_RE.sub(" ", plain).strip()


def corpus_wer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """WER de todo el conjunto (errores de palabra / palabras de referencia), ya normalizado."""
    refs = [normalize_for_wer(r) for r in references]
    hyps = [normalize_for_wer(h) for h in hypotheses]
    pairs = [(r, h) for r, h in zip(refs, hyps) if r]  # una referencia vacía no se puede medir
    if not pairs:
        return math.nan
    return float(jiwer.wer([r for r, _ in pairs], [h for _, h in pairs]))


# ---------------------------------------------------------------------------
# Comparación de montos y categorías
# ---------------------------------------------------------------------------


def amounts_match(expected: Sequence[int], predicted: Sequence[int | None]) -> bool:
    """Acierta solo si salen exactamente los mismos montos (sin importar el orden)."""
    return Counter(expected) == Counter(predicted)


def pair_categories(
    expected: Sequence[tuple[int, str]], predicted: Sequence[tuple[int | None, str | None]]
) -> list[tuple[str, str]]:
    """Empareja cada gasto esperado con un gasto predicho del mismo monto.

    Devuelve (categoría esperada, categoría predicha). Si no hay gasto con ese monto, la
    predicha es NO_MATCH; si lo hay pero sin categoría, NO_CATEGORY.
    """
    used: set[int] = set()
    pairs: list[tuple[str, str]] = []
    for monto, categoria in expected:
        index = next((i for i, (m, _) in enumerate(predicted) if i not in used and m == monto), None)
        if index is None:
            pairs.append((categoria, NO_MATCH))
            continue
        used.add(index)
        pairs.append((categoria, predicted[index][1] or NO_CATEGORY))
    return pairs


def macro_f1(pairs: Sequence[tuple[str, str]]) -> float:
    """F1 macro sobre las categorías que aparecen en lo esperado. Un gasto sin pareja cuenta como error.

    Da lo mismo que sklearn.metrics.f1_score(average="macro", labels=<categorías esperadas>,
    zero_division=0), pero es mucho más rápido, y eso importa porque el intervalo bootstrap lo recalcula 2.000 veces.
    """
    if not pairs:
        return math.nan
    labels = {t for t, _ in pairs}
    scores = []
    for label in labels:
        tp = sum(1 for t, p in pairs if t == label and p == label)
        fp = sum(1 for t, p in pairs if t != label and p == label)
        fn = sum(1 for t, p in pairs if t == label and p != label)
        scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(scores) / len(scores)


# ---------------------------------------------------------------------------
# Intervalos de confianza del 95 %
# ---------------------------------------------------------------------------

Z_95 = 1.959964


def wilson_interval(successes: int, total: int) -> tuple[float, float]:
    """Intervalo de Wilson para una proporción. Funciona bien con muestras pequeñas y con 0 % o 100 %."""
    if total == 0:
        return math.nan, math.nan
    p = successes / total
    denominator = 1 + Z_95**2 / total
    center = (p + Z_95**2 / (2 * total)) / denominator
    margin = Z_95 * math.sqrt(p * (1 - p) / total + Z_95**2 / (4 * total**2)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def bootstrap_interval(
    units: Sequence[T], statistic: Callable[[Sequence[T]], float], n_resamples: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """Intervalo bootstrap (percentiles 2,5 y 97,5): remuestrea audios con reemplazo y recalcula."""
    if not units:
        return math.nan, math.nan
    rng = random.Random(seed)
    values = []
    for _ in range(n_resamples):
        sample = [units[rng.randrange(len(units))] for _ in units]
        value = statistic(sample)
        if not math.isnan(value):
            values.append(value)
    if not values:
        return math.nan, math.nan
    values.sort()
    return _percentile(values, 2.5), _percentile(values, 97.5)


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Percentil con interpolación lineal (igual que numpy por defecto)."""
    position = (len(sorted_values) - 1) * q / 100
    low = math.floor(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def percentile(values: Sequence[float], q: float) -> float:
    """Percentil q (0–100) de una lista sin ordenar."""
    return _percentile(sorted(values), q) if values else math.nan
