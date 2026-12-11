"""Pruebas del parser determinista de montos (app/amount_parser.py)."""

import pytest

from app.amount_parser import parse_amounts, parse_total_amount
from tests.phrases import PHRASES

PHRASES_WITH_AMOUNT = [(text, intent, [m for m, _ in gastos]) for text, intent, gastos in PHRASES if gastos]
PHRASES_WITHOUT_AMOUNT = [text for text, _, gastos in PHRASES if not gastos]


@pytest.mark.parametrize("text, intent, expected", PHRASES_WITH_AMOUNT)
def test_parser_finds_amounts_in_phrases(text: str, intent: str, expected: list[int]) -> None:
    if intent == "corregir":
        assert set(expected) <= set(parse_amounts(text))
    else:
        assert parse_amounts(text) == expected  # un monto por gasto, en el mismo orden
        assert parse_total_amount(text) == sum(expected)


@pytest.mark.parametrize("text", PHRASES_WITHOUT_AMOUNT)
def test_parser_finds_nothing_when_no_amount(text: str) -> None:
    assert parse_amounts(text) == []


@pytest.mark.parametrize("text, expected", [
    # Cifras
    ("$5.000", [5000]),
    ("20000 pesos", [20000]),
    ("5 mil", [5000]),
    ("1,5 millones", [1500000]),
    ("3 lucas", [3000]),
    # Palabras
    ("mil", [1000]),
    ("cien mil", [100000]),
    ("veintidós mil", [22000]),
    ("noventa y nueve mil novecientos", [99900]),
    ("un millón quinientos mil", [1500000]),
    # Jerga aprobada en CLAUDE.md
    ("una luca", [1000]),
    ("veinte lucas", [20000]),
    ("un palo", [1000000]),
    ("dos palos", [2000000]),
    ("medio palo", [500000]),
    # Varios montos en una frase
    ("cinco lucas y dos mil", [5000, 2000]),
    # «un»/«una» después de un número es un artículo, salvo antes de mil o millón
    ("buseta de dos mil cuatrocientos, una empanada de dos mil y una recarga de tres mil", [2400, 2000, 3000]),
    ("pagué dos mil quinientos un tinto de mil", [2500, 1000]),
    ("doscientos un mil", [201000]),
    ("trescientos un millones", [301000000]),
    ("ciento uno", [101]),
])
def test_parser_specific_forms(text: str, expected: list[int]) -> None:
    assert parse_amounts(text) == expected


@pytest.mark.parametrize("text", [
    "un tinto",  # «un» es artículo, no monto
    "dos empanadas",  # cantidad, no monto
    "unas lucas",  # jerga sin número: no sabemos cuánto
    "unos palos",
    "",
])
def test_parser_ignores_non_amounts(text: str) -> None:
    assert parse_amounts(text) == []


def test_quantity_times_price_is_not_multiplied() -> None:
    """Límite conocido: «dos empanadas de mil» da 1.000, no 2.000. El router pedirá confirmación."""
    assert parse_amounts("dos empanadas de mil") == [1000]
