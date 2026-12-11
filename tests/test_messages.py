"""Pruebas de app/messages.py: de la decisión del router al texto que ve el usuario."""

import pytest

from app import messages
from app.intent_router import RouterDecision
from app.nlp import Expense, Extraction


def gasto(monto: int | None = 5000, categoria: str | None = "Comida y antojos") -> Expense:
    return Expense(monto_cop=monto, categoria=categoria, descripcion="dato ficticio")


def extraction(*gastos: Expense, intent: str = "registrar_gasto") -> Extraction:
    return Extraction(intent=intent, gastos=list(gastos) or [gasto()])


@pytest.mark.parametrize("amount, expected", [
    (100, "$100"), (1500, "$1.500"), (5000, "$5.000"), (500000, "$500.000"), (1000000, "$1.000.000"),
])
def test_format_cop(amount: int, expected: str) -> None:
    assert messages.format_cop(amount) == expected


def test_expense_reply_shows_amount_and_category() -> None:
    reply = messages.reply_for_decision(RouterDecision("guardar_gasto", extraction(), (gasto(),), 5000))
    assert reply.startswith("Entendí: $5.000 en Comida y antojos.")
    assert messages.TEST_MODE_NOTE in reply


def test_several_expenses_reply_lists_each_one_and_total() -> None:
    gastos = (gasto(3700, "Transporte"), gasto(2500, "Comida y antojos"))
    reply = messages.reply_for_decision(RouterDecision("guardar_gasto", extraction(*gastos), gastos, 6200))
    assert reply.startswith("Entendí 2 gastos:\n• $3.700 en Transporte\n• $2.500 en Comida y antojos\nTotal: $6.200.")


def test_several_expenses_with_wrong_total_asks_for_total() -> None:
    decision = RouterDecision("confirmar_monto", extraction(gasto(), gasto()), candidatos=(8900, 6200))
    assert "¿en total fueron $8.900 o $6.200?" in messages.reply_for_decision(decision)


def test_missing_amount_of_one_expense_names_it() -> None:
    decision = RouterDecision("pedir_monto", extraction(), pendiente="empanada")
    assert "«empanada»" in messages.reply_for_decision(decision)


def test_confirm_one_amount() -> None:
    decision = RouterDecision("confirmar_monto", extraction(), monto_cop=5000, candidatos=(5000,))
    assert messages.reply_for_decision(decision) == "¿Fueron $5.000? Escríbeme el monto para estar seguro."


def test_confirm_several_amounts() -> None:
    decision = RouterDecision("confirmar_monto", extraction(), candidatos=(4000, 3000))
    assert "¿fueron $4.000 o $3.000?" in messages.reply_for_decision(decision)


def test_ask_category_shows_amount() -> None:
    decision = RouterDecision("pedir_categoria", extraction(gasto(8000, None)), monto_cop=8000)
    assert "$8.000" in messages.reply_for_decision(decision)


def test_correction_shows_new_amount() -> None:
    gastos = (gasto(4000, None),)
    decision = RouterDecision("corregir", extraction(*gastos, intent="corregir"), gastos, 4000)
    assert "lo corriges a $4.000." in messages.reply_for_decision(decision)


def test_correction_of_several_amounts() -> None:
    gastos = (gasto(4000, None), gasto(3000, None))
    decision = RouterDecision("corregir", extraction(*gastos, intent="corregir"), gastos)
    assert "lo corriges a $4.000 y $3.000." in messages.reply_for_decision(decision)


@pytest.mark.parametrize("action, expected", [
    ("pedir_monto", messages.ASK_AMOUNT),
    ("demasiados_gastos", messages.TOO_MANY_EXPENSES),
    ("consultar_acumulado", messages.WEEKLY_TOTAL_SOON),
    ("confirmar_borrado", messages.DELETE_SOON),
    ("ayuda", messages.HELP),
    ("otro", messages.OFF_TOPIC),
    ("no_entendido", messages.NOT_UNDERSTOOD),
])
def test_simple_replies(action: str, expected: str) -> None:
    assert messages.reply_for_decision(RouterDecision(action)) == expected


def test_incomplete_decision_falls_back_to_not_understood() -> None:
    # guardar_gasto sin monto no debería pasar, pero si pasa, el bot no inventa datos.
    assert messages.reply_for_decision(RouterDecision("guardar_gasto")) == messages.NOT_UNDERSTOOD
