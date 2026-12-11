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


def test_one_expense_saved_shows_weekly_total() -> None:
    assert messages.expenses_saved([(5000, "Comida y antojos")], 32000) == (
        "Anoté $5.000 en Comida y antojos. Llevas $32.000 esta semana.")


def test_several_expenses_saved_lists_each_one() -> None:
    reply = messages.expenses_saved([(3700, "Transporte"), (2500, "Comida y antojos")], 6200)
    assert reply == "Anoté 2 gastos:\n• $3.700 en Transporte\n• $2.500 en Comida y antojos\nLlevas $6.200 esta semana."


def test_week_summary_by_category() -> None:
    reply = messages.week_summary([("Transporte", 6700), ("Comida y antojos", 2500)])
    assert reply == "Esta semana llevas $9.200:\n• Transporte: $6.700\n• Comida y antojos: $2.500"


def test_week_summary_empty() -> None:
    assert messages.week_summary([]) == messages.WEEK_EMPTY


def test_corrected_and_ambiguous_texts() -> None:
    assert messages.corrected([(4000, "Comida y antojos")], 7000) == (
        "Listo, lo corregí: $4.000 en Comida y antojos. Llevas $7.000 esta semana.")
    ambiguous = messages.correction_ambiguous([(3700, "Transporte"), (2500, "Comida y antojos")])
    assert "($3.700 en Transporte y $2.500 en Comida y antojos)" in ambiguous
    assert "lo de Transporte" in ambiguous


@pytest.mark.parametrize("text", [
    messages.PRIVACY_NOTICE, messages.DELETE_CONFIRM, messages.CONSENT_THANKS, messages.HELP,
])
def test_bot_texts_avoid_financial_jargon(text: str) -> None:
    for word in ("presupuesto", "flujo de caja", "egreso", "acumulado", "liquidez", "transacción"):
        assert word not in text.lower()


def test_privacy_notice_asks_for_written_answer_and_mentions_law() -> None:
    assert "Ley 1581 de 2012" in messages.PRIVACY_NOTICE
    assert "SÍ o NO" in messages.PRIVACY_NOTICE


def test_several_expenses_with_wrong_total_asks_for_total() -> None:
    decision = RouterDecision("confirmar_monto", extraction(gasto(), gasto()), candidatos=(8900, 6200))
    assert "¿en total fueron $8.900 o $6.200?" in messages.reply_for_decision(decision)


def test_missing_amount_of_one_expense_names_it() -> None:
    decision = RouterDecision("pedir_monto", extraction(), pendiente="empanada")
    assert "«empanada»" in messages.reply_for_decision(decision)


def test_confirm_one_amount() -> None:
    decision = RouterDecision("confirmar_monto", extraction(), monto_cop=5000, candidatos=(5000,))
    assert "¿fueron $5.000?" in messages.reply_for_decision(decision)


def test_confirm_several_amounts() -> None:
    decision = RouterDecision("confirmar_monto", extraction(), candidatos=(4000, 3000))
    assert "¿fueron $4.000 o $3.000?" in messages.reply_for_decision(decision)


def test_ask_category_shows_amount() -> None:
    decision = RouterDecision("pedir_categoria", extraction(gasto(8000, None)), monto_cop=8000)
    assert "$8.000" in messages.reply_for_decision(decision)


@pytest.mark.parametrize("action, expected", [
    ("pedir_monto", messages.ASK_AMOUNT),
    ("demasiados_gastos", messages.TOO_MANY_EXPENSES),
    ("ayuda", messages.HELP),
    ("otro", messages.OFF_TOPIC),
    ("no_entendido", messages.NOT_UNDERSTOOD),
])
def test_simple_replies(action: str, expected: str) -> None:
    assert messages.reply_for_decision(RouterDecision(action)) == expected


def test_incomplete_decision_falls_back_to_not_understood() -> None:
    # pedir_categoria sin monto no debería pasar, pero si pasa, el bot no inventa datos.
    assert messages.reply_for_decision(RouterDecision("pedir_categoria")) == messages.NOT_UNDERSTOOD
