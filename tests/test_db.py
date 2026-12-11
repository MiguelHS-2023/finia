"""Pruebas de app/db.py con una base SQLite en memoria (datos ficticios)."""

from datetime import datetime, timedelta, timezone

import pytest
from sqlmodel import Session, select

from app import db
from app.nlp import Expense as ExtractedExpense

BOGOTA = db.BOGOTA


def gasto(monto: int | None, categoria: str | None, descripcion: str = "dato ficticio") -> ExtractedExpense:
    return ExtractedExpense(monto_cop=monto, categoria=categoria, descripcion=descripcion)


def bogota(year: int, month: int, day: int, hour: int = 12, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=BOGOTA)


@pytest.fixture
def engine():
    return db.create_db_engine("sqlite://")


@pytest.fixture
def session(engine):
    with Session(engine) as s:
        yield s


@pytest.fixture
def user(session):
    return db.give_consent(session, db.create_user_with_notice(session, "a" * 64))


# --- Idempotencia ---

def test_message_is_processed_only_once(engine) -> None:
    assert db.mark_message_processed(engine, "m" * 64) is True
    assert db.mark_message_processed(engine, "m" * 64) is False
    assert db.mark_message_processed(engine, "n" * 64) is True


# --- Usuarios y consentimiento ---

def test_new_user_has_notice_but_no_consent(session) -> None:
    created = db.create_user_with_notice(session, "b" * 64)
    assert created.notice_sent_at is not None
    assert created.consent_at is None
    assert db.get_user(session, "b" * 64).id == created.id
    assert db.get_user(session, "c" * 64) is None


def test_consent_is_saved_with_date(user) -> None:
    assert user.consent_at is not None


def test_pending_action_expires(session, user) -> None:
    db.set_pending(session, user, "borrar_datos")
    assert db.get_pending(user) == "borrar_datos"
    assert db.get_pending(user, db.utcnow() + timedelta(minutes=11)) is None
    db.clear_pending(session, user)
    assert db.get_pending(user) is None


def test_delete_user_data_removes_only_that_user(session, user) -> None:
    other = db.give_consent(session, db.create_user_with_notice(session, "d" * 64))
    db.add_expenses(session, user, "m1", [gasto(5000, "Comida y antojos"), gasto(2000, "Transporte")])
    db.add_expenses(session, other, "m2", [gasto(9000, "Ocio")])

    assert db.delete_user_data(session, user) == 2
    assert db.get_user(session, "a" * 64) is None
    remaining = session.exec(select(db.Expense)).all()
    assert [(e.monto_cop, e.user_id) for e in remaining] == [(9000, other.id)]


# --- Registro de gastos ---

def test_add_expenses_saves_each_expense(session, user) -> None:
    rows = db.add_expenses(session, user, "m1", [gasto(3700, "Transporte"), gasto(2500, "Comida y antojos")])
    assert [(r.monto_cop, r.categoria) for r in rows] == [(3700, "Transporte"), (2500, "Comida y antojos")]
    assert all(r.msg_hash == "m1" and r.user_id == user.id for r in rows)


def test_add_expenses_is_idempotent_by_message(session, user) -> None:
    db.add_expenses(session, user, "m1", [gasto(5000, "Comida y antojos")])
    again = db.add_expenses(session, user, "m1", [gasto(5000, "Comida y antojos")])
    assert len(again) == 1
    assert len(session.exec(select(db.Expense)).all()) == 1


def test_add_expenses_skips_incomplete_expenses(session, user) -> None:
    rows = db.add_expenses(session, user, "m1", [gasto(None, "Transporte"), gasto(2000, None)])
    assert rows == []


# --- Semana de lunes a domingo en hora de Bogotá ---

def test_week_bounds_monday_to_monday_in_bogota() -> None:
    start, end = db.week_bounds_utc(bogota(2026, 12, 10))  # jueves
    # Lunes 7 de diciembre 00:00 en Bogotá = 05:00 UTC (Colombia es UTC-5, sin horario de verano).
    assert start == datetime(2026, 12, 7, 5, 0, tzinfo=timezone.utc)
    assert end == datetime(2026, 12, 14, 5, 0, tzinfo=timezone.utc)


def test_sunday_night_in_bogota_belongs_to_same_week() -> None:
    # Domingo 13 a las 23:30 en Bogotá ya es lunes 14 en UTC, pero sigue siendo la misma semana.
    start, _ = db.week_bounds_utc(bogota(2026, 12, 13, 23, 30))
    assert start == datetime(2026, 12, 7, 5, 0, tzinfo=timezone.utc)


def test_weekly_totals_by_category(session, user) -> None:
    now = bogota(2026, 12, 10)
    db.add_expenses(session, user, "m1", [gasto(5000, "Comida y antojos"), gasto(3700, "Transporte")],
                    now=bogota(2026, 12, 7, 0, 5))  # lunes temprano: cuenta
    db.add_expenses(session, user, "m2", [gasto(2500, "Comida y antojos")], now=now)
    db.add_expenses(session, user, "m3", [gasto(99000, "Ocio")],
                    now=bogota(2026, 12, 6, 23, 59))  # domingo anterior: no cuenta

    assert db.weekly_totals(session, user, now) == [("Comida y antojos", 7500), ("Transporte", 3700)]
    assert db.weekly_total(session, user, now) == 11200


def test_weekly_totals_only_for_that_user(session, user) -> None:
    other = db.give_consent(session, db.create_user_with_notice(session, "d" * 64))
    db.add_expenses(session, other, "m1", [gasto(9000, "Ocio")])
    assert db.weekly_totals(session, user) == []


# --- Corrección del último gasto ---

def test_correct_single_last_expense(session, user) -> None:
    db.add_expenses(session, user, "m1", [gasto(1000, "Transporte")], now=db.utcnow() - timedelta(minutes=5))
    db.add_expenses(session, user, "m2", [gasto(3000, "Comida y antojos")])
    result = db.correct_last_expenses(session, user, [gasto(4000, None)])
    assert result.status == "corregido"
    assert [(e.monto_cop, e.categoria) for e in result.expenses] == [(4000, "Comida y antojos")]
    assert result.expenses[0].updated_at is not None


def test_correct_one_of_several_by_category(session, user) -> None:
    db.add_expenses(session, user, "m1", [gasto(3700, "Transporte"), gasto(2500, "Comida y antojos")])
    result = db.correct_last_expenses(session, user, [gasto(3800, "Transporte")])
    assert result.status == "corregido"
    amounts = {e.categoria: e.monto_cop for e in db.last_message_expenses(session, user)}
    assert amounts == {"Transporte": 3800, "Comida y antojos": 2500}


def test_ambiguous_correction_changes_nothing(session, user) -> None:
    db.add_expenses(session, user, "m1", [gasto(1000, "Comida y antojos"), gasto(2000, "Comida y antojos")])
    result = db.correct_last_expenses(session, user, [gasto(3000, "Comida y antojos")])
    assert result.status == "ambiguo"
    assert len(result.expenses) == 2
    assert [e.monto_cop for e in db.last_message_expenses(session, user)] == [1000, 2000]


def test_correction_without_category_on_several_is_ambiguous(session, user) -> None:
    db.add_expenses(session, user, "m1", [gasto(3700, "Transporte"), gasto(2500, "Comida y antojos")])
    assert db.correct_last_expenses(session, user, [gasto(4000, None)]).status == "ambiguo"


def test_correction_without_previous_expenses(session, user) -> None:
    assert db.correct_last_expenses(session, user, [gasto(4000, None)]).status == "sin_gastos"
