"""Modelos SQLModel y consultas a la base de datos.

- Ninguna tabla guarda el teléfono: el usuario se identifica con su HMAC (ver privacy.py).
- Todas las consultas usan el ORM (consultas parametrizadas), nunca SQL armado con texto.
- Las fechas se manejan en UTC con zona horaria (SQLModel las guarda y las devuelve en UTC);
  la semana se calcula en hora de Colombia (America/Bogota), de lunes 00:00 a domingo 23:59.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal
from zoneinfo import ZoneInfo

from sqlalchemy import Engine, func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.pool import StaticPool
from sqlmodel import Field, Session, SQLModel, col, create_engine, delete, select

from app.nlp import Expense as ExtractedExpense

BOGOTA = ZoneInfo("America/Bogota")
PENDING_TTL = timedelta(minutes=10)  # una confirmación pendiente (p. ej. borrar datos) vence en 10 min
PendingAction = Literal["borrar_datos"]


def utcnow() -> datetime:
    """Hora actual en UTC, con zona horaria."""
    return datetime.now(timezone.utc)


class User(SQLModel, table=True):
    __tablename__ = "users"

    id: int | None = Field(default=None, primary_key=True)
    user_hash: str = Field(index=True, unique=True, max_length=64)  # HMAC del teléfono
    created_at: datetime = Field(default_factory=utcnow)
    notice_sent_at: datetime | None = None  # cuándo se le mostró el aviso de privacidad
    consent_at: datetime | None = None  # cuándo aceptó (None = no ha aceptado)
    pending_action: str | None = None  # confirmación que esperamos del usuario
    pending_at: datetime | None = None


class Expense(SQLModel, table=True):
    __tablename__ = "expenses"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    msg_hash: str = Field(index=True, max_length=64)  # mensaje de WhatsApp del que salió
    monto_cop: int
    categoria: str
    descripcion: str = Field(default="", max_length=80)
    created_at: datetime = Field(default_factory=utcnow, index=True)
    updated_at: datetime | None = None


class ProcessedMessage(SQLModel, table=True):
    """IDs (con HMAC) de los mensajes ya recibidos: si Meta reenvía uno, se ignora (idempotencia)."""

    __tablename__ = "processed_messages"

    msg_hash: str = Field(primary_key=True, max_length=64)
    received_at: datetime = Field(default_factory=utcnow)


# --- Conexión ---

def create_db_engine(database_url: str) -> Engine:
    """Crea la conexión y las tablas que falten. "sqlite://" = base en memoria (para pruebas)."""
    kwargs: dict = {}
    if database_url.startswith("sqlite"):
        # FastAPI usa varios hilos; SQLite por defecto solo permite el hilo que abrió la conexión.
        kwargs["connect_args"] = {"check_same_thread": False}
        if database_url in ("sqlite://", "sqlite:///:memory:"):
            kwargs["poolclass"] = StaticPool  # una sola conexión, o cada sesión vería una base vacía
    engine = create_engine(database_url, **kwargs)
    SQLModel.metadata.create_all(engine)
    return engine


# --- Idempotencia ---

def mark_message_processed(engine: Engine, msg_hash: str) -> bool:
    """Devuelve True si el mensaje es nuevo (y lo anota); False si ya se había recibido."""
    with Session(engine) as session:
        session.add(ProcessedMessage(msg_hash=msg_hash))
        try:
            session.commit()
        except IntegrityError:  # la llave primaria ya existe: mensaje repetido
            session.rollback()
            return False
    return True


# --- Usuarios y consentimiento ---

def get_user(session: Session, user_hash: str) -> User | None:
    return session.exec(select(User).where(User.user_hash == user_hash)).first()


def create_user_with_notice(session: Session, user_hash: str) -> User:
    """Registra que se le mostró el aviso de privacidad. Solo guarda el HMAC y fechas."""
    now = utcnow()
    user = User(user_hash=user_hash, created_at=now, notice_sent_at=now)
    return _save(session, user)


def give_consent(session: Session, user: User) -> User:
    user.consent_at = utcnow()
    return _save(session, user)


def delete_user_data(session: Session, user: User) -> int:
    """Borra todos los gastos del usuario y su registro. Devuelve cuántos gastos se borraron."""
    result = session.exec(delete(Expense).where(col(Expense.user_id) == user.id))
    session.delete(user)
    session.commit()
    return result.rowcount or 0


def set_pending(session: Session, user: User, action: PendingAction) -> User:
    user.pending_action = action
    user.pending_at = utcnow()
    return _save(session, user)


def get_pending(user: User, now: datetime | None = None) -> str | None:
    """Confirmación pendiente, o None si no hay o ya venció."""
    if not user.pending_action or user.pending_at is None:
        return None
    if (now or utcnow()) - user.pending_at > PENDING_TTL:
        return None
    return user.pending_action


def clear_pending(session: Session, user: User) -> User:
    user.pending_action = None
    user.pending_at = None
    return _save(session, user)


# --- Gastos ---

def add_expenses(
    session: Session, user: User, msg_hash: str, gastos: Sequence[ExtractedExpense], now: datetime | None = None
) -> list[Expense]:
    """Guarda los gastos de un mensaje. Si ese mensaje ya se guardó, no duplica: devuelve los existentes."""
    existing = _expenses_of_message(session, user, msg_hash)
    if existing:
        return existing
    created_at = now or utcnow()
    rows = [
        Expense(user_id=user.id, msg_hash=msg_hash, monto_cop=g.monto_cop, categoria=g.categoria,
                descripcion=g.descripcion, created_at=created_at)
        for g in gastos
        if g.monto_cop is not None and g.categoria is not None
    ]
    session.add_all(rows)
    session.commit()
    for row in rows:
        session.refresh(row)
    return rows


def week_bounds_utc(now: datetime | None = None) -> tuple[datetime, datetime]:
    """Inicio (lunes 00:00) y fin (lunes siguiente 00:00) de la semana en Bogotá, convertidos a UTC.

    `now` debe venir con zona horaria; si no se da, se usa la hora actual.
    """
    local = (now or utcnow()).astimezone(BOGOTA)
    monday = (local - timedelta(days=local.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
    next_monday = monday + timedelta(days=7)
    return monday.astimezone(timezone.utc), next_monday.astimezone(timezone.utc)


def weekly_totals(session: Session, user: User, now: datetime | None = None) -> list[tuple[str, int]]:
    """Total de la semana por categoría, de mayor a menor: [("Comida y antojos", 20000), ...]."""
    start, end = week_bounds_utc(now)
    query = (
        select(Expense.categoria, func.sum(Expense.monto_cop))
        .where(Expense.user_id == user.id, Expense.created_at >= start, Expense.created_at < end)
        .group_by(Expense.categoria)
    )
    totals = [(categoria, int(total)) for categoria, total in session.exec(query).all()]
    return sorted(totals, key=lambda item: (-item[1], item[0]))


def weekly_total(session: Session, user: User, now: datetime | None = None) -> int:
    return sum(total for _, total in weekly_totals(session, user, now))


def last_message_expenses(session: Session, user: User) -> list[Expense]:
    """Gastos del último mensaje en que el usuario registró algo (puede ser más de uno)."""
    last = session.exec(
        select(Expense).where(Expense.user_id == user.id)
        .order_by(col(Expense.created_at).desc(), col(Expense.id).desc())
    ).first()
    return _expenses_of_message(session, user, last.msg_hash) if last else []


@dataclass(frozen=True)
class CorrectionResult:
    status: Literal["corregido", "sin_gastos", "ambiguo"]
    expenses: tuple[Expense, ...] = ()  # corregidos, o los candidatos si es ambiguo


def correct_last_expenses(
    session: Session, user: User, corrections: Sequence[ExtractedExpense]
) -> CorrectionResult:
    """Corrige gastos del último mensaje. Todo o nada: si no se sabe cuál corregir, no cambia nada.

    - Si el último mensaje tenía un solo gasto y llega una corrección, se corrige ese.
    - Si tenía varios, cada corrección debe nombrar una categoría que aparezca una sola vez
      («el pasaje fue 3.800» -> el gasto de Transporte). Si no, se pregunta cuál.
    """
    last = last_message_expenses(session, user)
    if not last:
        return CorrectionResult("sin_gastos")
    pairs = _match_corrections(last, corrections)
    if pairs is None:
        return CorrectionResult("ambiguo", tuple(last))
    now = utcnow()
    for expense, correction in pairs:
        if correction.monto_cop is not None:
            expense.monto_cop = correction.monto_cop
        if correction.categoria is not None:
            expense.categoria = correction.categoria
        expense.updated_at = now
        session.add(expense)
    session.commit()
    for expense, _ in pairs:
        session.refresh(expense)
    return CorrectionResult("corregido", tuple(expense for expense, _ in pairs))


def _match_corrections(
    last: list[Expense], corrections: Sequence[ExtractedExpense]
) -> list[tuple[Expense, ExtractedExpense]] | None:
    """Empareja cada corrección con un gasto. None si alguna no se puede emparejar sin dudas."""
    if not corrections:
        return None
    if len(last) == 1 and len(corrections) == 1:
        return [(last[0], corrections[0])]
    pairs: list[tuple[Expense, ExtractedExpense]] = []
    for correction in corrections:
        matches = [e for e in last if correction.categoria is not None and e.categoria == correction.categoria]
        if len(matches) != 1 or any(matches[0] is e for e, _ in pairs):
            return None
        pairs.append((matches[0], correction))
    return pairs


def _expenses_of_message(session: Session, user: User, msg_hash: str) -> list[Expense]:
    query = select(Expense).where(Expense.user_id == user.id, Expense.msg_hash == msg_hash).order_by(col(Expense.id))
    return list(session.exec(query).all())


def _save(session: Session, row: SQLModel):
    session.add(row)
    session.commit()
    session.refresh(row)
    return row
