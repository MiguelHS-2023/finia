"""Textos que el bot envía al usuario. Tono corto, cálido y sin jerga financiera.

Las funciones reciben datos simples (montos y categorías), nunca objetos de la base de datos.
"""

from collections.abc import Sequence

from app.intent_router import RouterDecision

ExpenseLine = tuple[int, str]  # (monto_cop, categoria)
CategoryTotal = tuple[str, int]  # (categoria, total), como lo devuelve db.weekly_totals

EXAMPLE = "Por ejemplo: «me tomé un tinto y una empanada por cinco lucas»."

# --- Aviso de privacidad y consentimiento (Ley 1581 de 2012) ---
PRIVACY_NOTICE = (
    "¡Hola! Soy FinIA y te ayudo a anotar tus gastos con notas de voz o mensajes.\n\n"
    "Antes de empezar, te cuento cómo cuido tus datos:\n"
    "• Solo guardo los gastos que me cuentes: monto, categoría y una descripción corta.\n"
    "• No guardo tus audios. Tu número no queda guardado tal cual: lo convierto en un código.\n"
    "• Para entender tus mensajes uso un servicio externo de inteligencia artificial (Groq).\n"
    "• Uso tus datos solo para mostrarte tus gastos. Puedes consultarlos, corregirlos "
    "o borrarlos cuando quieras.\n\n"
    "FinIA es un proyecto académico de la Universidad Autónoma del Caribe. "
    "Tratamos tus datos según la Ley 1581 de 2012 (Habeas Data).\n\n"
    "¿Aceptas? Escríbeme SÍ o NO."
)
CONSENT_THANKS = (
    "¡Listo, gracias! Ya puedes contarme tus gastos. " + EXAMPLE
    + "\nPara ver cuánto llevas, pregúntame «¿cuánto llevo esta semana?»."
)
CONSENT_DECLINED = "Está bien, no guardo nada. Si cambias de opinión, escríbeme cuando quieras."

# --- Audio y tipos de mensaje ---
HEARD_AUDIO = "Escuché: «{text}»"
AUDIO_EMPTY = "Uy, no alcancé a escuchar nada en tu nota de voz. ¿Me la mandas otra vez?"
AUDIO_FAILED = "Uy, no pude escuchar bien tu nota de voz. ¿Me la mandas otra vez o me lo escribes?"
UNSUPPORTED_TYPE = "Por ahora solo entiendo mensajes de texto y notas de voz."

# --- Gastos guardados y resumen de la semana ---
EXPENSE_SAVED = "Anoté {monto} en {categoria}. Llevas {total} esta semana."
EXPENSES_SAVED = "Anoté {n} gastos:\n{lista}\nLlevas {total} esta semana."
WEEK_SUMMARY = "Esta semana llevas {total}:\n{lista}"
WEEK_EMPTY = "Esta semana todavía no has anotado gastos. Cuéntame el primero cuando quieras."

# --- Dudas: el bot pregunta antes de guardar (todavía no recuerda la pregunta: se pide repetir) ---
CONFIRM_ONE_AMOUNT = "No te entendí bien el monto: ¿fueron {monto}? Si es así, repíteme el gasto con el monto."
CONFIRM_MANY_AMOUNTS = "No estoy seguro del monto: ¿fueron {opciones}? Repíteme el gasto con el monto correcto."
CONFIRM_MANY_TOTALS = "No me cuadran las cuentas: ¿en total fueron {opciones}? Repíteme cada gasto con su precio."
ASK_AMOUNT = "¿Y cuánto te costó? Repíteme el gasto con el monto, por ejemplo «buseta, dos mil»."
ASK_ITEM_AMOUNT = "¿Y cuánto te costó lo de «{pendiente}»? Repíteme los gastos, cada uno con su precio."
ASK_CATEGORY = "Entendí {monto}, pero ¿en qué se te fue? Repíteme el gasto diciendo en qué fue."
TOO_MANY_EXPENSES = "¡Uy, son muchos gastos juntos! Mándamelos de a 5 como máximo por mensaje."

# --- Correcciones ---
CORRECTED = "Listo, lo corregí: {lista}. Llevas {total} esta semana."
CORRECTION_AMBIGUOUS = (
    "Tu último mensaje tenía varios gastos ({lista}). ¿Cuál corrijo? "
    "Dime cuál y el monto correcto, por ejemplo: «no, lo de {categoria} fue…»."
)
NOTHING_TO_CORRECT = "Todavía no tienes gastos anotados para corregir. Cuéntame uno cuando quieras."

# --- Borrado de datos ---
DELETE_CONFIRM = (
    "¿Seguro que quieres borrar todos tus gastos y datos? No se pueden recuperar.\n"
    "Responde SÍ para borrar o NO para cancelar."
)
DELETED = "Listo, borré todos tus datos. Si quieres volver a usarme, escríbeme cuando quieras."
DELETE_CANCELLED = "Listo, no borré nada. Tus gastos siguen guardados."

# --- Otros ---
HELP = (
    "Soy FinIA y te ayudo a anotar tus gastos. Mándame una nota de voz o escríbeme qué compraste "
    "y cuánto. " + EXAMPLE + "\nTambién puedes preguntarme «¿cuánto llevo esta semana?», corregir "
    "tu último gasto o pedirme «borra mis datos»."
)
OFF_TOPIC = "Yo solo te ayudo a anotar tus gastos. " + EXAMPLE
NOT_UNDERSTOOD = "Uy, no te entendí bien. ¿Me lo repites? " + EXAMPLE


def format_cop(amount: int) -> str:
    """5000 -> "$5.000" (punto como separador de miles, como se escribe en Colombia)."""
    return "$" + f"{amount:,}".replace(",", ".")


def expenses_saved(gastos: Sequence[ExpenseLine], week_total: int) -> str:
    """«Anoté $5.000 en Comida y antojos. Llevas $32.000 esta semana.» (o la lista si son varios)."""
    total = format_cop(week_total)
    if len(gastos) == 1:
        monto, categoria = gastos[0]
        return EXPENSE_SAVED.format(monto=format_cop(monto), categoria=categoria, total=total)
    lista = "\n".join(f"• {format_cop(monto)} en {categoria}" for monto, categoria in gastos)
    return EXPENSES_SAVED.format(n=len(gastos), lista=lista, total=total)


def week_summary(totals: Sequence[CategoryTotal]) -> str:
    """Resumen de la semana por categoría, en el orden recibido (de mayor a menor)."""
    if not totals:
        return WEEK_EMPTY
    lista = "\n".join(f"• {categoria}: {format_cop(total)}" for categoria, total in totals)
    return WEEK_SUMMARY.format(total=format_cop(sum(total for _, total in totals)), lista=lista)


def corrected(gastos: Sequence[ExpenseLine], week_total: int) -> str:
    return CORRECTED.format(lista=_join(_describe(gastos), "y"), total=format_cop(week_total))


def correction_ambiguous(candidatos: Sequence[ExpenseLine]) -> str:
    return CORRECTION_AMBIGUOUS.format(lista=_join(_describe(candidatos), "y"), categoria=candidatos[0][1])


def reply_for_decision(decision: RouterDecision) -> str:
    """Respuestas que no necesitan la base de datos: dudas, ayuda y temas fuera de lugar."""
    action = decision.action
    if action == "confirmar_monto":
        return _confirm_amount_text(decision)
    if action == "pedir_monto":
        return ASK_ITEM_AMOUNT.format(pendiente=decision.pendiente) if decision.pendiente else ASK_AMOUNT
    if action == "pedir_categoria" and decision.monto_cop is not None:
        return ASK_CATEGORY.format(monto=format_cop(decision.monto_cop))
    if action == "demasiados_gastos":
        return TOO_MANY_EXPENSES
    if action == "ayuda":
        return HELP
    if action == "otro":
        return OFF_TOPIC
    return NOT_UNDERSTOOD


def _confirm_amount_text(decision: RouterDecision) -> str:
    """Pregunta por el monto: una opción («¿fueron $5.000?») o varias («¿$4.000 o $3.000?»)."""
    candidatos = decision.candidatos
    if not candidatos:
        return ASK_AMOUNT
    if len(candidatos) == 1:
        return CONFIRM_ONE_AMOUNT.format(monto=format_cop(candidatos[0]))
    options = _join([format_cop(amount) for amount in candidatos], "o")
    several = decision.extraction is not None and len(decision.extraction.gastos) > 1
    return (CONFIRM_MANY_TOTALS if several else CONFIRM_MANY_AMOUNTS).format(opciones=options)


def _describe(gastos: Sequence[ExpenseLine]) -> list[str]:
    return [f"{format_cop(monto)} en {categoria}" for monto, categoria in gastos]


def _join(items: list[str], conjunction: str) -> str:
    """["a", "b", "c"] -> "a, b y c"."""
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + f" {conjunction} " + items[-1]
