"""Textos que el bot envía al usuario. Tono corto, cálido y sin jerga financiera."""

from app.intent_router import RouterDecision

HEARD_AUDIO = "Escuché: «{text}»"
AUDIO_EMPTY = "Uy, no alcancé a escuchar nada en tu nota de voz. ¿Me la mandas otra vez?"
AUDIO_FAILED = "Uy, no pude escuchar bien tu nota de voz. ¿Me la mandas otra vez o me lo escribes?"
UNSUPPORTED_TYPE = "Por ahora solo entiendo mensajes de texto y notas de voz."

# Fase 5: todavía no hay base de datos, así que el bot aclara que no guarda nada.
TEST_MODE_NOTE = "(Estoy en pruebas: todavía no guardo nada)."
EXAMPLE = "Por ejemplo: «me tomé un tinto y una empanada por cinco lucas»."

EXPENSE_UNDERSTOOD = "Entendí: {monto} en {categoria}. " + TEST_MODE_NOTE
EXPENSES_UNDERSTOOD = "Entendí {n} gastos:\n{lista}\nTotal: {total}. " + TEST_MODE_NOTE
EXPENSE_LINE = "• {monto} en {categoria}"
CONFIRM_ONE_AMOUNT = "¿Fueron {monto}? Escríbeme el monto para estar seguro."
CONFIRM_MANY_AMOUNTS = "No estoy seguro del monto: ¿fueron {opciones}? Escríbeme el monto correcto."
CONFIRM_MANY_TOTALS = "No me cuadran las cuentas: ¿en total fueron {opciones}? Repíteme cada gasto con su precio."
ASK_AMOUNT = "¿Y cuánto te costó? Dime el monto, por ejemplo «cinco lucas» o «mil quinientos»."
ASK_ITEM_AMOUNT = "¿Y cuánto te costó lo de «{pendiente}»? Repíteme los gastos, cada uno con su precio."
ASK_CATEGORY = "Entendí {monto}, pero ¿en qué se te fue? Cuéntame un poquito más."
TOO_MANY_EXPENSES = "¡Uy, son muchos gastos juntos! Mándamelos de a 5 como máximo por mensaje."
WEEKLY_TOTAL_SOON = "Pronto te podré decir cuánto llevas esta semana. " + TEST_MODE_NOTE
CORRECTION_SOON = "Entendí que lo corriges a {monto}. Pronto podré hacer correcciones. " + TEST_MODE_NOTE
DELETE_SOON = "Pronto podrás borrar tus datos desde aquí. Por ahora no tengo nada tuyo guardado."
HELP = "Soy FinIA y te ayudo a anotar tus gastos. Mándame una nota de voz o escríbeme qué compraste y cuánto. " + EXAMPLE
OFF_TOPIC = "Yo solo te ayudo a anotar tus gastos. " + EXAMPLE
NOT_UNDERSTOOD = "Uy, no te entendí bien. ¿Me lo repites? " + EXAMPLE


def format_cop(amount: int) -> str:
    """5000 -> "$5.000" (punto como separador de miles, como se escribe en Colombia)."""
    return "$" + f"{amount:,}".replace(",", ".")


def reply_for_decision(decision: RouterDecision) -> str:
    """Convierte la decisión del Intent Router en el texto que se envía por WhatsApp."""
    action = decision.action
    if action == "guardar_gasto" and decision.gastos:
        return _expenses_text(decision)
    if action == "confirmar_monto":
        return _confirm_amount_text(decision)
    if action == "pedir_monto":
        return ASK_ITEM_AMOUNT.format(pendiente=decision.pendiente) if decision.pendiente else ASK_AMOUNT
    if action == "pedir_categoria" and decision.monto_cop is not None:
        return ASK_CATEGORY.format(monto=format_cop(decision.monto_cop))
    if action == "demasiados_gastos":
        return TOO_MANY_EXPENSES
    if action == "consultar_acumulado":
        return WEEKLY_TOTAL_SOON
    if action == "corregir" and decision.gastos:
        amounts = [format_cop(g.monto_cop) for g in decision.gastos if g.monto_cop is not None]
        return CORRECTION_SOON.format(monto=_join_options(amounts, "y"))
    if action == "confirmar_borrado":
        return DELETE_SOON
    if action == "ayuda":
        return HELP
    if action == "otro":
        return OFF_TOPIC
    return NOT_UNDERSTOOD


def _expenses_text(decision: RouterDecision) -> str:
    """Un gasto: «Entendí: $5.000 en Comida y antojos». Varios: lista con viñetas y total."""
    gastos = decision.gastos
    if len(gastos) == 1:
        return EXPENSE_UNDERSTOOD.format(monto=format_cop(gastos[0].monto_cop or 0), categoria=gastos[0].categoria)
    lines = [EXPENSE_LINE.format(monto=format_cop(g.monto_cop or 0), categoria=g.categoria) for g in gastos]
    total = sum(g.monto_cop or 0 for g in gastos)
    return EXPENSES_UNDERSTOOD.format(n=len(gastos), lista="\n".join(lines), total=format_cop(total))


def _confirm_amount_text(decision: RouterDecision) -> str:
    """Pregunta por el monto: una opción («¿Fueron $5.000?») o varias («¿$4.000 o $3.000?»)."""
    candidatos = decision.candidatos
    if not candidatos:
        return ASK_AMOUNT
    if len(candidatos) == 1:
        return CONFIRM_ONE_AMOUNT.format(monto=format_cop(candidatos[0]))
    options = _join_options([format_cop(amount) for amount in candidatos])
    several = decision.extraction is not None and len(decision.extraction.gastos) > 1
    return (CONFIRM_MANY_TOTALS if several else CONFIRM_MANY_AMOUNTS).format(opciones=options)


def _join_options(items: list[str], conjunction: str = "o") -> str:
    """["$1", "$2", "$3"] -> "$1, $2 o $3" (o con "y" si se pide)."""
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + f" {conjunction} " + items[-1]
