"""Métricas de producción (mensajes reales por WhatsApp) desde Weights & Biases.

1. Descarga el historial de la sesión de producción de W&B (job_type "produccion") y lo guarda en
   eval/resultados/produccion/mensajes.csv: una fila por mensaje, solo números y etiquetas
   (nunca texto del usuario, teléfonos ni IDs de mensajes).
2. Calcula las estadísticas de tiempo frente a las metas (registro < 10 s, extremo a extremo < 25 s).
3. Actualiza eval/resultados/test/reporte.md con el resumen de las 4 metas y la sección de producción.

Uso (desde la raíz del proyecto):
  python eval/produccion.py                    # descarga la sesión más reciente con mensajes y actualiza el reporte
  python eval/produccion.py --run qgbehch7     # una sesión concreta (el ID sale en la URL de W&B)
  python eval/produccion.py --sin-descargar    # solo rehace el reporte con el CSV ya guardado

Después: python eval/graficas.py  (genera también las gráficas de producción).
"""

import argparse
import json
import logging
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from app.monitoring import GOAL_EXTREMO_SECONDS, GOAL_REGISTRO_SECONDS, WANDB_PROJECT, mean, percentile  # noqa: E402
from eval.metrics import bootstrap_interval  # noqa: E402

logger = logging.getLogger("produccion")

PRODUCTION_DIR = ROOT / "eval" / "resultados" / "produccion"
MESSAGES_CSV = PRODUCTION_DIR / "mensajes.csv"
RUN_INFO_JSON = PRODUCTION_DIR / "sesion.json"

# Solo estas columnas salen de W&B (lista blanca: si algún día se registra algo más, no se copia).
COLUMNS = ["_step", "tipo", "intent", "accion", "categoria", "n_gastos", "enviado", "flujo_completo",
           "t_descarga", "t_convert", "t_stt", "t_llm", "t_total", "t_extremo"]

ACTION_LABELS = {
    "guardar_gasto": "Guardó el gasto directamente",
    "confirmar_monto": "Pidió confirmar el monto",
    "pedir_categoria": "Pidió la categoría",
    "consultar_acumulado": "Respondió el acumulado",
    "corregir": "Corrigió el último gasto",
}


# ---------------------------------------------------------------------------
# Descarga desde W&B
# ---------------------------------------------------------------------------


def download(run_id: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Historial de una sesión de producción. Sin run_id: la más reciente que tenga mensajes."""
    import wandb

    api = wandb.Api()
    path = f"{api.default_entity}/{WANDB_PROJECT}"
    if run_id:
        run = api.run(f"{path}/{run_id}")
    else:
        candidates = [r for r in api.runs(path, order="-created_at")
                      if r.job_type == "produccion" and (r.summary.get("mensajes_medidos") or 0) > 0]
        if not candidates:
            raise SystemExit("No hay sesiones de producción con mensajes en W&B.")
        run = candidates[0]
    history = pd.DataFrame(list(run.scan_history()))
    df = history[[c for c in COLUMNS if c in history.columns]].copy()
    info = {"nombre": run.name, "id": run.id, "creada": str(run.created_at), "estado": run.state}
    return df, info


def save(df: pd.DataFrame, info: dict) -> None:
    PRODUCTION_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(MESSAGES_CSV, index=False, encoding="utf-8")
    RUN_INFO_JSON.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")


def load_messages(path: Path = MESSAGES_CSV) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path, keep_default_na=False, na_values=[""], encoding="utf-8")


def load_run_info(path: Path = RUN_INFO_JSON) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# ---------------------------------------------------------------------------
# Estadísticas
# ---------------------------------------------------------------------------


def measured(df: pd.DataFrame) -> pd.DataFrame:
    """Mensajes que cuentan para las metas: pasaron por todo el flujo y la respuesta se envió."""
    return df[(df["enviado"] == 1) & (df["flujo_completo"] == 1)]


def groups(df: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """Grupos para el desglose: todos, voz y texto, y voz con 1 gasto vs. con varios."""
    voz = df[df["tipo"] == "audio"]
    return [
        ("Todos los mensajes", df),
        ("Notas de voz", voz),
        ("Textos", df[df["tipo"] == "text"]),
        ("Voz con 1 gasto", voz[voz["n_gastos"] == 1]),
        ("Voz con 2 a 5 gastos", voz[voz["n_gastos"] >= 2]),
    ]


def latency_stats(values: list[float], goal: float) -> dict:
    """Media (con IC 95 % bootstrap), p50, p95, máximo y cuántos cumplen la meta."""
    return {
        "n": len(values), "media": mean(values), "ic": bootstrap_interval(values, mean),
        "p50": percentile(values, 50), "p95": percentile(values, 95),
        "max": max(values) if values else math.nan,
        "cumplen": sum(v < goal for v in values),
    }


def time_stats(df: pd.DataFrame) -> dict:
    """Estadísticas de registro (t_total) y extremo a extremo (t_extremo) de un grupo."""
    return {
        "registro": latency_stats(df["t_total"].dropna().tolist(), GOAL_REGISTRO_SECONDS),
        "extremo": latency_stats(df["t_extremo"].dropna().tolist(), GOAL_EXTREMO_SECONDS),
    }


def stage_means(df: pd.DataFrame) -> dict[str, float]:
    """Promedio de cada tramo del tiempo, en segundos. Los tramos suman el tiempo de extremo a extremo."""
    stt = df["t_stt"] + df["t_convert"].fillna(0)
    resto = df["t_total"] - df["t_descarga"] - stt - df["t_llm"]
    return {
        "Meta → servidor": float((df["t_extremo"] - df["t_total"]).mean()),
        "Descarga del audio": float(df["t_descarga"].mean()),
        "Whisper (voz a texto)": float(stt.mean()),
        "LLM (monto y categoría)": float(df["t_llm"].mean()),
        "Respuesta y base de datos": float(resto.mean()),
    }


def action_counts(df: pd.DataFrame) -> pd.Series:
    return df["accion"].map(lambda a: ACTION_LABELS.get(a, "Otra respuesta (ayuda, otro)")).value_counts()


def category_counts(df: pd.DataFrame) -> pd.Series:
    """Gastos guardados por categoría (un mensaje con varios gastos suma uno por cada gasto)."""
    saved = df[df["accion"] == "guardar_gasto"]["categoria"].dropna()
    return pd.Series([c for cell in saved for c in str(cell).split("|") if c]).value_counts()


# ---------------------------------------------------------------------------
# Reporte
# ---------------------------------------------------------------------------


def _sec(x: float) -> str:
    return "—" if x is None or math.isnan(x) else f"{x:.2f} s".replace(".", ",")


def _pct(k: int, n: int) -> str:
    return "—" if not n else f"{k / n * 100:.1f} %".replace(".", ",")


def production_section(df: pd.DataFrame, info: dict) -> str:
    """Sección «Monitoreo en producción» del reporte (Markdown)."""
    m = measured(df)
    total = time_stats(m)
    voz = m[m["tipo"] == "audio"]
    session = f"`{info['nombre']}`" if info.get("nombre") else "la sesión de producción"
    lines = [
        "## Monitoreo en producción (W&B)", "",
        f"Mensajes reales enviados por WhatsApp con datos ficticios, registrados en Weights & Biases "
        f"({session}). Cuentan {len(m)} de {len(df)} mensajes: los que pasaron por todo el flujo "
        "(Whisper o texto → LLM → base de datos) y cuya respuesta Meta aceptó.", "",
        "- **Tiempo de registro** (`t_total`): desde que el webhook llega al servidor hasta que Meta acepta la respuesta.",
        "- **Latencia de extremo a extremo** (`t_extremo`): desde que el usuario envía el mensaje (hora que pone "
        "Meta en el webhook) hasta que Meta acepta la respuesta.", "",
        "### Tiempos frente a las metas", "",
        "| Grupo | Mensajes | Registro: media [IC 95 %] | p95 | máx. | Extremo a extremo: media [IC 95 %] | p95 | máx. |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, g in groups(m):
        if g.empty:
            continue
        s = time_stats(g)
        r, e = s["registro"], s["extremo"]
        lines.append(f"| {name} | {len(g)} | {_sec(r['media'])} [{_sec(r['ic'][0])} – {_sec(r['ic'][1])}] | "
                     f"{_sec(r['p95'])} | {_sec(r['max'])} | {_sec(e['media'])} [{_sec(e['ic'][0])} – "
                     f"{_sec(e['ic'][1])}] | {_sec(e['p95'])} | {_sec(e['max'])} |")
    r, e = total["registro"], total["extremo"]
    lines += [
        "",
        f"Cumplen la meta de registro (< {GOAL_REGISTRO_SECONDS:.0f} s): {r['cumplen']} de {r['n']} mensajes. "
        f"Cumplen la de extremo a extremo (< {GOAL_EXTREMO_SECONDS:.0f} s): {e['cumplen']} de {e['n']}.",
    ]
    if not voz.empty:
        stages = stage_means(voz)
        lines += ["", "### A dónde se va el tiempo (notas de voz, promedio)", "",
                  "| Tramo | Segundos | % del extremo a extremo |", "|---|---|---|"]
        whole = sum(stages.values())
        for name, value in stages.items():
            lines.append(f"| {name} | {_sec(value)} | {value / whole * 100:.0f} % |".replace(".", ","))
        lines += ["", "«Meta → servidor» es la diferencia entre extremo a extremo y registro: el viaje del "
                      "mensaje por Meta y ngrok (incluye hasta 1 s porque Meta da la hora en segundos enteros)."]
    actions = action_counts(m)
    lines += ["", "### Qué respondió el bot", "", "| Respuesta | Mensajes | % |", "|---|---|---|"]
    lines += [f"| {name} | {count} | {_pct(count, len(m))} |" for name, count in actions.items()]
    gastos = m[m["n_gastos"] >= 1]["n_gastos"].astype(int).value_counts().sort_index()
    lines += ["", "Gastos por mensaje (mensajes con al menos un gasto): "
              + ", ".join(f"{n} gasto{'s' if n > 1 else ''}: {c}" for n, c in gastos.items()) + "."]
    categories = category_counts(m)
    if not categories.empty:
        lines += ["", "### Gastos guardados por categoría", "", "| Categoría | Gastos | % |", "|---|---|---|"]
        lines += [f"| {name} | {count} | {_pct(count, int(categories.sum()))} |" for name, count in categories.items()]
        lines += ["", "En producción no hay etiqueta correcta: estos conteos muestran el uso, no la precisión "
                      "(la precisión sale de los 110 audios de prueba)."]
    lines += ["", "### Limitaciones de la medición de tiempos", "",
              "- El tiempo termina cuando Meta acepta la respuesta; no incluye el último tramo hasta el celular.",
              "- Servidor local en un PC con ngrok; en Render o Railway los tiempos de red pueden cambiar.",
              "- Mensajes enviados de a uno, con pausas: no se midió el sistema con muchos usuarios a la vez "
              "(el plan gratuito de Groq permite ~3 extracciones por minuto).",
              "- `t_extremo` depende de que el reloj del PC esté sincronizado."]
    return "\n".join(lines)


def time_goal_rows(df: pd.DataFrame) -> list[dict]:
    """Filas de las metas de tiempo para la tabla resumen del reporte."""
    s = time_stats(measured(df))
    return [
        {"meta": "Tiempo de registro (media)", "objetivo": f"< {GOAL_REGISTRO_SECONDS:.0f} s",
         "stats": s["registro"], "cumple": s["registro"]["media"] < GOAL_REGISTRO_SECONDS},
        {"meta": "Latencia de extremo a extremo (media)", "objetivo": f"< {GOAL_EXTREMO_SECONDS:.0f} s",
         "stats": s["extremo"], "cumple": s["extremo"]["media"] < GOAL_EXTREMO_SECONDS},
    ]


def replace_block(text: str, name: str, content: str, before: str) -> str:
    """Pone `content` entre marcadores con nombre. Si ya existían, los reemplaza (se puede repetir sin duplicar).

    Si no existían, el bloque se inserta justo antes del título `before`.
    """
    block = f"<!-- inicio:{name} -->\n{content.strip()}\n<!-- fin:{name} -->\n\n"
    pattern = re.compile(rf"<!-- inicio:{name} -->.*?<!-- fin:{name} -->\n*", re.DOTALL)
    if pattern.search(text):
        return pattern.sub(lambda _: block, text, count=1)
    index = text.find(before)
    return text[:index] + block + text[index:] if index >= 0 else text.rstrip("\n") + "\n\n" + block


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Métricas de producción de FinIA desde W&B.")
    parser.add_argument("--run", default=None, help="ID de la sesión de W&B (por defecto, la más reciente con mensajes)")
    parser.add_argument("--sin-descargar", action="store_true", help="usa el CSV ya guardado, sin conectarse a W&B")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if not args.sin_descargar:
        from app.config import load_settings
        load_settings()  # carga WANDB_API_KEY desde .env
        df, info = download(args.run)
        save(df, info)
        print(f"Sesión {info['nombre']} ({info['id']}): {len(df)} mensajes guardados en "
              f"{MESSAGES_CSV.relative_to(ROOT)}")

    from eval.run_eval import RESULTS_DIR, load_saved_records, update_final_report  # aquí, para evitar un ciclo
    report = RESULTS_DIR / "test" / "reporte.md"
    update_final_report(load_saved_records("test"), report)
    print(f"Reporte actualizado: {report.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
