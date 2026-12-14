"""Evaluación del pipeline contra el Ground Truth (WER, accuracy, F1, latencia).

Para cada audio de eval/ground_truth.csv:
  1. Lo transcribe con la misma función de producción (app.stt.transcribe_audio).
  2. Pasa la transcripción por el Intent Router de producción (sanitize -> extract -> parse_amounts -> decide).
  3. Pasa también texto_hablado (transcripción literal) por el mismo extractor, para separar
     errores de voz (falla solo con Whisper) de errores de extracción (falla con ambos textos).

Uso (desde la raíz del proyecto):
  python eval/run_eval.py                                   # desarrollo: 40 audios (por defecto)
  python eval/run_eval.py --limite 3                        # prueba rápida con 3 audios de desarrollo
  python eval/run_eval.py --conjunto test --confirmo-prueba-final   # SOLO al final del proyecto
  python eval/run_eval.py --conjunto test --solo-wandb      # sube a W&B resultados ya guardados (sin Groq)
  python eval/run_eval.py --sin-wandb                       # evalúa sin subir nada a W&B
  python eval/run_eval.py --conjunto test --solo-reporte    # rehace reporte.md con lo guardado (sin Groq)

Regla del proyecto: el sistema se ajusta solo con los 40 audios de desarrollo. Los 110 de prueba
final se corren una vez, al final, y de ellos salen las métricas que se reportan.

Las respuestas de Groq se guardan en eval/resultados/cache/. Si se cambia el prompt, el modelo o el
vocabulario de Whisper, la clave de la caché cambia y esas llamadas se repiten; si no, no se gasta cuota.
"""

import argparse
import asyncio
import hashlib
import json
import logging
import math
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # para poder correrlo como «python eval/run_eval.py»
    sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
import pandas as pd  # noqa: E402

from app.amount_parser import parse_amounts  # noqa: E402
from app.config import Settings, load_settings  # noqa: E402
from app.monitoring import WANDB_PROJECT, wandb_error_hint  # noqa: E402
from app.intent_router import RouterDecision, decide, sanitize  # noqa: E402
from app.nlp import (  # noqa: E402
    CATEGORIES, LLM_MODEL, LLM_REASONING_EFFORT, RESPONSE_SCHEMA, SYSTEM_PROMPT, Extraction, LlmResult, extract,
)
from app.stt import STT_LANGUAGE, STT_MODEL, VOCABULARY_PROMPT, SttError, transcribe_audio  # noqa: E402
from eval import produccion  # noqa: E402
from eval.metrics import (  # noqa: E402
    NO_CATEGORY, NO_INTENT, NO_MATCH, amounts_match, bootstrap_interval, corpus_wer, macro_f1,
    pair_categories, percentile, wilson_interval,
)

logger = logging.getLogger("run_eval")

EVAL_DIR = ROOT / "eval"
GROUND_TRUTH = EVAL_DIR / "ground_truth.csv"
AUDIO_DIR = EVAL_DIR / "audios"
RESULTS_DIR = EVAL_DIR / "resultados"
CACHE_DIR = RESULTS_DIR / "cache"

# Límites del plan gratis de Groq anotados en CLAUDE.md (verifícalos en console.groq.com -> Settings -> Limits).
DEFAULT_STT_PER_MINUTE = 20
DEFAULT_LLM_PER_MINUTE = 3  # 8.000 tokens/min y ~2.400 tokens por extracción (medido el 2026-12-12)
RATE_LIMIT_PAUSE_SECONDS = 60  # si Groq responde 429 a pesar del límite, se espera un minuto
MAX_RATE_LIMIT_RETRIES = 3

# Metas de CLAUDE.md
GOAL_AMOUNT = 0.85
GOAL_F1 = 0.80
# Las metas de tiempo (registro < 10 s, extremo a extremo < 25 s) NO se evalúan aquí: el tiempo de estos
# audios es solo Whisper + LLM («tiempo de procesamiento»). Se miden con mensajes reales (eval/produccion.py).

TZ = ZoneInfo("America/Bogota")


# ---------------------------------------------------------------------------
# Límite de solicitudes por minuto y caché
# ---------------------------------------------------------------------------


class RateLimiter:
    """Deja pasar como máximo `per_minute` solicitudes en cualquier ventana de 60 s."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self.calls: deque[float] = deque()

    async def wait(self) -> None:
        while True:
            now = time.monotonic()
            while self.calls and now - self.calls[0] >= 60:
                self.calls.popleft()
            if len(self.calls) < self.per_minute:
                self.calls.append(now)
                return
            await asyncio.sleep(60 - (now - self.calls[0]) + 0.1)


class JsonlCache:
    """Caché en disco: una línea JSON por respuesta de Groq. Permite retomar una corrida cortada."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self.data[entry.pop("key")] = entry

    def get(self, key: str) -> dict | None:
        return self.data.get(key)

    def put(self, key: str, value: dict) -> None:
        self.data[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, **value}, ensure_ascii=False) + "\n")


def _hash(*parts: str | bytes) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part if isinstance(part, bytes) else part.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


STT_CONFIG_HASH = _hash(STT_MODEL, STT_LANGUAGE, VOCABULARY_PROMPT)[:12]
LLM_CONFIG_HASH = _hash(LLM_MODEL, LLM_REASONING_EFFORT, SYSTEM_PROMPT, json.dumps(RESPONSE_SCHEMA, sort_keys=True))[:12]


@dataclass
class Context:
    settings: Settings
    client: httpx.AsyncClient
    stt_limiter: RateLimiter
    llm_limiter: RateLimiter
    stt_cache: JsonlCache
    llm_cache: JsonlCache
    api_calls: dict[str, int] = field(default_factory=lambda: {"stt": 0, "llm": 0})


# ---------------------------------------------------------------------------
# Pipeline de producción (con caché y pausas por límite de Groq)
# ---------------------------------------------------------------------------


async def transcribe_file(path: Path, ctx: Context) -> dict:
    """Audio -> {text, t_stt, t_convert, error}. Usa app.stt.transcribe_audio, igual que el webhook."""
    audio = path.read_bytes()
    key = _hash(STT_CONFIG_HASH, audio)
    if (cached := ctx.stt_cache.get(key)) is not None:
        return cached
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        await ctx.stt_limiter.wait()
        ctx.api_calls["stt"] += 1
        try:
            text, t_convert, t_stt = await transcribe_audio(audio, "audio/ogg", ctx.settings, ctx.client)
        except SttError as error:
            if "HTTP 429" in str(error) and attempt < MAX_RATE_LIMIT_RETRIES:
                logger.info("Whisper: límite de Groq alcanzado; espero %d s", RATE_LIMIT_PAUSE_SECONDS)
                await asyncio.sleep(RATE_LIMIT_PAUSE_SECONDS)
                continue
            return {"text": "", "t_stt": None, "t_convert": None, "error": str(error)}  # no se guarda en caché
        value = {"text": text, "t_stt": t_stt, "t_convert": t_convert, "error": None}
        ctx.stt_cache.put(key, value)
        return value
    raise AssertionError("inalcanzable")


async def extract_cached(clean_text: str, ctx: Context) -> LlmResult:
    """app.nlp.extract con caché. Si Groq responde 429, espera y reintenta (no cuenta como error del sistema)."""
    key = _hash(LLM_CONFIG_HASH, clean_text)
    if (cached := ctx.llm_cache.get(key)) is not None:
        extraction = Extraction.model_validate_json(cached["extraction"]) if cached["extraction"] else None
        return LlmResult(extraction, cached["t_llm"])
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        await ctx.llm_limiter.wait()
        ctx.api_calls["llm"] += 1
        result = await extract(clean_text, ctx.settings, ctx.client)
        if result.error and "429" in result.error and attempt < MAX_RATE_LIMIT_RETRIES:
            logger.info("LLM: límite de Groq alcanzado; espero %d s", RATE_LIMIT_PAUSE_SECONDS)
            await asyncio.sleep(RATE_LIMIT_PAUSE_SECONDS)
            continue
        if result.error is None:  # respondió (aunque la salida no haya validado): es un resultado real
            dumped = result.extraction.model_dump_json() if result.extraction else None
            ctx.llm_cache.put(key, {"extraction": dumped, "t_llm": result.t_llm})
        return result
    raise AssertionError("inalcanzable")


async def route_text(text: str, ctx: Context) -> RouterDecision:
    """Lo mismo que app.intent_router.route, pero con caché y pausas por límite de Groq."""
    clean = sanitize(text)
    if not clean:
        return RouterDecision("no_entendido", motivo="texto vacío tras sanitizar")
    result = await extract_cached(clean, ctx)
    return decide(result.extraction, parse_amounts(clean), result.t_llm)


def prediction_from(decision: RouterDecision) -> dict:
    """Lo que entendió el sistema: intención, gastos (monto, categoría) y acción del router."""
    extraction = decision.extraction
    return {
        "intent": extraction.intent if extraction else NO_INTENT,
        "gastos": [(g.monto_cop, g.categoria) for g in extraction.gastos] if extraction else [],
        "accion": decision.action,
        "t_llm": decision.t_llm,
    }


# ---------------------------------------------------------------------------
# Ground Truth
# ---------------------------------------------------------------------------


def load_ground_truth(path: Path = GROUND_TRUTH) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    df["montos"] = df["monto_cop"].map(lambda s: [int(x) for x in s.split("|")] if s else [])
    df["categorias"] = df["categoria"].map(lambda s: s.split("|") if s else [])
    df["tipo"] = df.apply(_row_type, axis=1)
    return df


def _row_type(row: pd.Series) -> str:
    if row["intent"] == "registrar_gasto":
        return "un gasto" if len(row["montos"]) == 1 else "varios gastos"
    return "corrección" if row["intent"] == "corregir" else "sin gasto"


async def evaluate_row(row: pd.Series, ctx: Context) -> dict:
    """Corre el pipeline para un audio y devuelve todo lo necesario para las métricas."""
    stt = await transcribe_file(AUDIO_DIR / row["archivo"], ctx)
    whisper = prediction_from(await route_text(stt["text"], ctx))
    literal = prediction_from(await route_text(row["texto_hablado"], ctx))
    latency = None
    if stt["t_stt"] is not None:
        latency = stt["t_stt"] + (stt["t_convert"] or 0.0) + whisper["t_llm"]
    return {
        "audio_id": row["audio_id"], "conjunto": row["conjunto"], "hablante_id": row["hablante_id"],
        "ruido": row["ruido"], "tipo": row["tipo"], "texto_hablado": row["texto_hablado"],
        "montos": row["montos"], "categorias": row["categorias"], "intent": row["intent"],
        "transcripcion": stt["text"], "stt_error": stt["error"], "latencia": latency,
        "whisper": whisper, "literal": literal,
    }


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------


def score(record: dict, path: str) -> dict:
    """Aciertos de un audio con la ruta «whisper» o «literal»."""
    pred = record[path]
    expected_pairs = list(zip(record["montos"], record["categorias"]))
    return {
        "monto": amounts_match(record["montos"], [m for m, _ in pred["gastos"]]) if record["montos"] else None,
        "pares": pair_categories(expected_pairs, pred["gastos"]),
        "intent": pred["intent"] == record["intent"],
    }


def _accuracy(hits: list[bool]) -> dict:
    k, n = sum(hits), len(hits)
    low, high = wilson_interval(k, n)
    return {"valor": k / n if n else math.nan, "ic": (low, high), "k": k, "n": n}


def summarize(records: list[dict], path: str = "whisper") -> dict:
    """Todas las métricas de un grupo de audios para una ruta."""
    scores = [score(r, path) for r in records]
    amount_hits = [s["monto"] for s in scores if s["monto"] is not None]
    pairs = [p for s in scores for p in s["pares"]]
    pairs_by_row = [s["pares"] for s in scores if s["pares"]]
    f1 = macro_f1(pairs)
    f1_ic = bootstrap_interval(pairs_by_row, lambda rows: macro_f1([p for r in rows for p in r]))
    expense_rows = [r for r in records if r["intent"] == "registrar_gasto"]
    saved = [r[path]["accion"] == "guardar_gasto" for r in expense_rows]
    saved_ok = [r[path]["accion"] == "guardar_gasto" and score(r, path)["monto"] for r in expense_rows]
    summary = {
        "n": len(records),
        "monto": _accuracy(amount_hits),
        "categoria": _accuracy([t == p for t, p in pairs]),
        "f1": {"valor": f1, "ic": f1_ic, "n": len(pairs)},
        "intent": _accuracy([s["intent"] for s in scores]),
        "guardado_directo": _accuracy(saved),
        "guardado_correcto": _accuracy(saved_ok),
    }
    if path == "whisper":
        summary["wer"] = corpus_wer([r["texto_hablado"] for r in records], [r["transcripcion"] for r in records])
        latencies = [r["latencia"] for r in records if r["latencia"] is not None]
        mean = sum(latencies) / len(latencies) if latencies else math.nan
        summary["latencia"] = {
            "media": mean, "p50": percentile(latencies, 50), "p95": percentile(latencies, 95),
            "ic": bootstrap_interval(latencies, lambda xs: sum(xs) / len(xs)), "n": len(latencies),
        }
    return summary


def error_rows(records: list[dict]) -> list[dict]:
    """Una fila por cada error con Whisper, marcando si viene de la voz o de la extracción."""
    rows = []
    for r in records:
        w, lit = score(r, "whisper"), score(r, "literal")
        base = {k: r[k] for k in ("audio_id", "conjunto", "hablante_id", "ruido", "tipo")}
        context = {"accion_router": r["whisper"]["accion"], "texto_hablado": r["texto_hablado"],
                   "transcripcion_whisper": r["transcripcion"], "stt_error": r["stt_error"] or ""}

        def add(metric: str, expected: Any, pred_w: Any, pred_l: Any, literal_ok: bool) -> None:
            origin = "voz" if literal_ok else "extracción"
            rows.append({**base, "metrica": metric, "esperado": expected, "predicho_whisper": pred_w,
                         "predicho_literal": pred_l, "origen": origin, **context})

        if w["intent"] is False:
            add("intencion", r["intent"], r["whisper"]["intent"], r["literal"]["intent"], lit["intent"])
        if w["monto"] is False:
            add("monto", _join(r["montos"]), _join(m for m, _ in r["whisper"]["gastos"]),
                _join(m for m, _ in r["literal"]["gastos"]), bool(lit["monto"]))
        for (expected, pred_w), (_, pred_l) in zip(w["pares"], lit["pares"]):
            if expected != pred_w:
                add("categoria", expected, pred_w, pred_l, pred_l == expected)
    return rows


def _join(values) -> str:
    return "|".join("" if v is None else str(v) for v in values)


def confusion_table(records: list[dict]) -> pd.DataFrame:
    """Matriz de confusión de categorías (filas: esperada; columnas: predicha con Whisper)."""
    pairs = [p for r in records for p in score(r, "whisper")["pares"]]
    columns = [*CATEGORIES, NO_CATEGORY, NO_MATCH]
    table = pd.DataFrame(0, index=list(CATEGORIES), columns=columns)
    for expected, predicted in pairs:
        table.loc[expected, predicted if predicted in columns else NO_MATCH] += 1
    table.index.name = "esperada \\ predicha"
    return table


# ---------------------------------------------------------------------------
# Reporte
# ---------------------------------------------------------------------------


def _pct(x: float) -> str:
    return "—" if x is None or math.isnan(x) else f"{x * 100:.1f} %".replace(".", ",")


def _ic(ic: tuple[float, float]) -> str:
    return "—" if any(math.isnan(v) for v in ic) else f"[{_pct(ic[0])} – {_pct(ic[1])}]"


def _sec(x: float) -> str:
    return "—" if x is None or math.isnan(x) else f"{x:.2f} s".replace(".", ",")


def _acc(a: dict) -> str:
    return f"{_pct(a['valor'])} {_ic(a['ic'])} (n={a['n']})"


def _yes(ok: bool) -> str:
    return "✅ Sí" if ok else "❌ No"


def build_report(records: list[dict], conjunto: str, partial: bool, api_calls: dict[str, int]) -> str:
    w = summarize(records, "whisper")
    lit = summarize(records, "literal")
    lat = w["latencia"]
    errors = pd.DataFrame(error_rows(records))
    now = datetime.now(TZ).strftime("%Y-%m-%d %H:%M")
    name = {"dev": "desarrollo", "test": "prueba final"}[conjunto]

    lines = [
        f"# Evaluación de FinIA — {name} ({w['n']} audios){' — CORRIDA PARCIAL' if partial else ''}",
        "",
        f"Generado: {now} (America/Bogota). Whisper: `{STT_MODEL}` (config {STT_CONFIG_HASH}). "
        f"LLM: `{LLM_MODEL}` (prompt {LLM_CONFIG_HASH}). Llamadas nuevas a Groq: "
        f"{api_calls['stt']} de voz, {api_calls['llm']} de extracción.",
        "",
        "## Objetivo vs. resultado",
        "",
        "| Meta (CLAUDE.md) | Objetivo | Resultado | IC 95 % | ¿Cumple? |",
        "|---|---|---|---|---|",
        f"| Precisión en captura de montos | ≥ 85 % | {_pct(w['monto']['valor'])} | {_ic(w['monto']['ic'])} | "
        f"{_yes(w['monto']['valor'] >= GOAL_AMOUNT)} |",
        f"| F1 macro de categoría | ≥ 80 % | {_pct(w['f1']['valor'])} | {_ic(w['f1']['ic'])} | "
        f"{_yes(w['f1']['valor'] >= GOAL_F1)} |",
        "",
        "«¿Cumple?» compara la estimación puntual con la meta. Si el intervalo de confianza cruza la meta, "
        "con esta muestra no se puede afirmar con seguridad que se cumpla (ni que no).",
        "",
        "Las metas de tiempo (registro < 10 s y extremo a extremo < 25 s) no se miden con estos audios: se miden "
        "con mensajes reales por WhatsApp registrados en W&B (ver «Monitoreo en producción»).",
        "",
        "## Todas las métricas",
        "",
        "La columna «Transcripción literal» pasa `texto_hablado` por el mismo extractor: es lo que "
        "lograría el sistema si Whisper no se equivocara.",
        "",
        "| Métrica | Pipeline real (Whisper) | Transcripción literal |",
        "|---|---|---|",
        f"| WER normalizado | {_pct(w['wer'])} | — |",
        f"| Accuracy de monto (por audio) | {_acc(w['monto'])} | {_acc(lit['monto'])} |",
        f"| Accuracy de categoría (por gasto) | {_acc(w['categoria'])} | {_acc(lit['categoria'])} |",
        f"| F1 macro de categoría | {_pct(w['f1']['valor'])} {_ic(w['f1']['ic'])} | "
        f"{_pct(lit['f1']['valor'])} {_ic(lit['f1']['ic'])} |",
        f"| Accuracy de intención | {_acc(w['intent'])} | {_acc(lit['intent'])} |",
        f"| Gastos guardados sin preguntar | {_acc(w['guardado_directo'])} | {_acc(lit['guardado_directo'])} |",
        f"| Guardados sin preguntar y con montos correctos | {_acc(w['guardado_correcto'])} | "
        f"{_acc(lit['guardado_correcto'])} |",
        f"| Tiempo de procesamiento (Whisper + LLM): media / p50 / p95 | {_sec(lat['media'])} / {_sec(lat['p50'])} / "
        f"{_sec(lat['p95'])} | — |",
        "",
        "El tiempo de procesamiento es solo Whisper + LLM por audio. **No es el tiempo de registro del proyecto** "
        "(no incluye la descarga desde Meta, la base de datos ni el envío por WhatsApp), así que no se compara "
        "con ninguna meta; es un dato de diagnóstico. Los resultados en caché conservan el tiempo de la primera llamada.",
        "",
        "## Desglose (pipeline real con Whisper)",
    ]
    for column, title in (("hablante_id", "Por hablante"), ("ruido", "Por ruido"), ("tipo", "Por tipo de audio")):
        lines += ["", f"### {title}", "",
                  "| Grupo | Audios | WER | Monto | Categoría | F1 macro | Intención | Procesamiento medio |",
                  "|---|---|---|---|---|---|---|---|"]
        for group in sorted({r[column] for r in records}):
            s = summarize([r for r in records if r[column] == group], "whisper")
            lines.append(f"| {group} | {s['n']} | {_pct(s['wer'])} | {_acc(s['monto'])} | {_acc(s['categoria'])} | "
                         f"{_pct(s['f1']['valor'])} | {_acc(s['intent'])} | {_sec(s['latencia']['media'])} |")

    lines += ["", "## Origen de los errores", "",
              "Voz = falla con Whisper pero acierta con la transcripción literal. "
              "Extracción = falla con ambos textos.", "",
              "| Métrica | Errores | De voz | De extracción |", "|---|---|---|---|"]
    for metric, label in (("monto", "Monto (audios)"), ("categoria", "Categoría (gastos)"), ("intencion", "Intención (audios)")):
        sub = errors[errors["metrica"] == metric] if not errors.empty else errors
        voz = int((sub["origen"] == "voz").sum()) if not sub.empty else 0
        lines.append(f"| {label} | {len(sub)} | {voz} | {len(sub) - voz} |")
    stt_failures = sum(1 for r in records if r["stt_error"])
    if stt_failures:
        lines += ["", f"⚠️ {stt_failures} audio(s) no se pudieron transcribir; cuentan como error de voz."]

    lines += ["", "## Limitaciones", "",
              "- Solo 2 hablantes de Barranquilla (los desarrolladores); no se evalúa diversidad por edad, "
              "género ni otras regiones.",
              "- Los intervalos de confianza son amplios porque la muestra es pequeña.",
              "- Las correcciones se evalúan como mensajes sueltos (sin el gasto anterior en la conversación).",
              ""]
    return "\n".join(lines)


ERROR_COLUMNS = ["audio_id", "conjunto", "hablante_id", "ruido", "tipo", "metrica", "esperado",
                 "predicho_whisper", "predicho_literal", "origen", "accion_router", "texto_hablado",
                 "transcripcion_whisper", "stt_error"]


def write_outputs(records: list[dict], conjunto: str, partial: bool, api_calls: dict[str, int]) -> Path:
    out_dir = RESULTS_DIR / (f"{conjunto}_parcial" if partial else conjunto)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "reporte.md").write_text(build_report(records, conjunto, partial, api_calls), encoding="utf-8")
    if conjunto == "test" and not partial:
        update_final_report(records, out_dir / "reporte.md")
    pd.DataFrame(error_rows(records), columns=ERROR_COLUMNS).to_csv(out_dir / "errores.csv", index=False, encoding="utf-8")
    confusion_table(records).to_csv(out_dir / "matriz_confusion.csv", encoding="utf-8")
    pd.DataFrame([_flatten(r) for r in records]).to_csv(out_dir / "predicciones.csv", index=False, encoding="utf-8")
    # Detalle completo por audio: lo lee eval/graficas.py sin volver a llamar a Groq.
    (out_dir / "registros.json").write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    return out_dir


# Gráficas recomendadas para la sustentación (las genera eval/graficas.py en eval/resultados/graficas/).
PRESENTATION_CHARTS = [
    ("resumen_metas.png", "Las 4 metas del proyecto y si se cumplen (diapositiva de resultados)."),
    ("test/02_matriz_confusion.png", "Qué categorías se confunden entre sí."),
    ("test/07_origen_errores.png", "Errores de voz (Whisper) vs. de extracción (LLM)."),
    ("test/06_whisper_vs_literal.png", "Cuánto pierde el sistema por los errores de Whisper."),
    ("test/05_desglose_hablante_ruido_tipo.png", "Robustez: por hablante, con ruido y con varios gastos."),
    ("00_desarrollo_vs_prueba_final.png", "El sistema no quedó sobreajustado a los audios de desarrollo."),
    ("produccion/01_tiempos_vs_meta.png", "Registro y extremo a extremo frente a las metas de 10 s y 25 s."),
    ("produccion/03_desglose_del_tiempo.png", "A dónde se va el tiempo de cada mensaje."),
    ("produccion/04_tiempo_segun_gastos.png", "Varios gastos por mensaje casi no aumentan el tiempo."),
    ("produccion/05_respuesta_del_bot.png", "Cuándo guarda directo y cuándo pregunta antes de guardar."),
]


def final_summary(records: list[dict], production: pd.DataFrame | None) -> str:
    """Resumen de las 4 metas del proyecto: calidad (110 audios de prueba) y tiempos (mensajes reales en W&B)."""
    s = summarize(records, "whisper")
    lines = ["## Resumen de las metas del proyecto", "",
             "| Meta | Objetivo | Resultado | IC 95 % | Muestra | ¿Cumple? |", "|---|---|---|---|---|---|"]
    doubts = []
    for label, key, goal in (("Precisión en captura de montos", "monto", GOAL_AMOUNT),
                             ("F1 macro de categoría", "f1", GOAL_F1)):
        value, ic = s[key]["valor"], s[key]["ic"]
        lines.append(f"| {label} | ≥ {goal * 100:.0f} % | {_pct(value)} | {_ic(ic)} | {len(records)} audios de "
                     f"prueba | {_yes(value >= goal)} |")
        if value >= goal > ic[0]:
            doubts.append(f"«{label}»")
    if production is None:
        lines.append("| Tiempo de registro y extremo a extremo | < 10 s y < 25 s | pendiente | — | — | — |")
        lines += ["", "Falta medir los tiempos con mensajes reales: corre `python eval/produccion.py`."]
    else:
        for row in produccion.time_goal_rows(production):
            st = row["stats"]
            lines.append(f"| {row['meta']} | {row['objetivo']} | {_sec(st['media'])} (p95 {_sec(st['p95'])}) | "
                         f"[{_sec(st['ic'][0])} – {_sec(st['ic'][1])}] | {st['n']} mensajes reales | "
                         f"{_yes(row['cumple'])} |")
    if doubts:
        lines += ["", f"En {' y '.join(doubts)} el resultado supera la meta, pero el límite inferior del IC 95 % "
                      "queda por debajo: con esta muestra no se puede descartar que el valor real esté "
                      "ligeramente bajo la meta."]
    lines += ["", "Fuentes: calidad = 110 audios de prueba final (abajo); tiempos = mensajes reales por WhatsApp "
                  "registrados en W&B (sección «Monitoreo en producción»). El «tiempo de procesamiento» que aparece "
                  "más abajo es solo Whisper + LLM: no es el tiempo de registro y no se compara con la meta de 10 s.",
              "", "### Gráficas para la sustentación", "",
              "En `eval/resultados/graficas/` (se generan con `python eval/graficas.py`):", ""]
    lines += [f"- `{name}`: {why}" for name, why in PRESENTATION_CHARTS]
    return "\n".join(lines)


def update_final_report(records: list[dict], report_path: Path) -> None:
    """Agrega al reporte de prueba final el resumen de las 4 metas y la sección de producción (si hay datos)."""
    production = produccion.load_messages()
    text = report_path.read_text(encoding="utf-8")
    text = produccion.replace_block(text, "resumen", final_summary(records, production), "## Objetivo vs. resultado")
    if production is not None:
        section = produccion.production_section(production, produccion.load_run_info())
        text = produccion.replace_block(text, "produccion", section, "## Limitaciones")
    report_path.write_text(text, encoding="utf-8")


def _flatten(r: dict) -> dict:
    out = {k: r[k] for k in ("audio_id", "conjunto", "hablante_id", "ruido", "tipo", "intent", "texto_hablado",
                             "transcripcion", "latencia")}
    out["montos"], out["categorias"] = _join(r["montos"]), "|".join(r["categorias"])
    for path in ("whisper", "literal"):
        p = r[path]
        out[f"{path}_intent"], out[f"{path}_accion"] = p["intent"], p["accion"]
        out[f"{path}_montos"] = _join(m for m, _ in p["gastos"])
        out[f"{path}_categorias"] = "|".join(c or NO_CATEGORY for _, c in p["gastos"])
    return out


# ---------------------------------------------------------------------------
# Weights & Biases
# ---------------------------------------------------------------------------
# Los audios del Ground Truth son de los desarrolladores (no de usuarios reales), por eso la tabla de
# errores sí lleva el texto hablado y la transcripción: sin ellos no se puede analizar cada error.

CONFUSION_CLASSES = [*CATEGORIES, NO_CATEGORY, NO_MATCH]


def wandb_metrics(records: list[dict]) -> dict[str, float]:
    """Métricas finales en un diccionario plano (van al resumen del run de W&B)."""
    out: dict[str, float] = {"audios": len(records)}
    for path in ("whisper", "literal"):
        s = summarize(records, path)
        for name in ("monto", "categoria", "intent", "guardado_directo", "guardado_correcto"):
            out[f"{path}/{name}"] = s[name]["valor"]
            out[f"{path}/{name}_ic_bajo"], out[f"{path}/{name}_ic_alto"] = s[name]["ic"]
        out[f"{path}/f1_macro"] = s["f1"]["valor"]
        out[f"{path}/f1_macro_ic_bajo"], out[f"{path}/f1_macro_ic_alto"] = s["f1"]["ic"]
        if path == "whisper":
            lat = s["latencia"]
            out["whisper/wer"] = s["wer"]
            # Solo Whisper + LLM: dato de diagnóstico, sin meta (el tiempo de registro sale de producción).
            out["procesamiento/media"], out["procesamiento/p50"] = lat["media"], lat["p50"]
            out["procesamiento/p95"] = lat["p95"]
            out["procesamiento/ic_bajo"], out["procesamiento/ic_alto"] = lat["ic"]
            out["cumple/monto"] = int(s["monto"]["valor"] >= GOAL_AMOUNT)
            out["cumple/f1"] = int(s["f1"]["valor"] >= GOAL_F1)
    return out


def confusion_indices(records: list[dict]) -> tuple[list[int], list[int]]:
    """(esperadas, predichas) como posiciones en CONFUSION_CLASSES, como las pide wandb.plot.confusion_matrix."""
    y_true, y_pred = [], []
    for expected, predicted in (p for r in records for p in score(r, "whisper")["pares"]):
        y_true.append(CONFUSION_CLASSES.index(expected))
        y_pred.append(CONFUSION_CLASSES.index(predicted if predicted in CONFUSION_CLASSES else NO_MATCH))
    return y_true, y_pred


def breakdown_rows(records: list[dict]) -> list[list]:
    """Desglose por hablante, ruido y tipo de audio (pipeline real con Whisper)."""
    rows = []
    for column in ("hablante_id", "ruido", "tipo"):
        for group in sorted({r[column] for r in records}):
            s = summarize([r for r in records if r[column] == group], "whisper")
            rows.append([column, group, s["n"], s["wer"], s["monto"]["valor"], s["categoria"]["valor"],
                         s["f1"]["valor"], s["intent"]["valor"], s["latencia"]["media"], s["latencia"]["p95"]])
    return rows


def log_to_wandb(records: list[dict], conjunto: str, partial: bool) -> str | None:
    """Crea un run de W&B con las métricas, la tabla de errores, la matriz de confusión y la latencia.

    Devuelve la URL del run, o None si W&B falló (los resultados locales ya están guardados).
    """
    import wandb

    metrics = wandb_metrics(records)
    try:
        run = wandb.init(
            project=WANDB_PROJECT, job_type="evaluacion",
            name=f"eval-{conjunto}{'-parcial' if partial else ''}",
            config={"conjunto": conjunto, "parcial": partial, "audios": len(records),
                    "stt_model": STT_MODEL, "stt_config": STT_CONFIG_HASH,
                    "llm_model": LLM_MODEL, "llm_config": LLM_CONFIG_HASH},
            notes="Tiempo de procesamiento = Whisper + LLM por audio; no es el tiempo de registro y no tiene meta. "
                  "Las metas de tiempo se miden con mensajes reales (sesión de producción).",
            settings=wandb.Settings(silent=True),
        )
    except Exception as error:
        logger.warning("No se pudo abrir W&B (%s); los resultados quedan solo en disco.%s",
                       type(error).__name__, wandb_error_hint(error))
        return None

    try:
        run.summary.update(metrics)
        y_true, y_pred = confusion_indices(records)
        latencies = [r["latencia"] for r in records if r["latencia"] is not None]
        latency_table = wandb.Table(columns=["estadistico", "segundos"], data=[
            ["media", metrics["procesamiento/media"]], ["p95", metrics["procesamiento/p95"]]])
        quality_table = wandb.Table(columns=["metrica", "valor"], data=[
            ["monto", metrics["whisper/monto"]], ["categoria", metrics["whisper/categoria"]],
            ["f1 macro", metrics["whisper/f1_macro"]], ["intencion", metrics["whisper/intent"]],
            ["wer", metrics["whisper/wer"]]])
        confusion = confusion_table(records).reset_index()
        run.log({
            "panel/procesamiento_media_p95": wandb.plot.bar(
                latency_table, "estadistico", "segundos", title="Tiempo de procesamiento (Whisper + LLM): media y p95 (s)"),
            "panel/procesamiento_histograma": wandb.plot.histogram(
                wandb.Table(columns=["segundos"], data=[[x] for x in latencies]), "segundos",
                title="Tiempo de procesamiento por audio, Whisper + LLM (s)"),
            "panel/matriz_confusion": wandb.plot.confusion_matrix(
                y_true=y_true, preds=y_pred, class_names=CONFUSION_CLASSES,
                title="Matriz de confusión de categorías (Whisper)"),
            "panel/calidad": wandb.plot.bar(quality_table, "metrica", "valor", title="Métricas de calidad"),
            "tablas/errores": wandb.Table(dataframe=pd.DataFrame(error_rows(records), columns=ERROR_COLUMNS)),
            "tablas/matriz_confusion": wandb.Table(dataframe=confusion),
            "tablas/desglose": wandb.Table(
                columns=["dimension", "grupo", "audios", "wer", "monto", "categoria", "f1_macro", "intencion",
                         "procesamiento_medio", "procesamiento_p95"],
                data=breakdown_rows(records)),
        })
        url = run.url
    except Exception as error:
        logger.warning("Falló el envío a W&B (%s)", type(error).__name__)
        url = None
    finally:
        run.finish()
    return url


def rebuild_report(conjunto: str) -> Path:
    """Rehace reporte.md desde registros.json sin llamar a Groq.

    Conserva la línea «Generado: …» del reporte anterior: las cifras siguen siendo de esa corrida.
    """
    path = RESULTS_DIR / conjunto / "reporte.md"
    records = load_saved_records(conjunto)
    text = build_report(records, conjunto, partial=False, api_calls={"stt": 0, "llm": 0})
    if path.exists():
        old_header = next((line for line in path.read_text(encoding="utf-8").splitlines()
                           if line.startswith("Generado:")), None)
        new_header = next(line for line in text.splitlines() if line.startswith("Generado:"))
        if old_header:
            text = text.replace(new_header, old_header, 1)
    path.write_text(text, encoding="utf-8")
    if conjunto == "test":
        update_final_report(records, path)
    return path


def load_saved_records(conjunto: str) -> list[dict]:
    """Lee eval/resultados/<conjunto>/registros.json (lo escribió una corrida anterior)."""
    path = RESULTS_DIR / conjunto / "registros.json"
    if not path.exists():
        raise SystemExit(f"No existe {path.relative_to(ROOT)}. Corre primero: python eval/run_eval.py --conjunto {conjunto}")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evalúa FinIA contra el Ground Truth.")
    parser.add_argument("--conjunto", choices=["dev", "test"], default="dev",
                        help="dev = 40 audios de desarrollo (por defecto); test = 110 de prueba final")
    parser.add_argument("--confirmo-prueba-final", action="store_true",
                        help="obligatorio para --conjunto test: confirma que el sistema ya no se va a ajustar")
    parser.add_argument("--limite", type=int, default=None, help="evalúa solo los primeros N audios (prueba rápida)")
    parser.add_argument("--stt-por-minuto", type=int, default=DEFAULT_STT_PER_MINUTE)
    parser.add_argument("--llm-por-minuto", type=int, default=DEFAULT_LLM_PER_MINUTE)
    wandb_group = parser.add_mutually_exclusive_group()
    wandb_group.add_argument("--sin-wandb", action="store_true", help="no sube los resultados a Weights & Biases")
    wandb_group.add_argument("--solo-reporte", action="store_true",
                             help="no llama a Groq: rehace reporte.md con los resultados ya guardados")
    wandb_group.add_argument("--solo-wandb", action="store_true",
                             help="no llama a Groq: sube a W&B los resultados ya guardados en eval/resultados/<conjunto>")
    return parser.parse_args(argv)


async def run(args: argparse.Namespace) -> Path:
    settings = load_settings()
    df = load_ground_truth()
    rows = df[df["conjunto"] == args.conjunto]
    if args.limite:
        rows = rows.head(args.limite)
    missing = [a for a in rows["archivo"] if not (AUDIO_DIR / a).exists()]
    if missing:
        raise SystemExit(f"Faltan audios en {AUDIO_DIR}: {', '.join(missing[:10])}")

    async with httpx.AsyncClient(timeout=30.0) as client:
        ctx = Context(settings, client, RateLimiter(args.stt_por_minuto), RateLimiter(args.llm_por_minuto),
                      JsonlCache(CACHE_DIR / "stt.jsonl"), JsonlCache(CACHE_DIR / "llm.jsonl"))
        records = []
        for i, (_, row) in enumerate(rows.iterrows(), start=1):
            t0 = time.perf_counter()
            record = await evaluate_row(row, ctx)
            records.append(record)
            ok = "ok" if score(record, "whisper")["intent"] else "intención distinta"
            print(f"[{i}/{len(rows)}] {row['audio_id']} ({time.perf_counter() - t0:.1f} s, {ok})", flush=True)

    out_dir = write_outputs(records, args.conjunto, partial=bool(args.limite), api_calls=ctx.api_calls)
    return out_dir


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # la consola de Windows no muestra «≥» ni emojis sin esto
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if args.solo_reporte:  # no vuelve a evaluar: solo rehace el texto del reporte
        path = rebuild_report(args.conjunto)
        print(f"Reporte rehecho (sin llamar a Groq): {path.relative_to(ROOT)}")
        return
    if args.solo_wandb:  # no vuelve a evaluar: solo sube lo que ya está en disco
        load_settings()  # carga WANDB_API_KEY desde .env (y valida que esté)
        url = log_to_wandb(load_saved_records(args.conjunto), args.conjunto, partial=False)
        print(f"Run de W&B: {url}" if url else "No se pudo subir a W&B (revisa el aviso de arriba).")
        return
    if args.conjunto == "test" and not args.confirmo_prueba_final:
        raise SystemExit(
            "Los 110 audios de prueba final solo se corren al final, cuando el sistema ya no se va a ajustar.\n"
            "Si es el momento, repite el comando con --confirmo-prueba-final."
        )
    logging.getLogger("httpx").setLevel(logging.WARNING)  # no listar cada solicitud
    out_dir = asyncio.run(run(args))
    report = (out_dir / "reporte.md").read_text(encoding="utf-8")
    print("\n" + report.split("## Todas las métricas")[0].strip())
    print(f"\nReporte completo y CSV en: {out_dir.relative_to(ROOT)}")
    if not args.sin_wandb:
        records = json.loads((out_dir / "registros.json").read_text(encoding="utf-8"))
        url = log_to_wandb(records, args.conjunto, partial=bool(args.limite))
        print(f"Run de W&B: {url}" if url else "No se subió a W&B (revisa el aviso de arriba).")


if __name__ == "__main__":
    main()
