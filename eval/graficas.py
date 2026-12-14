"""Gráficas (PNG) y tablas (CSV) para el informe y la presentación, a partir de los resultados de run_eval.py.

Lee eval/resultados/<conjunto>/registros.json (no llama a Groq) y escribe en eval/resultados/graficas/<conjunto>/.
Si existe eval/resultados/produccion/mensajes.csv (lo crea eval/produccion.py), también dibuja los tiempos
de los mensajes reales en eval/resultados/graficas/produccion/ y el resumen de las 4 metas.

Uso (desde la raíz del proyecto):
  python eval/graficas.py                  # todos los conjuntos que ya tengan resultados
  python eval/graficas.py --conjunto dev   # solo desarrollo

Las imágenes son 16:9 a 200 dpi para pegarlas directo en diapositivas. Colores: paleta categórica
validada para daltonismo (azul, naranja, aqua, en ese orden fijo) y una escala de un solo azul para la matriz.
"""

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # dibuja a archivo, sin abrir ventanas
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from app.monitoring import GOAL_EXTREMO_SECONDS, GOAL_REGISTRO_SECONDS  # noqa: E402
from app.nlp import CATEGORIES  # noqa: E402
from eval import produccion  # noqa: E402
from eval.metrics import percentile, wilson_interval  # noqa: E402
from eval.run_eval import (  # noqa: E402
    GOAL_AMOUNT, GOAL_F1, GOAL_LATENCY_SECONDS, RESULTS_DIR, confusion_table, error_rows, score, summarize,
)

# Paleta (modo claro) — ver la guía de visualización: orden fijo, nunca reciclado.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
YELLOW, MAGENTA = "#f2a600", "#ee7fac"  # posiciones 4 y 5 de la misma paleta (solo en el desglose del tiempo)
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e5e5e5", "#ffffff"
GOOD_TEXT, BAD_TEXT = "#006c10", "#dc3c3d"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "azul", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
WIDE = (12, 6.75)  # 16:9
NAMES = {"dev": "Desarrollo (40 audios)", "test": "Prueba final (110 audios)"}

plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 18, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 14, "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
    "legend.frameon": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": SURFACE,
})


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------


def load_records(conjunto: str) -> list[dict]:
    path = RESULTS_DIR / conjunto / "registros.json"
    if not path.exists():
        raise SystemExit(f"No existe {path.relative_to(ROOT)}. Corre primero: python eval/run_eval.py --conjunto {conjunto}")
    return json.loads(path.read_text(encoding="utf-8"))


def pct(x: float) -> str:
    return "—" if x is None or math.isnan(x) else f"{x * 100:.1f} %".replace(".", ",")


def sec(x: float) -> str:
    return "—" if x is None or math.isnan(x) else f"{x:.2f} s".replace(".", ",")


def audio_correct(record: dict) -> bool:
    """Un audio queda «bien registrado» si acierta intención, todos los montos y todas las categorías."""
    s = score(record, "whisper")
    return s["intent"] and s["monto"] is not False and all(t == p for t, p in s["pares"])


def _yerr(values: Sequence[float], intervals: Sequence[tuple[float, float]]) -> list[list[float]]:
    """Barras de error asimétricas a partir de intervalos (en %)."""
    low = [max(0.0, (v - lo) * 100) if not math.isnan(v) else 0 for v, (lo, _) in zip(values, intervals)]
    high = [max(0.0, (hi - v) * 100) if not math.isnan(v) else 0 for v, (_, hi) in zip(values, intervals)]
    return [low, high]


def _bar_labels(ax, bars, values: Sequence[float], offset: float = 1.5, fmt=pct) -> None:
    for bar, value in zip(bars, values):
        if value is None or math.isnan(value):
            continue
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + offset, fmt(value),
                ha="center", va="bottom", fontsize=12, color=TEXT)


def _save(fig, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _note(fig, text: str) -> None:
    fig.text(0.01, -0.02, text, fontsize=11, color=MUTED, ha="left", va="top", wrap=True)


# ---------------------------------------------------------------------------
# Gráficas de un conjunto
# ---------------------------------------------------------------------------


def chart_goals(records: list[dict], title: str, out_dir: Path) -> Path:
    """Objetivo vs. resultado: montos y F1 (con IC 95 %) y latencia frente a la meta de 10 s."""
    s = summarize(records, "whisper")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=WIDE, gridspec_kw={"width_ratios": [2, 1]})

    values = [s["monto"]["valor"], s["f1"]["valor"]]
    intervals = [s["monto"]["ic"], s["f1"]["ic"]]
    goals = [GOAL_AMOUNT, GOAL_F1]
    labels = ["Precisión de montos", "F1 macro de categoría"]
    bars = ax1.bar(labels, [v * 100 for v in values], width=0.5, color=BLUE,
                   yerr=_yerr(values, intervals), capsize=8, error_kw={"ecolor": TEXT, "elinewidth": 1.5})
    for bar, goal in zip(bars, goals):
        x0, w = bar.get_x(), bar.get_width()
        ax1.plot([x0 - 0.08, x0 + w + 0.08], [goal * 100] * 2, color=MUTED, linestyle="--", linewidth=2)
        ax1.text(x0 + w + 0.1, goal * 100, f"meta ≥ {goal * 100:.0f} %", va="center", fontsize=12, color=MUTED)
    for bar, value, (lo, hi) in zip(bars, values, intervals):
        ax1.text(bar.get_x() + bar.get_width() / 2, 4, pct(value), ha="center", va="bottom",
                 fontsize=16, fontweight="bold", color=SURFACE)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("%")
    ax1.set_title("Precisión frente a la meta")

    lat = s["latencia"]
    lat_values = [lat["media"], lat["p95"]]
    lat_bars = ax2.bar(["Media", "p95"], lat_values, width=0.5, color=BLUE)
    ax2.axhline(GOAL_LATENCY_SECONDS, color=MUTED, linestyle="--", linewidth=2)
    ax2.text(1.3, GOAL_LATENCY_SECONDS, "meta < 10 s", va="bottom", ha="right", fontsize=12, color=MUTED)
    _bar_labels(ax2, lat_bars, lat_values, offset=0.2, fmt=sec)
    ax2.set_ylim(0, max(GOAL_LATENCY_SECONDS * 1.15, max(lat_values) * 1.2))
    ax2.set_ylabel("segundos")
    ax2.set_title("Tiempo de procesamiento\n(Whisper + LLM)")

    fig.suptitle(f"Objetivo vs. resultado — {title}", fontsize=20, fontweight="bold", x=0.01, ha="left")
    _note(fig, "Barras negras: intervalo de confianza del 95 % (Wilson para montos; bootstrap para F1). "
               "Tiempo = Whisper + LLM por audio; no incluye la descarga desde Meta ni el envío por WhatsApp.")
    fig.tight_layout()
    return _save(fig, out_dir, "01_objetivo_vs_resultado")


def chart_confusion(records: list[dict], title: str, out_dir: Path) -> Path:
    """Matriz de confusión de categorías (conteos; el color es el % de cada fila)."""
    table = confusion_table(records)
    row_totals = table.sum(axis=1).replace(0, 1)
    share = table.div(row_totals, axis=0)
    fig, ax = plt.subplots(figsize=(13, 8.5))
    image = ax.imshow(share.values * 100, cmap=SEQUENTIAL, vmin=0, vmax=100, aspect="auto")
    ax.grid(False)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            count = int(table.iat[i, j])
            if count:
                color = SURFACE if share.iat[i, j] > 0.55 else TEXT
                ax.text(j, i, str(count), ha="center", va="center", fontsize=14, color=color, fontweight="bold")
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=35, ha="right")
    ax.set_yticks(range(table.shape[0]), [f"{c} (n={int(n)})" for c, n in zip(table.index, table.sum(axis=1))])
    ax.set_xlabel("Categoría predicha (pipeline real, con Whisper)")
    ax.set_ylabel("Categoría esperada")
    ax.tick_params(colors=TEXT)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    colorbar.set_label("% de la fila")
    colorbar.outline.set_visible(False)
    ax.set_title(f"Matriz de confusión de categorías — {title}")
    _note(fig, "Cada número es una cantidad de gastos. La diagonal son aciertos. «(sin pareja)»: el sistema no "
               "devolvió un gasto con ese monto; «(sin categoría)»: lo encontró pero dejó la categoría en duda.")
    fig.tight_layout()
    return _save(fig, out_dir, "02_matriz_confusion")


def chart_accuracy_vs_time(records: list[dict], title: str, out_dir: Path) -> Path:
    """Precisión acumulada según el tiempo: % de audios ya procesados y ya bien registrados en ≤ t segundos."""
    timed = sorted((r["latencia"], audio_correct(r)) for r in records if r["latencia"] is not None)
    n = len(records)
    times = [0.0] + [t for t, _ in timed]
    processed = [0.0] + [100 * (i + 1) / n for i in range(len(timed))]
    correct, hits = [0.0], 0
    for _, ok in timed:
        hits += ok
        correct.append(100 * hits / n)
    x_max = max(times) * 1.25 if times[-1] > 0 else 1

    fig, ax = plt.subplots(figsize=WIDE)
    ax.step(times + [x_max], processed + [processed[-1]], where="post", color=ORANGE, linewidth=2.5)
    ax.step(times + [x_max], correct + [correct[-1]], where="post", color=BLUE, linewidth=2.5)
    ax.text(x_max, processed[-1] + 1.5, f"Procesados: {pct(processed[-1] / 100)}", ha="right", va="bottom",
            fontsize=13, color=TEXT)
    ax.text(x_max, correct[-1] - 1.5, f"Bien registrados: {pct(correct[-1] / 100)}", ha="right", va="top",
            fontsize=13, color=TEXT)
    ax.plot([], [], color=ORANGE, linewidth=2.5, label="Audios procesados")
    ax.plot([], [], color=BLUE, linewidth=2.5, label="Audios bien registrados (intención, montos y categorías)")
    if GOAL_LATENCY_SECONDS <= x_max:
        ax.axvline(GOAL_LATENCY_SECONDS, color=MUTED, linestyle="--", linewidth=2)
        ax.text(GOAL_LATENCY_SECONDS, 3, " meta 10 s", color=MUTED, fontsize=12)
    else:
        within = sum(1 for t, _ in timed if t < GOAL_LATENCY_SECONDS)
        ax.text(0.99, 0.04, f"Meta < 10 s fuera del eje: {within} de {n} audios la cumplen",
                transform=ax.transAxes, ha="right", fontsize=12, color=MUTED)
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Tiempo de respuesta (segundos)")
    ax.set_ylabel("% de los audios")
    ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.12))
    ax.set_title(f"Precisión acumulada según el tiempo de respuesta — {title}")
    _note(fig, "Cada punto responde: «¿qué porcentaje de los audios ya estaba procesado (naranja) y bien "
               "registrado (azul) a los t segundos?». La distancia final entre las dos líneas son los errores.")
    fig.tight_layout()
    return _save(fig, out_dir, "03_precision_vs_tiempo")


def chart_latency(records: list[dict], title: str, out_dir: Path) -> Path:
    """Distribución del tiempo de registro con media, p50 y p95 (los valores atípicos se anotan aparte)."""
    latencies = [r["latencia"] for r in records if r["latencia"] is not None]
    mean = sum(latencies) / len(latencies)
    p50, p95 = percentile(latencies, 50), percentile(latencies, 95)
    limit = max(p95 * 2, 2.0)  # eje hasta el doble del p95, para que se vea la forma de la distribución
    shown = [t for t in latencies if t <= limit]
    outliers = [t for t in latencies if t > limit]
    fig, ax = plt.subplots(figsize=WIDE)
    ax.hist(shown, bins=20, range=(0, limit), color=BLUE, edgecolor=SURFACE, linewidth=2)
    ax.axvline(p50, color=TEXT, linestyle=":", linewidth=2, label=f"p50 (mediana): {sec(p50)}")
    ax.axvline(mean, color=TEXT, linestyle="-", linewidth=2, label=f"Media: {sec(mean)}")
    ax.axvline(p95, color=TEXT, linestyle="--", linewidth=2, label=f"p95: {sec(p95)}")
    if GOAL_LATENCY_SECONDS <= limit:
        ax.axvline(GOAL_LATENCY_SECONDS, color=MUTED, linestyle="-.", linewidth=2, label="Meta: media < 10 s")
    ax.set_xlim(0, limit)
    ax.legend(loc="upper right")
    ax.set_xlabel("Tiempo de procesamiento por audio, Whisper + LLM (segundos)")
    ax.set_ylabel("Cantidad de audios")
    ax.set_title(f"Distribución del tiempo de procesamiento — {title}")
    extra = (f" {len(outliers)} audio(s) por encima de {sec(limit)} no se dibujan (máximo {sec(max(outliers))})."
             if outliers else "")
    _note(fig, f"Meta: media < {GOAL_LATENCY_SECONDS:.0f} s.{extra} "
               "Tiempo = Whisper + LLM; no incluye la descarga desde Meta ni el envío por WhatsApp.")
    fig.tight_layout()
    return _save(fig, out_dir, "04_latencia")


def chart_breakdown(records: list[dict], title: str, out_dir: Path) -> Path:
    """Accuracy de monto, categoría e intención por hablante, por ruido y por tipo de audio (con IC 95 %)."""
    facets = [("hablante_id", "Por hablante"), ("ruido", "Por ruido"), ("tipo", "Por tipo de audio")]
    metrics = [("monto", "Monto", BLUE), ("categoria", "Categoría", ORANGE), ("intent", "Intención", AQUA)]
    widths = [len({r[col] for r in records}) for col, _ in facets]
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.75), gridspec_kw={"width_ratios": widths}, sharey=True)
    for ax, (column, facet_title) in zip(axes, facets):
        groups = sorted({r[column] for r in records})
        summaries = [summarize([r for r in records if r[column] == g], "whisper") for g in groups]
        width = 0.26
        for k, (key, label, color) in enumerate(metrics):
            xs = [i + (k - 1) * width for i in range(len(groups))]
            values = [s[key]["valor"] for s in summaries]
            keep = [i for i, v in enumerate(values) if not math.isnan(v)]
            ax.bar([xs[i] for i in keep], [values[i] * 100 for i in keep], width=width - 0.03, color=color,
                   label=label if ax is axes[0] else None,
                   yerr=_yerr([values[i] for i in keep], [summaries[i][key]["ic"] for i in keep]),
                   capsize=4, error_kw={"ecolor": TEXT, "elinewidth": 1.2})
        ax.set_xticks(range(len(groups)), [f"{g}\n(n={s['n']})" for g, s in zip(groups, summaries)])
        ax.set_title(facet_title, fontsize=16)
        ax.set_ylim(0, 110)
        ax.axhline(GOAL_AMOUNT * 100, color=MUTED, linestyle="--", linewidth=1.5)
    axes[0].set_ylabel("Accuracy (%)")
    fig.legend(loc="upper right", ncol=3, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle(f"Desglose de la precisión — {title}", fontsize=20, fontweight="bold", x=0.01, ha="left")
    _note(fig, "Barras negras: IC 95 % (Wilson). Línea punteada: meta de montos (85 %). Los grupos pequeños "
               "tienen intervalos amplios. «sin gasto» no tiene montos ni categorías: solo se mide la intención.")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(fig, out_dir, "05_desglose_hablante_ruido_tipo")


def chart_whisper_vs_literal(records: list[dict], title: str, out_dir: Path) -> Path:
    """Pipeline real vs. transcripción literal: cuánto se pierde por errores de voz."""
    w, lit = summarize(records, "whisper"), summarize(records, "literal")
    keys = [("monto", "Monto"), ("categoria", "Categoría"), ("f1", "F1 macro"), ("intent", "Intención")]
    fig, ax = plt.subplots(figsize=WIDE)
    width = 0.36
    for k, (summary, label, color) in enumerate(((w, "Con Whisper (pipeline real)", BLUE),
                                                  (lit, "Con transcripción literal", ORANGE))):
        xs = [i + (k - 0.5) * width for i in range(len(keys))]
        values = [summary[key]["valor"] for key, _ in keys]
        bars = ax.bar(xs, [v * 100 for v in values], width=width - 0.04, color=color, label=label,
                      yerr=_yerr(values, [summary[key]["ic"] for key, _ in keys]), capsize=5,
                      error_kw={"ecolor": TEXT, "elinewidth": 1.2})
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, 3, pct(value), ha="center", va="bottom",
                    fontsize=11, color=SURFACE, fontweight="bold", rotation=90)
    ax.set_xticks(range(len(keys)), [label for _, label in keys])
    ax.set_ylim(0, 110)
    ax.set_ylabel("%")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.08))
    ax.set_title(f"Efecto de la voz: Whisper vs. texto literal — {title}")
    _note(fig, f"WER de Whisper: {pct(w['wer'])}. La transcripción literal pasa lo que realmente se dijo por el "
               "mismo extractor; la diferencia entre barras es lo que se pierde por errores de reconocimiento de voz.")
    fig.tight_layout()
    return _save(fig, out_dir, "06_whisper_vs_literal")


def chart_error_origin(records: list[dict], title: str, out_dir: Path) -> Path:
    """Errores de voz vs. errores de extracción por métrica."""
    errors = pd.DataFrame(error_rows(records))
    metrics = [("monto", "Monto\n(audios)"), ("categoria", "Categoría\n(gastos)"), ("intencion", "Intención\n(audios)")]
    voice = [int(((errors["metrica"] == m) & (errors["origen"] == "voz")).sum()) if not errors.empty else 0
             for m, _ in metrics]
    extraction = [int(((errors["metrica"] == m) & (errors["origen"] == "extracción")).sum()) if not errors.empty
                  else 0 for m, _ in metrics]
    fig, ax = plt.subplots(figsize=WIDE)
    labels = [label for _, label in metrics]
    ax.barh(labels, voice, color=BLUE, edgecolor=SURFACE, linewidth=2, label="De voz (falla solo con Whisper)")
    ax.barh(labels, extraction, left=voice, color=ORANGE, edgecolor=SURFACE, linewidth=2,
            label="De extracción (falla también con el texto literal)")
    for i, (v, e) in enumerate(zip(voice, extraction)):
        if v:
            ax.text(v / 2, i, str(v), ha="center", va="center", color=SURFACE, fontsize=15, fontweight="bold")
        if e:
            ax.text(v + e / 2, i, str(e), ha="center", va="center", color=SURFACE, fontsize=15, fontweight="bold")
        ax.text(v + e + 0.1, i, f"  total {v + e}", va="center", fontsize=13, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, max([v + e for v, e in zip(voice, extraction)] + [1]) * 1.25)
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.set_xlabel("Cantidad de errores")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.12))
    ax.set_title(f"¿De dónde vienen los errores? — {title}")
    fig.tight_layout()
    return _save(fig, out_dir, "07_origen_errores")


def category_metrics(records: list[dict]) -> pd.DataFrame:
    """Precisión, recall y F1 por categoría (pipeline real)."""
    pairs = [p for r in records for p in score(r, "whisper")["pares"]]
    rows = []
    for category in CATEGORIES:
        tp = sum(1 for t, p in pairs if t == category and p == category)
        fp = sum(1 for t, p in pairs if t != category and p == category)
        fn = sum(1 for t, p in pairs if t == category and p != category)
        support = tp + fn
        if not support:
            continue
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / support
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        rows.append({"categoria": category, "precision": precision, "recall": recall, "f1": f1, "gastos": support})
    return pd.DataFrame(rows)


def chart_per_category(records: list[dict], title: str, out_dir: Path) -> Path:
    table = category_metrics(records)
    fig, ax = plt.subplots(figsize=(14, 6.75))
    width = 0.27
    for k, (key, label, color) in enumerate((("precision", "Precisión", BLUE), ("recall", "Recall", ORANGE),
                                             ("f1", "F1", AQUA))):
        xs = [i + (k - 1) * width for i in range(len(table))]
        ax.bar(xs, table[key] * 100, width=width - 0.03, color=color, label=label)
    ax.set_xticks(range(len(table)), [f"{c}\n(n={n})" for c, n in zip(table["categoria"], table["gastos"])],
                  rotation=30, ha="right", fontsize=12)
    lowest = table["f1"].min()
    ax.set_ylim(max(0, min(lowest * 100 - 15, 80)), 102)
    ax.axhline(GOAL_F1 * 100, color=MUTED, linestyle="--", linewidth=1.5, label="Meta F1 macro (80 %)")
    ax.set_ylabel("%")
    ax.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.25))
    ax.set_title(f"Precisión, recall y F1 por categoría — {title}")
    _note(fig, "Precisión: de los gastos que el sistema puso en la categoría, cuántos eran de ella. "
               "Recall: de los gastos de la categoría, cuántos encontró. F1: promedio armónico de ambos. "
               "El eje no empieza en 0 para que se vean las diferencias.")
    fig.tight_layout()
    return _save(fig, out_dir, "08_metricas_por_categoria")


def chart_wer(records: list[dict], title: str, out_dir: Path) -> Path:
    overall = summarize(records, "whisper")["wer"]
    facets = []
    for column, facet_title in (("hablante_id", "Por hablante"), ("ruido", "Por ruido")):
        groups = sorted({r[column] for r in records})
        values = [summarize([r for r in records if r[column] == g], "whisper")["wer"] for g in groups]
        counts = [sum(1 for r in records if r[column] == g) for g in groups]
        facets.append((facet_title, groups, values, counts))
    finite = [v for _, _, values, _ in facets for v in values if not math.isnan(v)] + [overall]
    top = max(max(finite) * 100 * 1.25, 1.0)  # al menos 1 % de alto, para que un WER de 0 no rompa la escala
    fig, axes = plt.subplots(1, 2, figsize=WIDE, sharey=True,
                             gridspec_kw={"width_ratios": [len(facets[0][1]), len(facets[1][1])]})
    for ax, (facet_title, groups, values, counts) in zip(axes, facets):
        bars = ax.bar([f"{g}\n(n={c})" for g, c in zip(groups, counts)], [v * 100 for v in values],
                      width=0.55, color=BLUE)
        _bar_labels(ax, bars, values, offset=top * 0.015)
        ax.axhline(overall * 100, color=MUTED, linestyle="--", linewidth=1.5,
                   label=f"WER total: {pct(overall)}" if ax is axes[0] else None)
        ax.set_title(facet_title, fontsize=16)
    axes[0].set_ylim(0, top)
    axes[0].set_ylabel("WER (%)  — menos es mejor")
    fig.legend(loc="upper right", bbox_to_anchor=(0.99, 1.0))
    fig.suptitle(f"Errores de transcripción (WER) — {title}", fontsize=20, fontweight="bold", x=0.01, ha="left")
    _note(fig, "WER = palabras mal transcritas / palabras dichas, después de normalizar (minúsculas, sin tildes "
               "ni puntuación, y los números escritos de una sola forma).")
    fig.tight_layout()
    return _save(fig, out_dir, "09_wer")


def goals_table(records: list[dict]) -> pd.DataFrame:
    s = summarize(records, "whisper")
    lat = s["latencia"]
    rows = [
        ("Precisión en captura de montos", "≥ 85 %", s["monto"]["valor"], s["monto"]["ic"], s["monto"]["valor"] >= GOAL_AMOUNT, pct),
        ("F1 macro de categoría", "≥ 80 %", s["f1"]["valor"], s["f1"]["ic"], s["f1"]["valor"] >= GOAL_F1, pct),
        ("Tiempo de procesamiento (Whisper + LLM, media)", "< 10 s", lat["media"], lat["ic"], lat["media"] < GOAL_LATENCY_SECONDS, sec),
    ]
    return pd.DataFrame([{"Meta": m, "Objetivo": o, "Resultado": f(v), "IC 95 %": f"{f(ic[0])} – {f(ic[1])}",
                          "¿Cumple?": "✓ Sí" if ok else "✗ No"} for m, o, v, ic, ok, f in rows])


def chart_goals_table(records: list[dict], title: str, out_dir: Path) -> Path:
    """La tabla «objetivo vs. resultado» como imagen, lista para una diapositiva."""
    table = goals_table(records)
    fig, ax = plt.subplots(figsize=(12, 3.4))
    ax.axis("off")
    widget = ax.table(cellText=table.values, colLabels=list(table.columns), loc="center", cellLoc="center",
                      colWidths=[0.34, 0.12, 0.14, 0.26, 0.14])
    widget.auto_set_font_size(False)
    widget.set_fontsize(15)
    widget.scale(1, 2.6)
    for (row, col), cell in widget.get_celld().items():
        cell.set_edgecolor(GRID)
        if row == 0:
            cell.set_text_props(weight="bold", color=TEXT)
            cell.set_facecolor("#f3f3f3")
        elif col == 4:
            ok = cell.get_text().get_text().startswith("✓")
            cell.set_text_props(weight="bold", color=GOOD_TEXT if ok else BAD_TEXT)
    ax.set_title(f"Objetivo vs. resultado — {title}", pad=12)
    fig.tight_layout()
    return _save(fig, out_dir, "10_tabla_objetivo_vs_resultado")


def write_tables(records: list[dict], out_dir: Path) -> list[Path]:
    """Tablas en CSV para copiar al informe."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    goals = goals_table(records)
    goals.to_csv(out_dir / "tabla_objetivo_vs_resultado.csv", index=False, encoding="utf-8-sig")
    paths.append(out_dir / "tabla_objetivo_vs_resultado.csv")
    rows = []
    for column, label in (("hablante_id", "hablante"), ("ruido", "ruido"), ("tipo", "tipo")):
        for group in sorted({r[column] for r in records}):
            s = summarize([r for r in records if r[column] == group], "whisper")
            rows.append({"desglose": label, "grupo": group, "audios": s["n"], "wer": s["wer"],
                         "acc_monto": s["monto"]["valor"], "acc_monto_ic_bajo": s["monto"]["ic"][0],
                         "acc_monto_ic_alto": s["monto"]["ic"][1], "acc_categoria": s["categoria"]["valor"],
                         "f1_macro": s["f1"]["valor"], "acc_intencion": s["intent"]["valor"],
                         "latencia_media_s": s["latencia"]["media"]})
    pd.DataFrame(rows).to_csv(out_dir / "tabla_desglose.csv", index=False, encoding="utf-8-sig")
    category_metrics(records).to_csv(out_dir / "tabla_por_categoria.csv", index=False, encoding="utf-8-sig")
    paths += [out_dir / "tabla_desglose.csv", out_dir / "tabla_por_categoria.csv"]
    return paths


# ---------------------------------------------------------------------------
# Comparativo desarrollo vs. prueba final
# ---------------------------------------------------------------------------


def chart_dev_vs_test(dev: list[dict], test: list[dict], out_dir: Path) -> Path:
    """Si la prueba final rinde parecido a desarrollo, el sistema no quedó sobreajustado a los 40 audios."""
    keys = [("monto", "Monto"), ("f1", "F1 macro"), ("categoria", "Categoría"), ("intent", "Intención")]
    fig, ax = plt.subplots(figsize=WIDE)
    width = 0.36
    for k, (records, label, color) in enumerate(((dev, NAMES["dev"], BLUE), (test, NAMES["test"], ORANGE))):
        s = summarize(records, "whisper")
        xs = [i + (k - 0.5) * width for i in range(len(keys))]
        values = [s[key]["valor"] for key, _ in keys]
        bars = ax.bar(xs, [v * 100 for v in values], width=width - 0.04, color=color, label=label,
                      yerr=_yerr(values, [s[key]["ic"] for key, _ in keys]), capsize=5,
                      error_kw={"ecolor": TEXT, "elinewidth": 1.2})
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, 3, pct(value), ha="center", va="bottom",
                    fontsize=11, color=SURFACE, fontweight="bold", rotation=90)
    ax.set_xticks(range(len(keys)), [label for _, label in keys])
    ax.set_ylim(0, 110)
    ax.set_ylabel("%")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.08))
    ax.set_title("Desarrollo vs. prueba final (pipeline real)")
    _note(fig, "Si la prueba final rinde parecido a desarrollo, el sistema generaliza y no quedó ajustado "
               "solo a los 40 audios de desarrollo. Barras negras: IC 95 %.")
    fig.tight_layout()
    return _save(fig, out_dir, "00_desarrollo_vs_prueba_final")


# ---------------------------------------------------------------------------
# Producción: mensajes reales registrados en W&B (eval/produccion.py)
# ---------------------------------------------------------------------------


def _time_panel(ax, stats: dict, goal: float, title: str) -> None:
    """Media (con IC 95 %) y p95 frente a una meta en segundos."""
    values = [stats["media"], stats["p95"]]
    ax.bar(["Media", "p95"], values, width=0.5, color=BLUE)
    low, high = stats["ic"]
    ax.errorbar([0], [stats["media"]], yerr=[[stats["media"] - low], [high - stats["media"]]], fmt="none",
                ecolor=TEXT, elinewidth=1.5, capsize=8)
    ax.axhline(goal, color=MUTED, linestyle="--", linewidth=2)
    ax.text(1.3, goal, f"meta < {goal:.0f} s", va="bottom", ha="right", fontsize=12, color=MUTED)
    for x, top, value in ((0, high, stats["media"]), (1, stats["p95"], stats["p95"])):
        ax.text(x, top + goal * 0.02, sec(value), ha="center", va="bottom", fontsize=13, color=TEXT)
    ax.set_ylim(0, goal * 1.15)
    ax.set_ylabel("segundos")
    ax.set_title(title)


def chart_prod_goals(df: pd.DataFrame, out_dir: Path) -> Path:
    stats = produccion.time_stats(produccion.measured(df))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=WIDE)
    _time_panel(ax1, stats["registro"], GOAL_REGISTRO_SECONDS, "Tiempo de registro\n(webhook → respuesta)")
    _time_panel(ax2, stats["extremo"], GOAL_EXTREMO_SECONDS, "Extremo a extremo\n(usuario envía → respuesta)")
    n = stats["registro"]["n"]
    fig.suptitle(f"Tiempos con mensajes reales frente a las metas ({n} mensajes)", fontsize=20,
                 fontweight="bold", x=0.01, ha="left")
    _note(fig, f"Cumplen la meta de registro {stats['registro']['cumplen']} de {n} mensajes y la de extremo a "
               f"extremo {stats['extremo']['cumplen']} de {stats['extremo']['n']}. Barra negra: IC 95 % de la "
               "media (bootstrap). Fuente: Weights & Biases.")
    fig.tight_layout()
    return _save(fig, out_dir, "01_tiempos_vs_meta")


def chart_prod_timeline(df: pd.DataFrame, out_dir: Path) -> Path:
    m = produccion.measured(df).reset_index(drop=True)
    x = range(1, len(m) + 1)
    fig, ax = plt.subplots(figsize=WIDE)
    ax.plot(x, m["t_extremo"], color=ORANGE, linewidth=2, marker="o", markersize=5, label="Extremo a extremo")
    ax.plot(x, m["t_total"], color=BLUE, linewidth=2, marker="o", markersize=5, label="Registro")
    for goal, name in ((GOAL_REGISTRO_SECONDS, "meta de registro"), (GOAL_EXTREMO_SECONDS, "meta de extremo a extremo")):
        ax.axhline(goal, color=MUTED, linestyle="--", linewidth=2)
        ax.text(len(m), goal, f"{name}: {goal:.0f} s", va="bottom", ha="right", fontsize=12, color=MUTED)
    ax.set_ylim(0, GOAL_EXTREMO_SECONDS * 1.12)
    ax.set_xlim(0.5, len(m) + 0.5)
    ax.set_xlabel("Mensaje (en el orden en que llegó)")
    ax.set_ylabel("segundos")
    ax.legend(loc="center right")
    ax.set_title("Tiempo de cada mensaje real")
    _note(fig, "Cada punto es un mensaje de WhatsApp. Todos quedan muy por debajo de las dos metas.")
    fig.tight_layout()
    return _save(fig, out_dir, "02_tiempo_por_mensaje")


def chart_prod_stages(df: pd.DataFrame, out_dir: Path) -> Path:
    m = produccion.measured(df)
    voz = m[m["tipo"] == "audio"]
    rows = [(name, g) for name, g in (("Texto", m[m["tipo"] == "text"]), ("Voz, 1 gasto", voz[voz["n_gastos"] == 1]),
                                      ("Voz, 2 a 5 gastos", voz[voz["n_gastos"] >= 2])) if not g.empty]
    colors = [MUTED, BLUE, ORANGE, AQUA, YELLOW]
    fig, ax = plt.subplots(figsize=WIDE)
    for i, (name, g) in enumerate(rows):
        left = 0.0
        stages = produccion.stage_means(g)
        for (stage, value), color in zip(stages.items(), colors):
            ax.barh(i, value, left=left, height=0.55, color=color, edgecolor=SURFACE, linewidth=2,
                    label=stage if i == 0 else None)
            if value >= 0.45:
                ax.text(left + value / 2, i, f"{value:.1f}".replace(".", ","), ha="center", va="center",
                        fontsize=12, color=SURFACE if color == MUTED else TEXT)
            left += value
        ax.text(left + 0.1, i, f"{sec(left)}  (n={len(g)})", va="center", fontsize=13, fontweight="bold")
    ax.set_yticks(range(len(rows)), [name for name, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, max(8.0, ax.get_xlim()[1] * 1.15))
    ax.set_xlabel("segundos (promedio)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=12)
    ax.grid(axis="y", visible=False)
    ax.set_title("A dónde se va el tiempo de cada mensaje")
    _note(fig, "Suma = tiempo de extremo a extremo. «Meta → servidor»: el viaje por Meta y ngrok. "
               "Los textos no tienen descarga ni Whisper. Números dentro de las barras: segundos.")
    fig.tight_layout()
    return _save(fig, out_dir, "03_desglose_del_tiempo")


def chart_prod_by_expenses(df: pd.DataFrame, out_dir: Path) -> Path:
    m = produccion.measured(df)
    voz = m[(m["tipo"] == "audio") & (m["n_gastos"] >= 1)]
    counts = sorted(voz["n_gastos"].astype(int).unique())
    fig, ax = plt.subplots(figsize=WIDE)
    for k in counts:
        values = voz[voz["n_gastos"] == k]["t_total"].tolist()
        jitter = [k + ((i % 7) - 3) * 0.04 for i in range(len(values))]
        ax.scatter(jitter, values, s=60, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        avg = sum(values) / len(values)
        ax.plot([k - 0.25, k + 0.25], [avg, avg], color=TEXT, linewidth=2.5, zorder=4)
        ax.text(k + 0.28, avg, f"media {sec(avg)}", ha="left", va="center", fontsize=12, color=TEXT)
        ax.text(k, 0.3, f"n={len(values)}", ha="center", fontsize=12, color=MUTED)
    ax.axhline(GOAL_REGISTRO_SECONDS, color=MUTED, linestyle="--", linewidth=2)
    ax.text(counts[-1] + 0.4, GOAL_REGISTRO_SECONDS, "meta < 10 s", va="bottom", ha="right", fontsize=12, color=MUTED)
    ax.set_xticks(counts, [f"{k} gasto{'s' if k > 1 else ''}" for k in counts])
    ax.set_xlim(counts[0] - 0.5, counts[-1] + 0.9)
    ax.set_ylim(0, GOAL_REGISTRO_SECONDS * 1.15)
    ax.set_ylabel("Tiempo de registro (segundos)")
    ax.set_title("Tiempo de registro según cuántos gastos trae la nota de voz")
    _note(fig, "Cada punto es una nota de voz; la raya negra es la media del grupo. Decir varios gastos en un "
               "solo audio agrega menos de un segundo.")
    fig.tight_layout()
    return _save(fig, out_dir, "04_tiempo_segun_gastos")


def _horizontal_counts(series: pd.Series, title: str, xlabel: str, note: str, out_dir: Path, name: str) -> Path:
    total = int(series.sum())
    fig, ax = plt.subplots(figsize=WIDE)
    bars = ax.barh(range(len(series)), series.values, height=0.6, color=BLUE)
    for bar, value in zip(bars, series.values):
        ax.text(bar.get_width() + total * 0.005, bar.get_y() + bar.get_height() / 2,
                f"{value} ({value / total * 100:.0f} %)".replace(".", ","), va="center", fontsize=13)
    ax.set_yticks(range(len(series)), series.index)
    ax.invert_yaxis()
    ax.set_xlim(0, series.max() * 1.2)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    _note(fig, note)
    fig.tight_layout()
    return _save(fig, out_dir, name)


def chart_prod_actions(df: pd.DataFrame, out_dir: Path) -> Path:
    m = produccion.measured(df)
    return _horizontal_counts(
        produccion.action_counts(m), f"Qué respondió el bot ({len(m)} mensajes reales)", "Mensajes",
        "Si el monto o la categoría son dudosos, el bot pregunta antes de guardar (regla de «todo o nada»).",
        out_dir, "05_respuesta_del_bot")


def chart_prod_categories(df: pd.DataFrame, out_dir: Path) -> Path:
    counts = produccion.category_counts(produccion.measured(df))
    return _horizontal_counts(
        counts, f"Gastos guardados por categoría ({int(counts.sum())} gastos)", "Gastos",
        "Uso en producción con datos ficticios; no mide precisión (no hay etiqueta correcta en producción).",
        out_dir, "06_gastos_por_categoria")


PRODUCTION_CHARTS = (chart_prod_goals, chart_prod_timeline, chart_prod_stages, chart_prod_by_expenses,
                     chart_prod_actions, chart_prod_categories)


def chart_summary(test: list[dict], production: pd.DataFrame, out_dir: Path) -> Path:
    """Una diapositiva: las 4 metas del proyecto (calidad con los 110 audios; tiempos con mensajes reales)."""
    s = summarize(test, "whisper")
    times = produccion.time_stats(produccion.measured(production))
    fig, axes = plt.subplots(1, 4, figsize=WIDE)
    panels = [
        ("Montos", s["monto"]["valor"] * 100, s["monto"]["ic"], GOAL_AMOUNT * 100, "≥", "%", pct),
        ("F1 categoría", s["f1"]["valor"] * 100, s["f1"]["ic"], GOAL_F1 * 100, "≥", "%", pct),
        ("Registro", times["registro"]["media"], times["registro"]["ic"], GOAL_REGISTRO_SECONDS, "<", "s", sec),
        ("Extremo a extremo", times["extremo"]["media"], times["extremo"]["ic"], GOAL_EXTREMO_SECONDS, "<", "s", sec),
    ]
    met = 0
    for ax, (label, value, ic, goal, sign, unit, fmt) in zip(axes, panels):
        is_pct = unit == "%"
        low, high = (ic[0] * 100, ic[1] * 100) if is_pct else ic
        ok = value >= goal if sign == "≥" else value < goal
        met += ok
        ax.bar([0], [value], width=0.6, color=BLUE, yerr=[[value - low], [high - value]], capsize=8,
               error_kw={"ecolor": TEXT, "elinewidth": 1.5})
        ax.axhline(goal, color=MUTED, linestyle="--", linewidth=2)
        ax.text(0, value * 0.5, fmt(value / 100 if is_pct else value), ha="center", va="center", fontsize=15,
                fontweight="bold", color=SURFACE)
        ax.set_ylim(0, 105 if is_pct else goal * 1.2)
        ax.set_xticks([])
        ax.set_ylabel("%" if is_pct else "segundos")
        ax.set_title(f"{label}\nmeta {sign} {goal:.0f} {unit}", fontsize=14)
        ax.text(0.5, -0.08, "✓ Cumple" if ok else "✗ No cumple", transform=ax.transAxes, ha="center", va="top",
                fontsize=14, fontweight="bold", color=GOOD_TEXT if ok else BAD_TEXT)
    fig.suptitle(f"FinIA: {met} de 4 metas cumplidas", fontsize=20, fontweight="bold", x=0.01, ha="left")
    _note(fig, f"Montos y F1: {len(test)} audios de prueba final (Whisper + LLM). Tiempos: media de "
               f"{times['registro']['n']} mensajes reales por WhatsApp (W&B). Línea punteada: meta. Barras negras: IC 95 %.")
    fig.tight_layout()
    return _save(fig, out_dir, "resumen_metas")


def generate_production(out_root: Path) -> list[Path]:
    df = produccion.load_messages()
    if df is None:
        return []
    paths = [chart(df, out_root / "produccion") for chart in PRODUCTION_CHARTS]
    if (RESULTS_DIR / "test" / "registros.json").exists():
        paths.append(chart_summary(load_records("test"), df, out_root))
    return paths


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------

CHARTS = (chart_goals, chart_confusion, chart_accuracy_vs_time, chart_latency, chart_breakdown,
          chart_whisper_vs_literal, chart_error_origin, chart_per_category, chart_wer, chart_goals_table)


def generate(conjunto: str, out_root: Path) -> list[Path]:
    records = load_records(conjunto)
    out_dir = out_root / conjunto
    paths = [chart(records, NAMES[conjunto], out_dir) for chart in CHARTS]
    return paths + write_tables(records, out_dir)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Genera las gráficas de la evaluación de FinIA.")
    parser.add_argument("--conjunto", choices=["dev", "test", "ambos"], default="ambos")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    available = [c for c in ("dev", "test") if (RESULTS_DIR / c / "registros.json").exists()]
    wanted = available if args.conjunto == "ambos" else [args.conjunto]
    if not wanted:
        raise SystemExit("No hay resultados todavía. Corre primero: python eval/run_eval.py")
    out_root = RESULTS_DIR / "graficas"
    paths: list[Path] = []
    for conjunto in wanted:
        paths += generate(conjunto, out_root)
    if {"dev", "test"} <= set(available) and args.conjunto == "ambos":
        paths.append(chart_dev_vs_test(load_records("dev"), load_records("test"), out_root))
    if args.conjunto == "ambos":
        paths += generate_production(out_root)
    print(f"Se generaron {len(paths)} archivos en {out_root.relative_to(ROOT)}:")
    for path in paths:
        print("  ", path.relative_to(out_root))


if __name__ == "__main__":
    main()
