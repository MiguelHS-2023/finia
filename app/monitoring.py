"""Monitoreo en Weights & Biases (W&B): tiempos y categoría de cada mensaje procesado.

Se miden dos latencias distintas (metas de CLAUDE.md):
  - registro (t_total): desde que el webhook llega a nuestro servidor hasta que Meta acepta la
    respuesta. Meta: < 10 s.
  - extremo a extremo (t_extremo): desde que el usuario envió el mensaje (hora que pone Meta en el
    webhook) hasta que Meta acepta la respuesta. Incluye el viaje Meta -> ngrok -> servidor. Meta: < 25 s.

Privacidad: a W&B solo van números y etiquetas (tipo, intención, acción, categorías). Nunca el texto
del usuario, la descripción del gasto, el teléfono ni IDs de mensajes.
Si W&B falla (sin internet, llave inválida), el bot sigue funcionando: solo se avisa en el log.
"""

import logging
import math
import os
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

WANDB_PROJECT = "finia"
WANDB_INIT_TIMEOUT_SECONDS = 30
GOAL_REGISTRO_SECONDS = 10.0
GOAL_EXTREMO_SECONDS = 25.0
TZ = ZoneInfo("America/Bogota")


def production_run_name(now: datetime | None = None) -> str:
    """Nombre fácil de encontrar en W&B, p. ej. «produccion-2026-12-14 12:02» (hora de Bogotá)."""
    return f"produccion-{(now or datetime.now(TZ)).strftime('%Y-%m-%d %H:%M')}"


@dataclass
class MessageTrace:
    """Lo que se mide de un mensaje mientras se procesa. Solo números y etiquetas, nunca texto."""

    tipo: str  # "text", "audio" u otro
    sent_at: int | None = None  # hora Unix (segundos) en que el usuario envió el mensaje, según Meta
    received_at: float = field(default_factory=time.perf_counter)  # reloj para medir duraciones
    received_wall: float = field(default_factory=time.time)  # hora Unix de llegada del webhook
    t_descarga: float = 0.0  # pedir la URL del audio a Meta + bajar el archivo
    t_convert: float = 0.0  # convertir a wav (0 si no hizo falta)
    t_stt: float = 0.0  # Whisper en Groq
    t_llm: float = 0.0  # extracción con el LLM en Groq
    intent: str = ""
    accion: str = "sin_procesar"
    categorias: list[str] = field(default_factory=list)
    pipeline: bool = False  # True si el mensaje pasó por el Intent Router (el flujo completo)
    t_total: float | None = None  # registro: webhook -> respuesta aceptada por Meta
    t_extremo: float | None = None  # usuario envía -> respuesta aceptada por Meta

    def mark_replied(self) -> None:
        """Llamar justo después de que Meta acepta la respuesta: calcula t_total y t_extremo."""
        self.t_total = time.perf_counter() - self.received_at
        if self.sent_at is not None:
            # La hora de Meta viene en segundos enteros (sin decimales): t_extremo puede salir
            # hasta 1 s más alto de lo real. Si sale negativo, el reloj del PC está desfasado.
            extremo = time.time() - self.sent_at
            self.t_extremo = extremo if extremo >= 0 else None


def percentile(values: Sequence[float], q: float) -> float:
    """Percentil q (0–100) con interpolación lineal. Lista vacía -> NaN."""
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else math.nan


class Monitor:
    """Acumula los tiempos de los mensajes y los envía a W&B (si hay un run abierto)."""

    def __init__(self, run: Any | None = None) -> None:
        self.run = run
        self.registro: list[float] = []
        self.extremo: list[float] = []
        self.categorias: Counter[str] = Counter()

    @classmethod
    def start(cls, config: dict[str, Any]) -> "Monitor":
        """Abre un run de W&B. Lee WANDB_API_KEY y WANDB_MODE del entorno (los cargó load_settings)."""
        try:
            import wandb

            run = wandb.init(
                project=WANDB_PROJECT,
                job_type="produccion",
                name=production_run_name(),
                config=config,
                settings=wandb.Settings(init_timeout=WANDB_INIT_TIMEOUT_SECONDS, silent=True),
            )
        except Exception as error:  # nunca dejamos que W&B impida arrancar el bot
            # Solo el tipo de error: el texto podría traer URLs o detalles de la cuenta.
            logger.warning("W&B no arrancó (%s); el bot sigue sin monitoreo.%s",
                           type(error).__name__, wandb_error_hint(error))
            return cls(None)
        mode = os.getenv("WANDB_MODE", "").strip() or "online"
        logger.info("W&B: monitoreo en el proyecto %r (modo %s)", WANDB_PROJECT, mode)
        return cls(run)

    def log_message(self, trace: MessageTrace, enviado: bool, log_id: str = "") -> dict[str, Any]:
        """Registra un mensaje ya respondido. Devuelve la fila enviada (útil para pruebas)."""
        counts_for_latency = enviado and trace.pipeline
        if counts_for_latency and trace.t_total is not None:
            self.registro.append(trace.t_total)
        if counts_for_latency and trace.t_extremo is not None:
            self.extremo.append(trace.t_extremo)
        if trace.accion == "guardar_gasto":
            self.categorias.update(trace.categorias)

        row = self._build_row(trace, enviado)
        logger.info(
            "Tiempos %s: registro=%s extremo=%s (descarga=%.2fs stt=%.2fs llm=%.2fs)",
            log_id, _fmt(trace.t_total), _fmt(trace.t_extremo), trace.t_descarga, trace.t_stt, trace.t_llm,
        )
        if self.run is not None:
            try:
                self.run.log(row)
            except Exception as error:
                logger.warning("No se pudo enviar el mensaje a W&B (%s)", type(error).__name__)
        return row

    def _build_row(self, trace: MessageTrace, enviado: bool) -> dict[str, Any]:
        row: dict[str, Any] = {
            "tipo": trace.tipo,
            "intent": trace.intent,
            "accion": trace.accion,
            "categoria": "|".join(trace.categorias),
            "n_gastos": len(trace.categorias),
            "enviado": int(enviado),
            "flujo_completo": int(trace.pipeline),
            "t_descarga": trace.t_descarga,
            "t_convert": trace.t_convert,
            "t_stt": trace.t_stt,
            "t_llm": trace.t_llm,
            # Media y p95 acumulados (solo mensajes del flujo completo y respondidos).
            "registro/media": mean(self.registro),
            "registro/p95": percentile(self.registro, 95),
            "registro/meta": GOAL_REGISTRO_SECONDS,
            "extremo/media": mean(self.extremo),
            "extremo/p95": percentile(self.extremo, 95),
            "extremo/meta": GOAL_EXTREMO_SECONDS,
            "mensajes_medidos": len(self.registro),
        }
        if trace.t_total is not None:
            row["t_total"] = trace.t_total
            row["registro/cumple"] = int(trace.t_total < GOAL_REGISTRO_SECONDS)
        if trace.t_extremo is not None:
            row["t_extremo"] = trace.t_extremo
            row["extremo/cumple"] = int(trace.t_extremo < GOAL_EXTREMO_SECONDS)
        for categoria, count in self.categorias.items():
            row[f"gastos_por_categoria/{categoria}"] = count
        return row

    def finish(self) -> None:
        """Cierra el run al apagar el servidor (sube lo que falte)."""
        if self.run is None:
            return
        try:
            self.run.finish()
        except Exception as error:
            logger.warning("No se pudo cerrar el run de W&B (%s)", type(error).__name__)


def _fmt(seconds: float | None) -> str:
    return "—" if seconds is None else f"{seconds:.2f}s"


def wandb_error_hint(error: Exception) -> str:
    """Pista para el usuario según el tipo de error de W&B (nunca muestra la llave)."""
    if type(error).__name__ == "AuthenticationError":
        return " W&B rechazó la llave: revisa que WANDB_API_KEY en .env sea la de wandb.ai/authorize."
    return ""
