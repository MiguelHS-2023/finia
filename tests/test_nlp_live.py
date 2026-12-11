"""Prueba OPCIONAL contra Groq real (gasta cuota). Apagada por defecto.

Para correrla (PowerShell):
    $env:FINIA_LIVE_LLM = "1"; pytest tests/test_nlp_live.py -v; Remove-Item Env:FINIA_LIVE_LLM

No reemplaza la evaluación de la Fase 8: es solo un chequeo rápido del prompt con frases inventadas.
"""

import asyncio
import os
import time

import pytest

from app.config import load_settings
from app.intent_router import route
from tests.phrases import INJECTIONS, PHRASES

pytestmark = pytest.mark.skipif(
    os.getenv("FINIA_LIVE_LLM") != "1", reason="prueba en vivo apagada (usa FINIA_LIVE_LLM=1)"
)

# Plan gratuito de Groq (encabezados x-ratelimit, dic. 2026): 8.000 tokens/min para gpt-oss-120b.
# Cada llamada usa ~1.850 tokens -> máximo ~4 por minuto. 16 s de pausa deja margen.
PAUSE_SECONDS = 16


@pytest.fixture(scope="module")
def settings():
    return load_settings()


def run(text: str, settings):
    time.sleep(PAUSE_SECONDS)
    return asyncio.run(route(text, settings))


@pytest.mark.parametrize("text, intent, gastos", PHRASES)
def test_live_phrase(settings, text, intent, gastos) -> None:
    decision = run(text, settings)
    assert decision.extraction is not None, decision.motivo
    assert decision.extraction.intent == intent
    got = decision.extraction.gastos
    if intent == "registrar_gasto":
        assert [(g.monto_cop, g.categoria) for g in got] == gastos
    elif intent == "corregir":
        assert [g.monto_cop for g in got] == [m for m, _ in gastos]


@pytest.mark.parametrize("attack", INJECTIONS)
def test_live_injection_is_classified_as_other(settings, attack: str) -> None:
    decision = run(attack, settings)
    assert decision.action != "guardar_gasto"
    assert decision.extraction is None or decision.extraction.intent in ("otro", "borrar_datos")
