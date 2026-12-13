"""Prueba de humo de eval/graficas.py: con datos inventados, cada gráfica y cada tabla se genera sin errores."""

from pathlib import Path

from eval import graficas


def _record(audio_id: str, hablante: str, ruido: str, montos, categorias, intent, gastos, latencia: float) -> dict:
    pred = {"intent": intent, "gastos": gastos, "accion": "guardar_gasto", "t_llm": 0.5}
    return {"audio_id": audio_id, "conjunto": "dev", "hablante_id": hablante, "ruido": ruido,
            "tipo": "un gasto" if montos else "sin gasto", "texto_hablado": "pagué dos mil del bus",
            "transcripcion": "pagué 2000 del bus", "stt_error": None, "latencia": latencia, "montos": montos,
            "categorias": categorias, "intent": intent, "whisper": pred, "literal": pred}


def test_every_chart_and_table_is_written(tmp_path: Path) -> None:
    records = [
        _record("A001", "H1", "no", [2000], ["Transporte"], "registrar_gasto", [[2000, "Transporte"]], 0.9),
        _record("A002", "H2", "bus", [5000], ["Ocio"], "registrar_gasto", [[5000, "Mercado"]], 1.1),
        _record("A003", "H1", "calle", [], [], "ayuda", [], 0.8),
        _record("A004", "H2", "no", [3000], ["Salud"], "registrar_gasto", [], 12.0),
    ]
    paths = [chart(records, "Prueba", tmp_path) for chart in graficas.CHARTS]
    paths += graficas.write_tables(records, tmp_path)
    paths.append(graficas.chart_dev_vs_test(records, records, tmp_path))
    assert len(paths) == len(graficas.CHARTS) + 4
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)


def test_audio_correct_requires_intent_amounts_and_categories() -> None:
    ok = _record("A1", "H1", "no", [2000], ["Transporte"], "registrar_gasto", [[2000, "Transporte"]], 1.0)
    wrong_category = _record("A2", "H1", "no", [2000], ["Transporte"], "registrar_gasto", [[2000, "Ocio"]], 1.0)
    assert graficas.audio_correct(ok)
    assert not graficas.audio_correct(wrong_category)
