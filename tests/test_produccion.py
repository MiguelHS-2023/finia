"""Pruebas de eval/produccion.py y de las gráficas y el reporte de producción, con mensajes inventados (sin W&B)."""

from pathlib import Path

import pandas as pd
import pytest

from eval import graficas, produccion, run_eval


def _msg(step: int, tipo: str, accion: str, categorias: list[str], t_total: float, t_extremo: float,
         enviado: int = 1, flujo: int = 1) -> dict:
    audio = tipo == "audio"
    return {"_step": step, "tipo": tipo, "intent": "registrar_gasto", "accion": accion,
            "categoria": "|".join(categorias) or None, "n_gastos": len(categorias), "enviado": enviado,
            "flujo_completo": flujo, "t_descarga": 1.0 if audio else 0.0, "t_convert": 0.0,
            "t_stt": 0.5 if audio else 0.0, "t_llm": 0.8, "t_total": t_total, "t_extremo": t_extremo}


@pytest.fixture
def messages() -> pd.DataFrame:
    return pd.DataFrame([
        _msg(0, "audio", "guardar_gasto", ["Transporte"], 4.0, 6.0),
        _msg(1, "audio", "guardar_gasto", ["Comida y antojos", "Transporte"], 5.0, 7.5),
        _msg(2, "text", "confirmar_monto", ["Salud"], 2.0, 3.0),
        _msg(3, "text", "consentimiento", [], 0.3, 1.0, flujo=0),  # no cuenta: no pasó por el flujo
        _msg(4, "audio", "guardar_gasto", ["Ocio"], 9.0, 9.5, enviado=0),  # no cuenta: no se envió
    ])


def test_only_full_and_sent_messages_count(messages: pd.DataFrame) -> None:
    assert list(produccion.measured(messages)["_step"]) == [0, 1, 2]


def test_time_stats_against_goals(messages: pd.DataFrame) -> None:
    s = produccion.time_stats(produccion.measured(messages))
    assert s["registro"]["n"] == 3
    assert s["registro"]["media"] == pytest.approx(11 / 3)
    assert s["registro"]["max"] == 5.0 and s["registro"]["cumplen"] == 3
    assert s["extremo"]["media"] == pytest.approx(5.5)
    low, high = s["registro"]["ic"]
    assert low <= s["registro"]["media"] <= high


def test_stage_means_add_up_to_end_to_end(messages: pd.DataFrame) -> None:
    voz = produccion.measured(messages).query("tipo == 'audio'")
    stages = produccion.stage_means(voz)
    assert sum(stages.values()) == pytest.approx(voz["t_extremo"].mean())
    assert stages["Meta → servidor"] == pytest.approx(2.25)


def test_categories_count_each_saved_expense(messages: pd.DataFrame) -> None:
    counts = produccion.category_counts(produccion.measured(messages))
    assert counts["Transporte"] == 2 and counts["Comida y antojos"] == 1
    assert "Salud" not in counts  # no se guardó: el bot pidió confirmar


def test_replace_block_is_idempotent() -> None:
    text = "# Título\n\n## Objetivo vs. resultado\n\ntabla\n"
    once = produccion.replace_block(text, "resumen", "## Resumen\nv1", "## Objetivo vs. resultado")
    twice = produccion.replace_block(once, "resumen", "## Resumen\nv2", "## Objetivo vs. resultado")
    assert once.index("## Resumen") < once.index("## Objetivo")
    assert twice.count("<!-- inicio:resumen -->") == 1
    assert "v2" in twice and "v1" not in twice


def test_production_section_has_goals_and_no_free_text(messages: pd.DataFrame) -> None:
    section = produccion.production_section(messages, {"nombre": "produccion-prueba"})
    assert "## Monitoreo en producción (W&B)" in section
    assert "Cumplen la meta de registro (< 10 s): 3 de 3" in section
    assert "Voz con 2 a 5 gastos" in section


def test_columns_whitelist_has_no_text_fields() -> None:
    assert not {"texto", "text", "descripcion", "telefono", "phone", "message_id"} & set(produccion.COLUMNS)


def test_final_report_gets_summary_and_production(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                  messages: pd.DataFrame) -> None:
    from tests.test_graficas import _record
    records = [_record("A001", "H1", "no", [2000], ["Transporte"], "registrar_gasto", [[2000, "Transporte"]], 0.9)]
    report = tmp_path / "reporte.md"
    report.write_text("# Evaluación\n\n## Objetivo vs. resultado\n\nx\n\n## Limitaciones\n\n- y\n", encoding="utf-8")
    monkeypatch.setattr(produccion, "load_messages", lambda: messages)
    monkeypatch.setattr(produccion, "load_run_info", lambda: {"nombre": "produccion-prueba"})
    run_eval.update_final_report(records, report)
    run_eval.update_final_report(records, report)  # repetir no duplica
    text = report.read_text(encoding="utf-8")
    assert text.count("## Resumen de las metas del proyecto") == 1
    assert text.count("## Monitoreo en producción (W&B)") == 1
    assert text.index("## Resumen de las metas") < text.index("## Objetivo") < text.index("## Monitoreo") \
        < text.index("## Limitaciones")
    assert "Tiempo de registro (media)" in text and "3 mensajes reales" in text


def test_final_summary_without_production_says_pending() -> None:
    from tests.test_graficas import _record
    records = [_record("A001", "H1", "no", [2000], ["Transporte"], "registrar_gasto", [[2000, "Transporte"]], 0.9)]
    assert "python eval/produccion.py" in run_eval.final_summary(records, None)


def test_every_production_chart_is_written(tmp_path: Path, messages: pd.DataFrame) -> None:
    from tests.test_graficas import _record
    paths = [chart(messages, tmp_path) for chart in graficas.PRODUCTION_CHARTS]
    records = [_record("A001", "H1", "no", [2000], ["Transporte"], "registrar_gasto", [[2000, "Transporte"]], 0.9)]
    paths.append(graficas.chart_summary(records, messages, tmp_path))
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
