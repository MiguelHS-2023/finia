"""Pruebas de eval/run_eval.py sin red: métricas, origen de errores, reporte, caché y la protección del conjunto test."""

import asyncio
from pathlib import Path

import pytest

from app.nlp import Expense, Extraction, LlmResult
from eval import run_eval
from eval.metrics import NO_MATCH


def _pred(intent: str, gastos: list[tuple[int | None, str | None]], accion: str = "guardar_gasto") -> dict:
    return {"intent": intent, "gastos": gastos, "accion": accion, "t_llm": 1.0}


def _record(audio_id: str, montos, categorias, intent, whisper: dict, literal: dict, **extra) -> dict:
    base = {
        "audio_id": audio_id, "conjunto": "dev", "hablante_id": "H1", "ruido": "no", "tipo": "un gasto",
        "texto_hablado": "pagué dos mil seiscientos del pasaje", "transcripcion": "pagué 2.600 del pasaje",
        "stt_error": None, "latencia": 2.0, "montos": montos, "categorias": categorias, "intent": intent,
        "whisper": whisper, "literal": literal,
    }
    return {**base, **extra}


@pytest.fixture
def records() -> list[dict]:
    ok = _pred("registrar_gasto", [(2600, "Transporte")])
    return [
        # 1) todo bien
        _record("A001", [2600], ["Transporte"], "registrar_gasto", ok, ok),
        # 2) error de voz: Whisper oyó mal el monto, con el texto literal acierta
        _record("A002", [3000], ["Transporte"], "registrar_gasto",
                _pred("registrar_gasto", [(13000, "Transporte")], "confirmar_monto"),
                _pred("registrar_gasto", [(3000, "Transporte")]), hablante_id="H2", ruido="bus"),
        # 3) error de extracción: categoría mal con ambos textos
        _record("A003", [12000], ["Deudas y fiado"], "registrar_gasto",
                _pred("registrar_gasto", [(12000, "Mercado")]), _pred("registrar_gasto", [(12000, "Mercado")])),
        # 4) consulta bien reconocida (sin montos)
        _record("A004", [], [], "consultar_acumulado", _pred("consultar_acumulado", [], "consultar_acumulado"),
                _pred("consultar_acumulado", [], "consultar_acumulado"), tipo="sin gasto"),
    ]


def test_summarize_counts_hits_per_metric(records: list[dict]) -> None:
    s = run_eval.summarize(records, "whisper")
    assert (s["monto"]["k"], s["monto"]["n"]) == (2, 3)  # A002 falla; A004 no tiene monto
    assert (s["categoria"]["k"], s["categoria"]["n"]) == (1, 3)  # A002 sin pareja, A003 mal
    assert (s["intent"]["k"], s["intent"]["n"]) == (4, 4)
    assert (s["guardado_directo"]["k"], s["guardado_directo"]["n"]) == (2, 3)
    assert s["latencia"]["media"] == pytest.approx(2.0)
    assert s["wer"] == pytest.approx(0.0)  # «2.600» y «dos mil seiscientos» cuentan igual


def test_literal_path_has_no_voice_errors(records: list[dict]) -> None:
    s = run_eval.summarize(records, "literal")
    assert (s["monto"]["k"], s["monto"]["n"]) == (3, 3)
    assert "wer" not in s


def test_error_rows_mark_voice_vs_extraction(records: list[dict]) -> None:
    errors = {(e["audio_id"], e["metrica"]): e for e in run_eval.error_rows(records)}
    assert errors[("A002", "monto")]["origen"] == "voz"
    assert errors[("A002", "categoria")]["predicho_whisper"] == NO_MATCH
    assert errors[("A002", "categoria")]["origen"] == "voz"
    assert errors[("A003", "categoria")]["origen"] == "extracción"
    assert ("A001", "monto") not in errors and ("A004", "intencion") not in errors


def test_confusion_table_rows_are_expected_categories(records: list[dict]) -> None:
    table = run_eval.confusion_table(records)
    assert table.loc["Transporte", "Transporte"] == 1
    assert table.loc["Transporte", NO_MATCH] == 1
    assert table.loc["Deudas y fiado", "Mercado"] == 1
    assert int(table.values.sum()) == 3


def test_build_report_has_goals_breakdown_and_error_origin(records: list[dict]) -> None:
    report = run_eval.build_report(records, "dev", partial=False, api_calls={"stt": 0, "llm": 0})
    for heading in ("## Objetivo vs. resultado", "### Por hablante", "### Por ruido", "### Por tipo de audio",
                    "## Origen de los errores", "## Limitaciones"):
        assert heading in report
    assert "| Precisión en captura de montos | ≥ 85 % | 66,7 %" in report
    assert "| Monto (audios) | 1 | 1 | 0 |" in report


def test_load_ground_truth_parses_multi_expense_rows(tmp_path: Path) -> None:
    csv = tmp_path / "gt.csv"
    csv.write_text(
        "audio_id,archivo,hablante_id,ruido,conjunto,texto_hablado,monto_cop,categoria,intent\n"
        'A021,A021.ogg,H1,no,dev,"pasaje y empanada",2600|2000,Transporte|Comida y antojos,registrar_gasto\n'
        "A036,A036.ogg,H2,no,dev,eran seis mil,6000,,corregir\n"
        "A040,A040.ogg,H2,calle,dev,cuéntame un chiste,,,otro\n",
        encoding="utf-8",
    )
    df = run_eval.load_ground_truth(csv)
    assert df.loc[0, "montos"] == [2600, 2000] and df.loc[0, "tipo"] == "varios gastos"
    assert df.loc[1, "categorias"] == [] and df.loc[1, "tipo"] == "corrección"
    assert df.loc[2, "montos"] == [] and df.loc[2, "tipo"] == "sin gasto"


def test_real_ground_truth_loads_150_rows() -> None:
    df = run_eval.load_ground_truth()
    assert len(df) == 150
    assert df["conjunto"].value_counts().to_dict() == {"test": 110, "dev": 40}


def test_route_text_uses_router_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_settings) -> None:
    calls: list[str] = []

    async def fake_extract(clean_text, settings, client):
        calls.append(clean_text)
        extraction = Extraction(intent="registrar_gasto",
                                gastos=[Expense(monto_cop=2600, categoria="Transporte", descripcion="pasaje")])
        return LlmResult(extraction, 0.5)

    monkeypatch.setattr(run_eval, "extract", fake_extract)

    async def go() -> tuple:
        ctx = run_eval.Context(fake_settings, None, run_eval.RateLimiter(100), run_eval.RateLimiter(100),
                               run_eval.JsonlCache(tmp_path / "stt.jsonl"), run_eval.JsonlCache(tmp_path / "llm.jsonl"))
        first = await run_eval.route_text("Pagué dos mil seiscientos del pasaje", ctx)
        second = await run_eval.route_text("Pagué dos mil seiscientos del pasaje", ctx)
        return first, second, ctx

    first, second, ctx = asyncio.run(go())
    assert first.action == "guardar_gasto"  # el parser también ve 2.600: LLM y parser coinciden
    assert second.action == "guardar_gasto"
    assert len(calls) == 1 and ctx.api_calls["llm"] == 1  # la segunda vez sale de la caché
    reloaded = run_eval.JsonlCache(tmp_path / "llm.jsonl")
    assert len(reloaded.data) == 1


def test_route_text_retries_after_rate_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_settings) -> None:
    responses = [LlmResult(None, 0.1, "HTTP 429"),
                 LlmResult(Extraction(intent="ayuda", gastos=[]), 0.3)]

    async def fake_extract(clean_text, settings, client):
        return responses.pop(0)

    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(run_eval, "extract", fake_extract)
    monkeypatch.setattr(run_eval.asyncio, "sleep", no_sleep)

    async def go():
        ctx = run_eval.Context(fake_settings, None, run_eval.RateLimiter(100), run_eval.RateLimiter(100),
                               run_eval.JsonlCache(tmp_path / "stt.jsonl"), run_eval.JsonlCache(tmp_path / "llm.jsonl"))
        return await run_eval.route_text("¿cómo te uso?", ctx)

    assert asyncio.run(go()).action == "ayuda"


def test_test_set_requires_explicit_confirmation() -> None:
    with pytest.raises(SystemExit, match="--confirmo-prueba-final"):
        run_eval.main(["--conjunto", "test"])


# --- Weights & Biases (Fase 9) ---

def test_wandb_metrics_flat_with_goals(records: list[dict]) -> None:
    metrics = run_eval.wandb_metrics(records)
    assert metrics["audios"] == len(records)
    for key in ("whisper/monto", "whisper/f1_macro", "whisper/wer", "literal/monto",
                "procesamiento/media", "procesamiento/p95", "cumple/monto", "cumple/f1"):
        assert key in metrics
    assert all(isinstance(v, (int, float)) for v in metrics.values())


def test_confusion_indices_match_classes(records: list[dict]) -> None:
    y_true, y_pred = run_eval.confusion_indices(records)
    assert len(y_true) == len(y_pred) > 0
    classes = run_eval.CONFUSION_CLASSES
    assert all(0 <= i < len(classes) for i in y_true + y_pred)
    assert NO_MATCH in classes


def test_log_to_wandb_builds_panels_offline(records: list[dict], monkeypatch: pytest.MonkeyPatch,
                                            tmp_path: Path) -> None:
    import wandb
    monkeypatch.setenv("WANDB_MODE", "disabled")  # arma tablas y gráficos sin enviar nada
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    logged: dict = {}
    real_init = wandb.init

    def spy_init(**kwargs):
        run = real_init(**kwargs)
        monkeypatch.setattr(run, "log", lambda data, **kw: logged.update(data))
        return run

    monkeypatch.setattr(wandb, "init", spy_init)
    run_eval.log_to_wandb(records, "dev", partial=True)
    assert {"panel/procesamiento_media_p95", "panel/matriz_confusion", "panel/procesamiento_histograma",
            "tablas/errores", "tablas/matriz_confusion", "tablas/desglose"} <= set(logged)


def test_log_to_wandb_failure_does_not_crash(records: list[dict], monkeypatch: pytest.MonkeyPatch) -> None:
    import wandb

    def broken_init(**kwargs):
        raise RuntimeError("sin internet")

    monkeypatch.setattr(wandb, "init", broken_init)
    assert run_eval.log_to_wandb(records, "dev", partial=False) is None


def test_wandb_flags_are_exclusive() -> None:
    assert run_eval.parse_args(["--solo-wandb"]).solo_wandb
    with pytest.raises(SystemExit):
        run_eval.parse_args(["--solo-wandb", "--sin-wandb"])


def test_solo_wandb_uploads_saved_test_results_without_confirmation(monkeypatch: pytest.MonkeyPatch,
                                                                    records: list[dict]) -> None:
    uploaded = []
    monkeypatch.setattr(run_eval, "load_settings", lambda: None)
    monkeypatch.setattr(run_eval, "load_saved_records", lambda conjunto: records)
    monkeypatch.setattr(run_eval, "log_to_wandb", lambda recs, conjunto, partial: uploaded.append(conjunto))
    run_eval.main(["--conjunto", "test", "--solo-wandb"])  # no llama a Groq, así que no pide confirmación
    assert uploaded == ["test"]


def test_processing_time_is_never_compared_with_a_goal(records: list[dict]) -> None:
    """El tiempo de los audios (solo Whisper + LLM) no es el tiempo de registro: no lleva meta ni «Cumple»."""
    report = run_eval.build_report(records, "dev", partial=False, api_calls={"stt": 0, "llm": 0})
    goals = report.split("## Objetivo vs. resultado")[1].split("## Todas las métricas")[0]
    assert "procesamiento" not in goals.lower().split("las metas de tiempo")[0]
    assert "< 10 s" not in goals.split("Las metas de tiempo")[0]
    assert not any(key.startswith("cumple/") and "proces" in key for key in run_eval.wandb_metrics(records))


def test_rebuild_report_keeps_original_header(records: list[dict], monkeypatch: pytest.MonkeyPatch,
                                              tmp_path: Path) -> None:
    (tmp_path / "dev").mkdir()
    (tmp_path / "dev" / "reporte.md").write_text("# Viejo\n\nGenerado: 2026-12-13 00:40 original\n", encoding="utf-8")
    monkeypatch.setattr(run_eval, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(run_eval, "load_saved_records", lambda conjunto: records)
    text = run_eval.rebuild_report("dev").read_text(encoding="utf-8")
    assert "Generado: 2026-12-13 00:40 original" in text
    assert "## Todas las métricas" in text
