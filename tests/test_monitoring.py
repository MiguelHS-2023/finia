"""Pruebas de app/monitoring.py sin red: un run falso reemplaza a W&B."""

import math

import pytest

from app import monitoring
from app.monitoring import MessageTrace, Monitor, percentile


class FakeRun:
    def __init__(self, fail: bool = False) -> None:
        self.rows: list[dict] = []
        self.fail = fail
        self.finished = False

    def log(self, row: dict) -> None:
        if self.fail:
            raise ConnectionError("sin internet")
        self.rows.append(row)

    def finish(self) -> None:
        self.finished = True


def traced(t_total: float, t_extremo: float | None = None, **kwargs) -> MessageTrace:
    defaults = {"tipo": "audio", "pipeline": True, "accion": "guardar_gasto", "categorias": ["Transporte"]}
    trace = MessageTrace(**{**defaults, **kwargs})
    trace.t_total, trace.t_extremo = t_total, t_extremo
    return trace


def test_percentile_interpolates() -> None:
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([10], 95) == 10
    assert percentile(list(range(1, 101)), 95) == pytest.approx(95.05)
    assert math.isnan(percentile([], 95))


def test_mark_replied_measures_both_latencies(monkeypatch) -> None:
    trace = MessageTrace(tipo="audio", sent_at=1_000, received_at=50.0)
    monkeypatch.setattr(monitoring.time, "perf_counter", lambda: 53.5)
    monkeypatch.setattr(monitoring.time, "time", lambda: 1_006.0)
    trace.mark_replied()
    assert trace.t_total == pytest.approx(3.5)
    assert trace.t_extremo == pytest.approx(6.0)


def test_mark_replied_ignores_clock_out_of_sync(monkeypatch) -> None:
    trace = MessageTrace(tipo="text", sent_at=2_000)
    monkeypatch.setattr(monitoring.time, "time", lambda: 1_990.0)  # reloj del PC atrasado
    trace.mark_replied()
    assert trace.t_extremo is None


def test_row_has_times_category_and_goals() -> None:
    run = FakeRun()
    monitor = Monitor(run)
    trace = traced(4.0, 9.0, t_descarga=0.5, t_stt=1.2, t_llm=2.0, intent="registrar_gasto")
    row = monitor.log_message(trace, enviado=True)
    assert run.rows == [row]
    assert row["t_descarga"] == 0.5 and row["t_stt"] == 1.2 and row["t_llm"] == 2.0
    assert row["t_total"] == 4.0 and row["t_extremo"] == 9.0
    assert row["categoria"] == "Transporte" and row["n_gastos"] == 1
    assert row["registro/cumple"] == 1 and row["extremo/cumple"] == 1
    assert row["gastos_por_categoria/Transporte"] == 1


def test_mean_and_p95_accumulate_over_messages() -> None:
    monitor = Monitor(FakeRun())
    for t in (2.0, 4.0, 12.0):
        row = monitor.log_message(traced(t, t + 5), enviado=True)
    assert row["registro/media"] == pytest.approx(6.0)
    assert row["registro/p95"] == pytest.approx(11.2)
    assert row["extremo/media"] == pytest.approx(11.0)
    assert row["mensajes_medidos"] == 3
    assert row["registro/cumple"] == 0  # 12 s supera la meta de 10 s


def test_consent_and_unsent_messages_do_not_count_for_latency() -> None:
    monitor = Monitor(FakeRun())
    monitor.log_message(traced(0.2, pipeline=False, accion="consentimiento", categorias=[]), enviado=True)
    monitor.log_message(traced(5.0), enviado=False)
    assert monitor.registro == []


def test_multiple_expenses_join_categories() -> None:
    monitor = Monitor(FakeRun())
    row = monitor.log_message(traced(3.0, categorias=["Transporte", "Comida y antojos"]), enviado=True)
    assert row["categoria"] == "Transporte|Comida y antojos"
    assert row["n_gastos"] == 2


def test_wandb_failure_never_raises() -> None:
    monitor = Monitor(FakeRun(fail=True))
    monitor.log_message(traced(3.0), enviado=True)  # no debe lanzar excepción
    assert monitor.registro == [3.0]


def test_monitor_without_run_still_measures() -> None:
    monitor = Monitor(None)
    monitor.log_message(traced(3.0), enviado=True)
    monitor.finish()
    assert monitor.registro == [3.0]


def test_start_falls_back_when_wandb_fails(monkeypatch) -> None:
    import wandb

    def broken_init(**kwargs):
        raise RuntimeError("llave inválida")

    monkeypatch.setattr(wandb, "init", broken_init)
    assert Monitor.start({}).run is None


def test_row_never_contains_text_fields() -> None:
    row = Monitor(FakeRun()).log_message(traced(3.0), enviado=True)
    assert not {"texto", "text", "descripcion", "telefono", "phone", "message_id"} & set(row)


def test_authentication_error_gives_hint_without_key() -> None:
    class AuthenticationError(Exception):
        pass

    hint = monitoring.wandb_error_hint(AuthenticationError("llave-ficticia"))
    assert "WANDB_API_KEY" in hint and "llave-ficticia" not in hint
    assert monitoring.wandb_error_hint(TimeoutError()) == ""


def test_production_run_has_readable_name(monkeypatch) -> None:
    from datetime import datetime

    import wandb

    captured = {}
    monkeypatch.setattr(wandb, "init", lambda **kwargs: captured.update(kwargs) or FakeRun())
    Monitor.start({})
    assert captured["job_type"] == "produccion"
    assert captured["name"].startswith("produccion-")
    assert monitoring.production_run_name(datetime(2026, 12, 14, 12, 2)) == "produccion-2026-12-14 12:02"
