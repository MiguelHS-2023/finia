"""Servidor FastAPI: rutas /health, GET /webhook y POST /webhook."""

from fastapi import FastAPI

app = FastAPI(title="FinIA")


@app.get("/health")
def health() -> dict[str, str]:
    """Confirma que el servidor está encendido y respondiendo."""
    return {"status": "ok"}
