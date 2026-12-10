"""Servidor FastAPI: rutas /health, GET /webhook y POST /webhook."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import load_settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Al arrancar, carga y valida la configuración; si falta algo, la app no inicia."""
    app.state.settings = load_settings()
    yield


app = FastAPI(title="FinIA", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    """Confirma que el servidor está encendido y respondiendo."""
    return {"status": "ok"}
