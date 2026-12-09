"""FastAPI sidecar entrypoint for AILemGend."""

from __future__ import annotations

from fastapi import FastAPI

app = FastAPI(title="AILemGend Sidecar", version="0.2.2")


@app.get("/api/health")
def health() -> dict[str, str]:
    """Return sidecar health status."""
    return {"status": "ok", "service": "ailemgend"}


@app.get("/api/ping")
def ping() -> dict[str, str]:
    """Return sidecar liveness status."""
    return {"status": "ok"}
