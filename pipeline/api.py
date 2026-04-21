"""FastAPI service. Reads the precomputed JSON (same data the frontend sees)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

DATA_DIR = Path(__file__).resolve().parent.parent / "web" / "public" / "data"

app = FastAPI(title="Video Active-Learning Loop", version="0.1.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


def _load(name: str) -> Any:
    p = DATA_DIR / name
    if not p.exists():
        raise HTTPException(503, f"missing {name} — run `python -m precompute.run` first")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict:
    return {"ok": True, "data_dir_exists": DATA_DIR.exists()}


@app.get("/summary")
def summary() -> dict:
    return _load("summary.json")


@app.get("/frames")
def frames() -> list[dict]:
    return _load("frames.json")


@app.get("/metrics")
def metrics() -> list[dict]:
    return _load("metrics.json")


@app.get("/queue")
def queue() -> list[dict]:
    return _load("queue.json")


class Correction(BaseModel):
    frame_id: str
    accepted: bool


@app.post("/review")
def review(c: Correction) -> dict:
    """Mock review endpoint (in-memory). In production this would enqueue a
    Celery task to persist the corrected mask and retrain/re-rank."""
    return {"frame_id": c.frame_id, "accepted": c.accepted, "stored": True}
