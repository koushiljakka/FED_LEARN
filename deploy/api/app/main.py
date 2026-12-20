"""FastAPI app.

    GET  /health        liveness + whether a model is loaded
    GET  /model-info    model card summary (scorer, threshold, metrics)
    POST /score         JSON {"records": [{feature: value, ...}, ...]}
    POST /score/csv     multipart CSV upload, returns scored CSV
    POST /drift         multipart CSV upload, returns drift + alert-rate report
    GET  /stats         running totals since start-up
"""
from __future__ import annotations

import io
import logging
import os
import secrets
import time
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import __version__
from .service import Detector

log = logging.getLogger("flnids")
MAX_JSON_RECORDS = 10_000
MAX_UPLOAD_BYTES = 200 * 1024 * 1024

state: dict[str, Any] = {"detector": None, "error": None,
                         "stats": {"requests": 0, "rows": 0, "suspicious": 0, "not_scored": 0}}


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        state["detector"] = Detector()
        log.info("model loaded: %s", state["detector"].info().get("name"))
    except Exception as exc:  # keep serving /health so the failure is visible
        state["error"] = f"{type(exc).__name__}: {exc}"
        log.error("model load failed: %s", state["error"])
    yield


app = FastAPI(title="FL-NIDS anomaly scoring API", version=__version__, lifespan=lifespan)


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    """If FLNIDS_API_KEY is set, scoring endpoints need a matching X-API-Key header."""
    expected = os.environ.get("FLNIDS_API_KEY")
    if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(401, "Missing or invalid X-API-Key")


def _detector() -> Detector:
    if state["detector"] is None:
        raise HTTPException(503, f"Model not loaded: {state['error']}")
    return state["detector"]


def _track(summary: dict) -> None:
    s = state["stats"]
    s["requests"] += 1
    s["rows"] += summary["rows"]
    s["suspicious"] += summary["suspicious"]
    s["not_scored"] += summary["not_scored"]


async def _read_csv(file: UploadFile) -> pd.DataFrame:
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (limit 200 MB); split it into batches")
    try:
        return pd.read_csv(io.BytesIO(raw), low_memory=False)
    except Exception as exc:
        raise HTTPException(400, f"Could not parse CSV: {exc}") from exc


class ScoreRequest(BaseModel):
    records: list[dict[str, Any]] = Field(..., min_length=1)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    ok = state["detector"] is not None
    return {"status": "ok" if ok else "degraded", "model_loaded": ok, "error": state["error"],
            "version": __version__}


@app.get("/model-info")
def model_info():
    return _detector().info()


@app.get("/stats")
def stats():
    return state["stats"]


@app.post("/score", dependencies=[Depends(require_key)])
def score(req: ScoreRequest):
    det = _detector()
    if len(req.records) > MAX_JSON_RECORDS:
        raise HTTPException(413, f"Max {MAX_JSON_RECORDS} records per JSON request; use /score/csv")
    t0 = time.perf_counter()
    try:
        out, summary = det.score_frame(pd.DataFrame(req.records))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    _track(summary)
    summary["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    results = out.astype(object).where(out.notna(), None).to_dict(orient="records")
    return {"summary": summary, "results": results}


@app.post("/score/csv", dependencies=[Depends(require_key)])
async def score_csv(file: UploadFile = File(...)):
    det = _detector()
    df = await _read_csv(file)
    try:
        out, summary = det.score_frame(df)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    _track(summary)
    merged = pd.concat([df.reset_index(drop=True), out], axis=1)
    buf = io.StringIO()
    merged.to_csv(buf, index=False)
    buf.seek(0)
    name = (file.filename or "flows.csv").rsplit(".", 1)[0] + "_scored.csv"
    headers = {"Content-Disposition": f'attachment; filename="{name}"',
               "X-Rows": str(summary["rows"]), "X-Suspicious": str(summary["suspicious"]),
               "X-Not-Scored": str(summary["not_scored"])}
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv", headers=headers)


@app.post("/drift", dependencies=[Depends(require_key)])
async def drift_check(file: UploadFile = File(...)):
    det = _detector()
    df = await _read_csv(file)
    try:
        return det.drift_frame(df)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
