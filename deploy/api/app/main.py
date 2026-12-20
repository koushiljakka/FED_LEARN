"""FastAPI app.

    GET  /health        liveness + whether a model is loaded
    GET  /model-info    model card summary (scorer, threshold, metrics)
    POST /score         JSON {"records": [{feature: value, ...}, ...]}
    POST /score/csv     multipart CSV upload, returns scored CSV
    POST /score/summary multipart CSV upload, returns a JSON summary (counts, per-label table, top rows)
    POST /drift         multipart CSV upload, returns drift + alert-rate report
    GET  /stats         running totals since start-up
"""
from __future__ import annotations

import gzip
import io
import logging
import os
import tempfile
import secrets
import time
import zipfile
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
MAX_UPLOAD_BYTES = int(float(os.environ.get("FLNIDS_MAX_UPLOAD_MB", "200")) * 1024 * 1024)
CSV_CHUNK_ROWS = int(os.environ.get("FLNIDS_CSV_CHUNK_ROWS", "5000"))
DRIFT_MAX_ROWS = 20_000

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


def _upload_handle(file: UploadFile):
    """The uploaded file as Starlette spooled it (on disk past 1 MB): never read whole into RAM.

    .csv.gz and .zip uploads are decompressed on the fly. CIC-IDS2017 CSVs shrink about
    8-10x, so a 225 MB day file uploads as ~25 MB. The size limit applies to the upload."""
    f = file.file
    f.seek(0, 2)
    size = f.tell()
    f.seek(0)
    if size > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File too large (limit {MAX_UPLOAD_BYTES // 2**20} MB). "
                                 "Upload it compressed (.zip or .csv.gz) or split it")
    magic = f.read(4)
    f.seek(0)
    if magic[:2] == b"\x1f\x8b":
        return gzip.GzipFile(fileobj=f, mode="rb")
    if magic == b"PK\x03\x04":
        try:
            zf = zipfile.ZipFile(f)
            names = [n for n in zf.namelist() if not n.endswith("/")]
        except zipfile.BadZipFile as exc:
            raise HTTPException(400, f"Bad zip file: {exc}") from exc
        csvs = [n for n in names if n.lower().endswith(".csv")] or names
        if len(csvs) != 1:
            raise HTTPException(400, f"Zip must contain exactly one CSV, found {len(csvs)}")
        return zf.open(csvs[0])
    return f


def _count_lines(file: UploadFile) -> int:
    src = _upload_handle(file)
    n = sum(block.count(b"\n") for block in iter(lambda: src.read(1 << 20), b""))
    file.file.seek(0)
    return n


def _csv_chunks(f):
    """Read the CSV in fixed-size row chunks so memory stays flat for large files."""
    try:
        yield from pd.read_csv(f, low_memory=False, chunksize=CSV_CHUNK_ROWS)
    except HTTPException:
        raise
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


# The CSV endpoints are plain `def` on purpose: FastAPI runs them in a worker thread, so
# the event loop stays free and /health keeps answering while a big file is scored.
# (As `async def` they blocked the loop; Render's 5 s health check then timed out and
# restarted the instance mid-request -> 502.)
@app.post("/score/csv", dependencies=[Depends(require_key)])
def score_csv(file: UploadFile = File(...)):
    det = _detector()
    src = _upload_handle(file)
    total = {"rows": 0, "scored": 0, "not_scored": 0, "suspicious": 0}
    spool = tempfile.SpooledTemporaryFile(max_size=8 * 2**20, mode="w+", newline="")
    first = True
    for chunk in _csv_chunks(src):
        try:
            out, summary = det.score_frame(chunk)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        pd.concat([chunk.reset_index(drop=True), out], axis=1).to_csv(spool, index=False, header=first)
        first = False
        for k in total:
            total[k] += summary[k]
    total["flag_rate"] = round(total["suspicious"] / total["scored"], 5) if total["scored"] else 0.0
    _track(total)
    spool.seek(0)

    def stream():
        try:
            while block := spool.read(1 << 20):
                yield block
        finally:
            spool.close()

    name = (file.filename or "flows.csv").rsplit(".", 1)[0] + "_scored.csv"
    headers = {"Content-Disposition": f'attachment; filename="{name}"',
               "X-Rows": str(total["rows"]), "X-Suspicious": str(total["suspicious"]),
               "X-Not-Scored": str(total["not_scored"])}
    return StreamingResponse(stream(), media_type="text/csv", headers=headers)


@app.post("/score/summary", dependencies=[Depends(require_key)])
def score_summary(file: UploadFile = File(...), top: int = 10):
    """Score a CSV and return the results as JSON (no file to download).

    If the CSV has a `Label` column (as the CIC-IDS2017 files do) it is used only to
    report how each label was handled; it never affects the predictions."""
    det = _detector()
    src = _upload_handle(file)
    t0 = time.perf_counter()
    total = {"rows": 0, "scored": 0, "not_scored": 0, "suspicious": 0}
    by_label: dict[str, dict[str, int]] = {}
    detected_by: dict[str, int] = {}
    tops: list[pd.DataFrame] = []
    offset = 0
    for chunk in _csv_chunks(src):
        try:
            out, summary = det.score_frame(chunk)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        for k in total:
            total[k] += summary[k]
        chunk = chunk.rename(columns=lambda c: str(c).strip())
        labels = (chunk["Label"].astype(str).str.strip().to_numpy() if "Label" in chunk
                  else None)
        if labels is not None:
            for lab in pd.unique(labels):
                m = labels == lab
                row = by_label.setdefault(lab, {"rows": 0, "suspicious": 0, "not_scored": 0})
                row["rows"] += int(m.sum())
                row["suspicious"] += int((out["prediction"].to_numpy()[m] == "suspicious").sum())
                row["not_scored"] += int((out["prediction"].to_numpy()[m] == "not_scored").sum())
        if "detected_by" in out:
            for k, v in out.loc[out["prediction"] == "suspicious", "detected_by"].value_counts().items():
                detected_by[k] = detected_by.get(k, 0) + int(v)
        flagged = out[out["prediction"] == "suspicious"].copy()
        if len(flagged):
            flagged.insert(0, "row", flagged.index + offset + 1)
            if labels is not None:
                flagged.insert(1, "label", labels[flagged.index.to_numpy()])
            sort_col = "attack_probability" if "attack_probability" in flagged else "anomaly_score"
            tops.append(flagged.nlargest(top, sort_col))
        offset += len(chunk)
    total["flag_rate"] = round(total["suspicious"] / total["scored"], 5) if total["scored"] else 0.0
    _track(total)

    result: dict[str, Any] = {"file": file.filename, **total, "mode": det.info()["mode"],
                              "threshold": det.threshold, "design_fpr": det.design_fpr}
    if detected_by:
        result["detected_by"] = detected_by
    if by_label:
        result["by_label"] = {
            lab: {**v, "flagged_rate": round(v["suspicious"] / max(v["rows"] - v["not_scored"], 1), 4)}
            for lab, v in sorted(by_label.items(), key=lambda kv: -kv[1]["rows"])}
        benign = {k: v for k, v in by_label.items() if k.upper() == "BENIGN"}
        attack = {k: v for k, v in by_label.items() if k.upper() != "BENIGN"}
        fp = sum(v["suspicious"] for v in benign.values())
        n_ben = sum(v["rows"] - v["not_scored"] for v in benign.values())
        tp = sum(v["suspicious"] for v in attack.values())
        n_att = sum(v["rows"] - v["not_scored"] for v in attack.values())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / n_att if n_att else None
        result["vs_labels"] = {
            "benign_false_alarm_rate": round(fp / n_ben, 4) if n_ben else None,
            "attack_recall": round(rec, 4) if rec is not None else None,
            "precision": round(prec, 4) if tp + fp else None,
            "f1": round(2 * prec * rec / (prec + rec), 4) if rec and prec else None,
            "note": "Label column used for reporting only"}
    if tops:
        t = pd.concat(tops)
        t = t.nlargest(top, "attack_probability" if "attack_probability" in t else "anomaly_score")
        result["top_suspicious"] = t.round(5).astype(object).where(t.notna(), None).to_dict(orient="records")
    result["seconds"] = round(time.perf_counter() - t0, 2)
    return result


@app.post("/drift", dependencies=[Depends(require_key)])
def drift_check(file: UploadFile = File(...)):
    """Drift on up to 20k rows (an even sample across the file)."""
    det = _detector()
    n_lines = _count_lines(file)
    src = _upload_handle(file)
    frac = min(1.0, DRIFT_MAX_ROWS / max(n_lines - 1, 1))
    parts = [chunk.sample(frac=frac, random_state=0) if frac < 1 else chunk for chunk in _csv_chunks(src)]
    df = pd.concat(parts, ignore_index=True)
    try:
        return det.drift_frame(df)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
