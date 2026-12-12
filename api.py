"""Local-first InspectIQ REST API; loads the fitted CPU engine on demand."""
from pathlib import Path
from threading import RLock
from typing import Literal
import json
import logging
import math
import sqlite3

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel
from PIL import Image, UnidentifiedImageError

from src.inspectiq.visuals import decode_image, MAX_BYTES
from src.inspectiq.storage import record, history

ROOT = Path(__file__).resolve().parent
log = logging.getLogger("inspectiq")

class InspectionResponse(BaseModel):
    inspection_id: int
    filename: str
    decision: Literal["NORMAL", "ANOMALY"]
    score: float
    threshold: float
    latency_ms: float
    heatmap: list[list[float]] | None = None

def default_engine_factory(model_path):
    from src.inspectiq.engine import InspectionEngine
    return InspectionEngine(model_path)

def create_app(artifact_dir=None, engine_factory=None):
    artifact_dir = Path(artifact_dir) if artifact_dir is not None else ROOT / "artifacts"
    model_path = artifact_dir / "model_bundle.pt"
    report_path = artifact_dir / "report.json"
    db_path = artifact_dir / "inspection_history.sqlite3"
    factory = engine_factory or default_engine_factory
    state = {"engine": None, "mtime": None}
    lock = RLock()

    service = FastAPI(
        title="InspectIQ Inspection API",
        version="0.2.0",
        description="CPU-based bottle defect anomaly-scoring research prototype. "
                    "Results are not certified industrial quality decisions.",
    )

    @service.get("/")
    def root():
        return {"service": "InspectIQ", "documentation": "/docs", "scope": "MVTec AD bottle"}

    @service.get("/health")
    def health():
        return {
            "status": "ready" if model_path.is_file() else "model_missing",
            "model_file_present": model_path.is_file(),
            "engine_loaded": state["engine"] is not None,
            "backend": "cpu",
        }

    @service.post("/predict", response_model=InspectionResponse)
    def predict(file: UploadFile = File(...), include_heatmap: bool = Query(False)):
        try:
            payload = file.file.read(MAX_BYTES + 1)
        finally:
            file.file.close()
        if len(payload) > MAX_BYTES:
            raise HTTPException(status_code=413, detail="Image must be at most 12 MB.")
        try:
            image = decode_image(payload)
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            raise HTTPException(status_code=422, detail="Invalid or unsupported image.") from exc

        if not model_path.is_file():
            raise HTTPException(status_code=503, detail="Model artifact is missing.")

        # Reuse the fitted model, serialize local CPU inference, and reload if the bundle changes.
        try:
            with lock:
                mtime = model_path.stat().st_mtime_ns
                if state["engine"] is None or state["mtime"] != mtime:
                    state["engine"] = factory(model_path)
                    state["mtime"] = mtime
                result = state["engine"].predict(image)
            if not all(math.isfinite(float(result[k])) for k in ("score", "threshold", "latency_ms")):
                raise ValueError("Non-finite model result.")
        except Exception as exc:
            log.exception("Model inference failed")
            raise HTTPException(status_code=503, detail="Inspection engine unavailable.") from exc

        # Filenames are stored as metadata only; no uploaded files are written.
        filename = (file.filename or "upload").replace("\\", "/").split("/")[-1][:255] or "upload"
        try:
            row_id = record(db_path, filename, result)
        except sqlite3.Error as exc:
            log.exception("Inspection record failed")
            raise HTTPException(status_code=503, detail="Inspection history unavailable.") from exc

        return InspectionResponse(
            inspection_id=row_id, filename=filename,
            decision=result["decision"], score=result["score"], threshold=result["threshold"],
            latency_ms=result["latency_ms"],
            heatmap=result["heatmap"].tolist() if include_heatmap else None,
        )

    @service.get("/benchmarks")
    def benchmarks():
        if not report_path.is_file():
            raise HTTPException(status_code=404, detail="Benchmark report unavailable.")
        try:
            return json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=500, detail="Benchmark report could not be read.") from exc

    @service.get("/history")
    def inspection_history(limit: int = Query(100, ge=1, le=1000)):
        try:
            return {"inspections": history(db_path, limit=limit)}
        except sqlite3.Error as exc:
            raise HTTPException(status_code=503, detail="Inspection history unavailable.") from exc

    return service

app = create_app()
