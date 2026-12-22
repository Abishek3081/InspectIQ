"""Product-aware local API; preserves v1 bottle endpoints and database."""
from collections import OrderedDict
from pathlib import Path
from threading import RLock
from typing import Annotated
import logging
import math
import sqlite3

import numpy as np
from fastapi import File, Form, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

from api import create_app as create_legacy_app, default_engine_factory, InspectionResponse
from src.inspectiq.dashboard_profiles import (Product, catalog, LEGACY_KEY, MAX_UPLOAD_TOTAL,
                                               fit_uploaded_profile, safe_filename, verified_evaluation)
from src.inspectiq.profiles import MIN_NORMAL, MAX_NORMAL, read_profile, validate_product_id
from src.inspectiq.storage import history, record
from src.inspectiq.visuals import MAX_BYTES, decode_image

ROOT = Path(__file__).resolve().parent
log = logging.getLogger("inspectiq.v2")


class ProductInspectionResponse(InspectionResponse):
    product_id: str


class ReferenceUpload:
    """Bound the read size before passing the upload to the shared fitter."""
    def __init__(self, upload):
        self.name = upload.filename
        self.upload = upload

    def getvalue(self):
        self.upload.file.seek(0)
        return self.upload.file.read(MAX_BYTES + 1)


def product_summary(product):
    info = product.metadata or {}
    return {
        "product_id": product.key, "label": product.label, "model_file_present": product.ready,
        "legacy": product.key == LEGACY_KEY,
        "normal_count": info.get("normal_count"),
        "reference_count": info.get("reference_count"),
        "calibration_count": info.get("calibration_count"),
        "threshold": info.get("thresholds", {}).get("patch"),
        "evaluation_file_present": (product.model.parent /
            ("report.json" if product.key == LEGACY_KEY else "evaluation.json")).is_file(),
    }


def create_app(artifact_dir=None, engine_factory=None, profile_fitter=None):
    artifacts = Path(artifact_dir) if artifact_dir is not None else ROOT / "artifacts"
    profiles = artifacts / "products"
    factory = engine_factory or default_engine_factory
    app = create_legacy_app(artifacts, factory)
    app.title = "InspectIQ Product Inspection API"
    app.version = "2.0.0"
    app.description = ("Local normal-only product calibration and CPU anomaly inspection. "
                       "Legacy bottle endpoints remain unchanged. Local trusted clients only; "
                       "not certified industrial quality decisions.")
    lock = RLock()
    engines = OrderedDict()
    max_cached = 3

    def get_product(product_id):
        try:
            validate_product_id(product_id)
        except ValueError as exc:
            raise HTTPException(422, detail=str(exc)) from exc
        folder = profiles / product_id
        if not folder.is_dir():
            raise HTTPException(404, detail="Product profile not found.")
        try:
            profile = read_profile(product_id, profiles)
            threshold = float(profile["thresholds"]["patch"])
            if not math.isfinite(threshold) or threshold < 0:
                raise ValueError("Invalid threshold")
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            log.warning("Product profile unavailable: %s", product_id)
            raise HTTPException(503, detail="Product profile or model unavailable.") from exc
        return Product(product_id, product_id, folder / "model_bundle.pt",
                       folder / "inspection_history.sqlite3", profile)

    def load_engine(product):
        path = product.model
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        key = product.key
        entry = engines.pop(key, None)
        engine = entry[1] if entry is not None and entry[0] == stamp else factory(path)
        engines[key] = (stamp, engine)
        while len(engines) > max_cached:
            engines.popitem(last=False)
        return engine

    @app.get("/products", tags=["Products"])
    def list_products():
        items, warnings = catalog(artifacts)
        return {"products": [product_summary(p) for p in items],
                "unavailable_profile_count": len(warnings),
                "legacy_endpoints": ["/predict", "/history", "/benchmarks"]}

    @app.post("/products", status_code=201, tags=["Products"])
    def create_product(
        product_id: Annotated[str, Form(description="Unique lowercase product ID")],
        confirm_normal: Annotated[bool, Form(description="All uploads are verified defect-free")],
        files: Annotated[list[UploadFile], File(description="20–250 normal images")],
    ):
        try:
            validate_product_id(product_id)
            if not confirm_normal:
                raise ValueError("Confirm that all reference images are defect-free.")
            if not MIN_NORMAL <= len(files) <= MAX_NORMAL:
                raise ValueError(f"Provide {MIN_NORMAL}-{MAX_NORMAL} normal images.")
            if any(f.size is not None and f.size > MAX_BYTES for f in files):
                raise HTTPException(413, detail="Each reference image must be at most 12 MB.")
            if sum(f.size or 0 for f in files) > MAX_UPLOAD_TOTAL:
                raise HTTPException(413, detail="Total reference uploads exceed 256 MiB.")
            with lock:
                fit_uploaded_profile(product_id, [ReferenceUpload(f) for f in files],
                                     artifacts, fitter=profile_fitter)
                return product_summary(get_product(product_id))
        except HTTPException:
            raise
        except FileExistsError as exc:
            raise HTTPException(409, detail="Product ID already exists; choose a new ID.") from exc
        except FileNotFoundError as exc:
            raise HTTPException(503, detail="Required encoder bundle unavailable.") from exc
        except ValueError as exc:
            raise HTTPException(422, detail=str(exc)) from exc
        except Exception as exc:
            log.exception("Product calibration failed")
            raise HTTPException(503, detail="Calibration failed.") from exc
        finally:
            for upload in files:
                upload.file.close()

    @app.get("/products/{product_id}", tags=["Products"])
    def product_details(product_id: str):
        return product_summary(get_product(product_id))

    @app.post("/products/{product_id}/predict", response_model=ProductInspectionResponse, tags=["Inspection"])
    def predict(product_id: str, file: UploadFile = File(...), include_heatmap: bool = Query(False)):
        try:
            payload = file.file.read(MAX_BYTES + 1)
        finally:
            file.file.close()
        if len(payload) > MAX_BYTES:
            raise HTTPException(413, detail="Image must be at most 12 MB.")
        try:
            image = decode_image(payload)
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            raise HTTPException(422, detail="Invalid or unsupported image.") from exc
        product = get_product(product_id)
        try:
            with lock:
                engine = load_engine(product)
                result = engine.predict(image)
                score, threshold, latency = (float(result[k]) for k in ("score", "threshold", "latency_ms"))
                if not all(math.isfinite(v) and v >= 0 for v in (score, threshold, latency)):
                    raise ValueError("Invalid prediction values.")
                if threshold != float(product.metadata["thresholds"]["patch"]):
                    raise ValueError("Model threshold does not match metadata.")
                if result["decision"] != ("ANOMALY" if score > threshold else "NORMAL"):
                    raise ValueError("Invalid decision.")
                heatmap = None
                if include_heatmap:
                    array = np.asarray(result["heatmap"])
                    if array.ndim != 2 or not array.size or not np.isfinite(array).all():
                        raise ValueError("Invalid heatmap")
                    heatmap = array.tolist()
                filename = safe_filename(file.filename)
                row_id = record(product.history, filename, result)
        except Exception as exc:
            log.exception("Product inference failed")
            raise HTTPException(503, detail="Product inspection unavailable.") from exc
        return ProductInspectionResponse(product_id=product_id, inspection_id=row_id, filename=filename,
            decision=result["decision"], score=score, threshold=threshold, latency_ms=latency, heatmap=heatmap)

    @app.get("/products/{product_id}/history", tags=["Inspection"])
    def product_history(product_id: str, limit: int = Query(100, ge=1, le=1000)):
        product = get_product(product_id)
        try:
            return {"product_id": product_id, "inspections": history(product.history, limit)
                    if product.history.exists() else []}
        except sqlite3.Error as exc:
            raise HTTPException(503, detail="Product history unavailable.") from exc

    @app.get("/products/{product_id}/benchmarks", tags=["Benchmarks"])
    def benchmarks(product_id: str):
        product = get_product(product_id)
        try:
            report = verified_evaluation(product)
            if report is None:
                raise HTTPException(404, detail="No independent evaluation report available.")
            # Return metrics, not local test paths or per-image filenames.
            return {k:report[k] for k in ("evaluation_schema_version", "product_id", "threshold",
                        "evaluated_at", "metrics", "limitations")}
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise HTTPException(503, detail="Evaluation report does not match active profile.") from exc

    return app


app = create_app()
