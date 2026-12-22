# Changelog

## 2.0.0 — Configurable product inspection

- Added normal-only product calibration with frozen encoder reuse, separate
  reference/calibration splits, unique product IDs and persistent model bundles.
- Added independent product evaluation with duplicate checks, image-level
  metrics, per-defect results and model/profile integrity hashes.
- Added product-aware Streamlit dashboard with reference uploads, inspection
  batches, evidence overlays, benchmark displays and isolated SQLite history.
- Added product-aware FastAPI service and Dockerfile while preserving original
  bottle endpoints, artifacts and history.
- Evaluated the metal-nut and toothbrush categories on held-out MVTec AD
  images alongside the original bottle results. Verified browser-based product
  calibration and real CPU container inference.
- Documented known limitations, reproducibility and local-only service scope.

## 1.0.0 — Original bottle anomaly detection prototype

- Evaluated global and local-patch reference-bank models on MVTec AD bottles.
- Added CPU inference, CLI, Streamlit dashboard, REST API, SQLite and Docker.
