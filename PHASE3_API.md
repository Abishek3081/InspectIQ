# InspectIQ v2 — product-aware API and Docker

Extract into the existing InspectIQ root. The original api.py and Dockerfile
are preserved. Requires the Phase 1 and Phase 2 modules.

## Local API

```powershell
python -m unittest discover -s tests -v
python -m uvicorn api_v2:app --host 127.0.0.1 --port 8002
```

Open http://127.0.0.1:8002/docs.

Product-aware endpoints:
- GET /products — product catalog (original bottle entry uses @bottle)
- POST /products — multipart form: unique product_id, confirm_normal=true,
  files (20–250 distinct normal reference images, 12 MB/file and 256 MiB total)
- GET /products/{product_id} — reference/calibration counts and threshold
- POST /products/{product_id}/predict — multipart file, optional include_heatmap
- GET /products/{product_id}/history — separate persistent metadata
- GET /products/{product_id}/benchmarks — independently evaluated metrics

Use the existing /predict, /history, /benchmarks and /health for the legacy
bottle model. The original root and health responses retain their v1 semantics.
The product-aware endpoints use custom product IDs such as metal-nut and pen-1.
Calibration is synchronous; callers must allow time for CPU processing.
The API does not alter product thresholds during test or inspection.
Missing evaluations return 404; reports that do not match model/profile hashes
are rejected.

## Docker v2

Stop the local API on port 8002 before starting the container. From the project
root, with Docker Desktop running:

```powershell
docker build -f Dockerfile.v2 -t inspectiq-api:v2 .
$artifactPath = (Resolve-Path .\artifacts).Path
docker run --rm --name inspectiq-v2 -p 127.0.0.1:8002:8000 --mount "type=bind,source=$artifactPath,target=/app/artifacts" inspectiq-api:v2
```

From a second terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8002/products | ConvertTo-Json -Depth 6
Invoke-RestMethod http://127.0.0.1:8002/products/pen-1/benchmarks | ConvertTo-Json -Depth 6
```

Use only trusted locally generated model bundles. The artifact mount is
read/write for calibration and history; keep it on the host to persist data.
This API is for trusted local clients, without authentication or network
perimeter protections. Do not expose it on the public internet. No
production-grade quality or safety decisions are claimed.
