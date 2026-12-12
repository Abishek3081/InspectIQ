# InspectIQ REST API

Extract this ZIP into the existing InspectIQ project root. It adds the API, tests and an optional API Dockerfile; it does not replace the dashboard, storage fix, trained model or notebook.

## Local launch
```powershell
python -m pip install -r requirements-api.txt
python -m unittest discover -s tests -p "test_api.py"
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000/docs. Expand POST /predict, click Try it out, upload a local sample, then Execute. Test both samples.
Other endpoints: GET /health, GET /benchmarks, GET /history.
POST /predict?include_heatmap=true includes the raw local feature-distance map. Both the dashboard and API write their inspection metadata into the same SQLite database.

## Container deployment (optional, after the local API works)
Docker must be installed and running. Build with:
```powershell
docker build -t inspectiq-api .
docker run --rm -p 127.0.0.1:8000:8000 --mount "type=bind,source=$PWD/artifacts,target=/app/artifacts" inspectiq-api
```
Stop the local Uvicorn server first to free the port. The host artifacts folder remains outside the Docker image, preserving the model, report and database. This is a local-only research API without authentication; do not expose it publicly as-is.

Tests use an injected deterministic fixture to verify API contracts, validation and history, not the accuracy of the actual model. Use the real local model and sample images for integration verification. Docker build/runtime must be verified separately before claiming container deployment.
