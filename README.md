# InspectIQ — Adaptive Visual Quality Inspection

InspectIQ helps inspect manufactured products for visible abnormalities without requiring a labeled collection of every possible defect. Upload verified defect-free examples of a product, create a reusable inspection profile, and inspect new images against that profile.

The system combines a frozen ResNet-18 encoder, normal-only patch reference banks, product-specific anomaly thresholds, qualitative heatmaps and local CPU inference. It supports a Streamlit workspace, command-line tools, a FastAPI service, SQLite inspection history and Docker.

**Status:** functional research prototype evaluated on three MVTec AD categories. Not a certified factory inspection, segmentation or safety system.

## What it does

- Create separate product profiles from 20–250 verified normal images (80+ recommended).
- Automatically extract visual features and calibrate a threshold on a separate subset of normal images.
- Inspect individual images or dashboard batches without retraining the neural network.
- Show anomaly scores, decisions and visual evidence; export per-product inspection history.
- Evaluate against independently labeled normal and defective images, with persistent image-level metrics.
- Use the same product models through a local REST API or a Docker container.

## Evaluation

| MVTec AD category | Normal images supplied | Test images | Accuracy | Image AUROC | Defect recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Bottle (original benchmark) | 209 | 83 | 96.39% | 1.0000 | 100.00% | 97.67% |
| Metal nut | 220 | 115 | 92.17% | 0.9712 | 92.47% | 95.03% |
| Toothbrush | 60 | 42 | 88.10% | 0.9139 | 90.00% | 91.53% |

These are three separately calibrated, retrospective experiments on 240 test images. No defective examples were used to fit the product reference banks or thresholds. The benchmark results characterize the tested objects, not arbitrary products or real production lines.

[Full benchmark protocol, confusion counts, latency and limitations](docs/benchmark.md).

## Architecture

```mermaid
flowchart TD
    A[Verified normal product images] --> B[Frozen ResNet-18 encoder]
    B --> C[Reference subset]
    B --> D[Calibration subset]
    C --> E[Normal patch memory bank]
    E --> F[Nearest-reference feature distances]
    D --> F
    F --> G[95th-percentile normal threshold]
    E --> H[Product profile]
    G --> H
    I[New product image] --> J[CPU inspection engine]
    H --> J
    J --> K[Anomaly score and decision]
    J --> L[Qualitative heatmap]
    K --> M[Streamlit dashboard or FastAPI]
    L --> M
    M --> N[Per-product SQLite metadata]
    O[Independent labeled test images] --> J
    J --> P[Evaluation report]
```

The encoder processes resized 224 × 224 RGB images. The system L2-normalizes local features, randomly samples up to 4,096 reference patches, finds each new patch's nearest reference by cosine similarity, and averages the highest 5% of distances. The decision threshold is the 95th percentile of separate normal calibration scores. This is a simplified patch-memory method, not an implementation of full PatchCore.

The encoder is reused from the original trusted bottle artifact; new product profiles have independent feature banks and thresholds. Calibration requires that seed bundle, but does not require GPU training or downloads once it is available.

## Getting started

### 1. Install dependencies (Windows PowerShell)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements-dashboard.txt -r requirements-api.txt
```

### 2. Prepare the original encoder bundle

Open [notebooks/01_colab_benchmark.ipynb](notebooks/01_colab_benchmark.ipynb) in Google Colab, select a GPU if available, and run the notebook. Transfer its trusted `model_bundle.pt` and `report.json` to the local `artifacts/` directory. The notebook records the original bottle benchmark and provides the encoder weights required for new profiles.

Model weights, reference images, test data and inspection databases are intentionally excluded from Git. Use legally obtained data. MVTec AD is a noncommercial research dataset; refer to the [dataset and license](https://www.mvtec.com/research-teaching/datasets/mvtec-ad).

### 3. Create and inspect a product in the dashboard

```powershell
python -m streamlit run app_v2.py
```

Open http://localhost:8501 and select **Product profiles**. Enter a unique product ID and upload verified defect-free images (20–250 distinct files; at most 12 MB per file and 256 MiB per calibration for the dashboard and API). Confirm the references and calibrate. Select the product under **Inspect products**, upload independent images, and inspect the results. Each calibrated product stores a separate model and history.

### Command-line alternative

Arrange your independently labeled data as shown:

```text
data/mvtec/metal_nut/
  train/good/       # exclusively defect-free reference images
  test/good/        # unseen defect-free images
  test/bent/        # unseen defect images
  test/color/
  test/flip/
  test/scratch/
```

```powershell
python calibrate.py --product metal-nut --normal-dir data/mvtec/metal_nut/train/good
python evaluate_product.py --product metal-nut --test-dir data/mvtec/metal_nut/test
```

The evaluator uses the frozen threshold, rejects exact image overlap with the calibration/reference set, saves individual predictions, and calculates AUROC, AP, confusion counts, classification metrics and inference latency. It does not fit against test labels.

Use `inspect_product.py --product metal-nut <image-path>` for individual CLI predictions, with optional `--overlay <new-output.png>`.

## REST API

```powershell
python -m uvicorn api_v2:app --host 127.0.0.1 --port 8002
```

Interactive documentation: http://127.0.0.1:8002/docs.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/products` | Discover available profiles |
| POST | `/products` | Create profile using multipart normal images |
| GET | `/products/{product_id}` | Product metadata |
| POST | `/products/{product_id}/predict` | Inspect an image |
| GET | `/products/{product_id}/history` | Inspection metadata |
| GET | `/products/{product_id}/benchmarks` | Verified evaluation metrics |

Example:

```powershell
curl.exe -X POST "http://127.0.0.1:8002/products/metal-nut/predict" -F "file=@path/to/image.png"
```

The original `/predict`, `/history`, `/benchmarks` and `/health` remain connected to the original bottle artifact. The API is intended for trusted local clients only; it does not implement public-service authentication, rate limiting or production network security.

## Docker

Stop any local API already using the selected host port. Start Docker Desktop, then build and run:

```powershell
docker build -f Dockerfile.v2 -t inspectiq-api:v2 .
$artifactPath = (Resolve-Path .\artifacts).Path
docker run --rm --name inspectiq-v2 -p 127.0.0.1:8003:8000 --mount "type=bind,source=$artifactPath,target=/app/artifacts" inspectiq-api:v2
```

Open http://127.0.0.1:8003/docs. The read/write bind mount persists profile artifacts and history on the host; raw dataset images are not baked into the image. Linux container execution and a real prediction from a custom toothbrush profile were smoke-tested on Windows.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The suite covers image decoding, history and CSV export, legacy and product-specific API contracts, profile construction, calibration splits, duplicate detection, evaluator metrics, report integrity, uploaded-image staging and a PyTorch model-bundle roundtrip. Synthetic fixtures verify functionality rather than detection accuracy.

## Limitations and next steps

- A product must be calibrated on representative normal images under a sufficiently consistent capture setup; performance on unknown cameras, lighting, orientations or product variations is unverified.
- The threshold is a statistical operating point, not a probability or guarantee. Missed defects and false positives occurred in the experiments.
- Heatmaps are qualitative feature-distance overlays. Pixel-level segmentation quality is not evaluated.
- Normal-only calibration can be CPU- and memory-intensive for large inputs. Current upload limits are deliberate prototype constraints.
- Calibration currently depends on the original encoder bundle. Further work can decouple initial encoder setup from the historical bottle benchmark.
- The local API is not hardened for untrusted public clients. Factory-line integration and throughput require further testing.
- MVTec AD data is CC BY-NC-SA 4.0; dataset rights are separate from software source rights.

## Project structure

```text
app.py                         # original bottle dashboard
app_v2.py                      # product-aware workspace
api.py                         # original bottle API
api_v2.py                      # product-aware API + backward compatibility
calibrate.py                   # fit custom product profile
inspect_product.py             # CLI inspection
evaluate_product.py            # held-out evaluation
src/inspectiq/                 # inference, profiles, evaluation, storage, visuals
notebooks/                     # original Colab benchmark
tests/                         # unit and API tests
docs/benchmark.md              # benchmark record
Dockerfile.v2                  # product-aware API container
artifacts/                     # local, not committed
data/                          # local, not committed
```

[Release notes](CHANGELOG.md) · [Calibration guide](PHASE1_PRODUCT_CALIBRATION.md) · [Evaluation guide](PHASE1_EVALUATION.md) · [Dashboard guide](PHASE2_DASHBOARD.md) · [API guide](PHASE3_API.md)
