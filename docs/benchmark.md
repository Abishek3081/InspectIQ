# InspectIQ benchmark record

Experiment date: 2026-12-12. Source: recorded Colab report provided by the project author (run 20261212T042558Z).

## Protocol

- Dataset: MVTec AD / bottle.
- Random seed: 42.
- 167 normal reference images; 42 normal validation images.
- 83 official test images: 20 normal, 63 defective.
- Frozen pretrained ResNet-18, default weights. Normalized global and spatial features.
- Patch bank: 4,096 randomly sampled normal patches.
- Threshold: 95th percentile of normal validation scores; test set not used to fit the threshold.
- Global threshold: 0.0011108905309811234.
- Patch threshold: 0.059026844799518585.

## Image-level evaluation

| Metric | Global baseline | Patch memory |
|---|---:|---:|
| AUROC | 0.991270 | 1.000000 |
| Average precision | 0.997257 | 1.000000 |
| Precision | 0.953846 | 0.954545 |
| Recall | 0.984127 | 1.000000 |
| F1 | 0.968750 | 0.976744 |
| False-positive rate | 0.150000 | 0.150000 |
| True negatives | 17 | 17 |
| False positives | 3 | 3 |
| False negatives | 1 | 0 |
| True positives | 62 | 63 |
| Accuracy | 79/83 | 80/83 |

The patch model detected one additional anomalous image at the same observed false-positive rate. This is a descriptive comparison on one test category, not statistically established superiority or a guarantee on future data. AUROC measures score ranking, not the fixed-threshold decision accuracy.

## Runtime measurements

- Tesla T4, PyTorch 2.14.1+cu130: median 9.2355 ms, P95 9.7104 ms.
- The notebook warmed up the inference path and repeated one image 20 times. Latency excludes disk loading, UI, network, and model initialization.
- Dockerized CPU API smoke test (Windows host, Linux container):

| Sample | Score | Decision | Reported model latency |
|---|---:|---|---:|
| normal_sample.png | 0.0446909331 | NORMAL | 177.01 ms |
| defect_sample.png | 0.3606362045 | ANOMALY | 79.19 ms |

The two CPU timings are individual observations, not a mean, percentile, end-to-end HTTP latency or comparison with GPU throughput. The API engine loads lazily on the first prediction.

## What remains unvalidated

- Generalization to other product categories, camera settings and lighting.
- Pixel-level segmentation accuracy.
- Stability across multiple seeds and repeated independent experiments.
- Operational costs of false positives and missed defects under real deployment conditions.
- Security, concurrency and long-term reliability for public-facing services.
