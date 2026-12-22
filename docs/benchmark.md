# InspectIQ benchmark record — v2.0

This document records the project's reported MVTec AD image-level experiments.
The original bottle run was recorded on 2026-12-12; the custom-product runs
were performed during development of v2.0 on 2026-12-22/23. The values below
are transcribed from the original report and the author's local evaluator
output. Local model artifacts and detailed per-image evaluation JSON files
are not distributed in the repository.

## Protocol

All three experiments use the pretrained frozen ResNet-18 encoder and
normal-only reference banks. The patch bank contains 4,096 randomly sampled
normalized feature vectors. Score = mean of the highest 5% of nearest-reference
local cosine distances. The patch threshold is the 95th percentile of the
separate normal calibration scores. Defective test images are not used in
reference construction or threshold selection.

| Category | Reference | Calibration | Test normal | Test defect | Patch threshold |
|---|---:|---:|---:|---:|---:|
| Bottle | 167 | 42 | 20 | 63 | 0.0590268448 |
| Metal nut | 165 | 55 | 22 | 93 | 0.1941457763 |
| Toothbrush | 45 | 15 | 12 | 30 | 0.1057751842 |

The original bottle notebook used seed 42 and a roughly 80/20 normal-image
split. The v2 profile fitter uses seed 42 and a 75/25 split by default.
The toothbrush profile was created in the dashboard under the local ID
`pen-1`; its actual object category is toothbrush. The CPU evaluator checks
test-image hashes against reference/calibration records before reporting.

## Fixed-threshold classification and score ranking

| Metric | Bottle | Metal nut | Toothbrush |
|---|---:|---:|---:|
| Accuracy | 80/83 (96.39%) | 106/115 (92.17%) | 37/42 (88.10%) |
| AUROC | 1.000000 | 0.971163 | 0.913889 |
| Average precision | 1.000000 | 0.993645 | 0.967382 |
| Precision | 0.954545 | 0.977273 | 0.931034 |
| Defect recall | 1.000000 | 0.924731 | 0.900000 |
| F1 | 0.976744 | 0.950276 | 0.915254 |
| False-positive rate | 0.150000 | 0.090909 | 0.166667 |
| True negatives | 17 | 20 | 10 |
| False positives | 3 | 2 | 2 |
| False negatives | 0 | 7 | 3 |
| True positives | 63 | 86 | 27 |

AUROC measures ranking across thresholds and must not be confused with
fixed-threshold accuracy. These are separate retrospective experiments, not
an estimate of performance on all product types. No threshold was reselected
using these test labels.

### Metal-nut defect groups

| Group | Total | Correctly classified |
|---|---:|---:|
| Bent | 25 | 24 |
| Color | 22 | 19 |
| Flip | 23 | 23 |
| Scratch | 23 | 20 |
| Normal | 22 | 20 |

### Toothbrush groups

| Group | Total | Correctly classified |
|---|---:|---:|
| Defective | 30 | 27 |
| Normal | 12 | 10 |

The three missed toothbrush defects and seven missed metal-nut defects show
why the system cannot be treated as an automatic final quality authority.

## Original bottle global-feature comparison

Run 20261212T042558Z (Colab); global threshold 0.0011108905309811234.

| Metric | Global baseline | Patch memory |
|---|---:|---:|
| AUROC | 0.991270 | 1.000000 |
| Average precision | 0.997257 | 1.000000 |
| Precision | 0.953846 | 0.954545 |
| Recall | 0.984127 | 1.000000 |
| F1 | 0.968750 | 0.976744 |
| False-positive rate | 0.150000 | 0.150000 |
| TN / FP / FN / TP | 17 / 3 / 1 / 62 | 17 / 3 / 0 / 63 |
| Accuracy | 79/83 | 80/83 |

The patch method detected one additional anomalous image at the same observed
false-positive rate. This is a descriptive comparison, not evidence of
statistically established superiority across many datasets.

## Latency observations

| Run | Device/context | Median | P95 |
|---|---|---:|---:|
| Bottle | Colab Tesla T4, 20 warmed measurements on one example | 9.24 ms | 9.71 ms |
| Metal nut | Windows local CPU, 115 test images | 86.45 ms | 105.74 ms |
| Toothbrush | Windows local CPU, 42 test images | 86.47 ms | 102.33 ms |

In the CPU evaluator, latency is time reported by the inference engine
(preprocessing and prediction). It excludes image decoding, model initialization,
HTTP transport, database writes and the UI. The original GPU notebook used a
different timing protocol, so the numbers are not a controlled CPU/GPU speed
comparison.

Additional container smoke tests (individual observations):
- Original bottle normal sample: NORMAL, score 0.04469093, model latency 177.01 ms.
- Original bottle defective sample: ANOMALY, score 0.36063620, model latency 79.19 ms.
- Custom toothbrush normal sample: NORMAL, score 0.07679240, threshold
  0.10577518, model latency 224.44 ms.

These samples confirm execution of inference inside a Linux container mounted
to host artifacts. They are not latency or throughput benchmarks.

## Scope and reproducibility limits

- Only three categories evaluated; other user-created profiles have no
  reported independent metrics.
- Small normal test splits (20, 22 and 12) constrain false-positive estimates.
- The toothbrush threshold was estimated from 15 normal calibration images,
  below the recommended 20. Its stability is not established.
- Exact pixel duplicate checks do not identify all near duplicates or
  guarantee independent product instances.
- No repeated-seed confidence intervals, cross-camera tests, pixel-level
  segmentation metrics, operational cost analysis or long-term factory tests.
- Do not tune thresholds on these test images and report the same test
  metrics as fresh held-out evidence.
- No industrial certification, automatic product recognition, or guarantee of
  detecting every visible or hidden defect.

Dataset: [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad),
CC BY-NC-SA 4.0, noncommercial research use.
