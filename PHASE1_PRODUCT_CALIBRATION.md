# InspectIQ v2 - Phase 1: configurable product calibration

Extract this archive **into** your existing InspectIQ folder, not into a new
nested folder. All five files are additions. The original engine, dashboard,
API, model bundle, report, and history remain unchanged.

## Prerequisites

- Your existing Windows virtual environment with PyTorch and torchvision.
- The original `artifacts/model_bundle.pt` from the Colab bottle benchmark.
  This supplies the frozen ResNet-18 weights only.
- Existing `src/inspectiq/visuals.py` and `src/inspectiq/engine.py`.
- 20-250 distinct, verified normal images of one product, ideally 80+ from
  different normal instances/conditions under a controlled camera setup.
  The folder should contain only normal images (flat directory; PNG/JPEG/WEBP/BMP).
  Keep separate unseen good and defective photos elsewhere for testing.

## Run from the project root in PowerShell

1. `python -m unittest discover -s tests -p "test_profiles.py" -v`
2. Put the normal images in `data/demo-mug/normal_train/` (or choose your own
   product ID; lowercase letters, digits, hyphens and underscores).
3. `python calibrate.py --product demo-mug --normal-dir data/demo-mug/normal_train`
4. The calibration writes:
   - `artifacts/products/demo-mug/model_bundle.pt`
   - `artifacts/products/demo-mug/profile.json`
5. Put independent test images in `data/demo-mug/test/`. For example:
   - `python inspect_product.py --product demo-mug data/demo-mug/test/good.png`
   - `python inspect_product.py --product demo-mug data/demo-mug/test/defect.png --overlay data/demo-mug/defect_overlay.png`

Use real filenames; good.png and defect.png are illustrative, not included.
The existing `predict.py image --model artifacts/products/demo-mug/model_bundle.pt`
also works for images whose orientation is already correct.

## Method and limitations

- The original encoder is frozen and reused. No GPU training is required.
- Exact RGB duplicates are rejected. A deterministic 75/25 split allocates
  reference and normal calibration images before setting the threshold.
- Sample up to 4,096 normalized patch vectors from reference images only.
- Score via the mean of the highest 5% of nearest-reference patch distances;
  use the 95th percentile of normal calibration scores as threshold.
- Minimum five calibration images is suitable only for a prototype. Prefer
  at least 20 calibration images (80+ total). Threshold estimates do not
  guarantee false-positive rates. Use independent and representative tests.
- Neither the model nor metadata is overwritten if the same product ID exists.
  To recalibrate now, use a new ID, e.g. demo-mug-v2.
- Profile creation stores derived features and names/hashes; it does not copy
  original images. The supplied images remain local in your own folder.
- The new CLI uses the same image decoding as the dashboard. Heatmaps show
  qualitative feature deviations, not validated segmentation or probability.
- All old dashboard/API behavior is unchanged. UI upload, management,
  product-specific history, batch inspection and multi-category evaluation
  are subsequent phases. No claim of industrial certification or universal
  defect detection.

The synthetic smoke test checks actual tensor/bundle compatibility when
torch/torchvision are available. Random synthetic images are not a benchmark.
