# InspectIQ v2 — independent product evaluation

Extract the four files into the existing InspectIQ root after installing the
product-calibration upgrade. No existing files are replaced. No extra package
installation is required.

```powershell
python -m unittest discover -s tests -v
python evaluate_product.py --product metal-nut --test-dir data/mvtec/metal_nut/test
```

Test images must be arranged in a `good/` folder and at least one defect-type
folder. All supported images in those folders are evaluated; `good` is the
negative class and every other group is a positive (anomalous) class. Supply
correctly labeled folders and independent images.

One engine instance is used for the entire evaluation. The saved threshold is
never fitted to test labels. Exact RGB-pixel duplicates and overlap with
reference/calibration images cause an error rather than being silently dropped.

Reports include image-level confusion counts, precision/recall/F1, balanced
accuracy, AUROC, average precision, per-category counts and individual
predictions. Null precision means no positive predictions. Latencies cover model
prediction only, not initialization or file decoding. Hashes identify the model
and metadata evaluated. The profile is not modified.

Default output: `artifacts/products/metal-nut/evaluation.json`.
To preserve previous results, a rerun requires a new path, e.g.
`--output artifacts/products/metal-nut/evaluation_run2.json`.

Do not tune thresholds on this test set and then claim the same test results as
independent performance. This is retrospective image-level evaluation, not a
guarantee of reliable production inspection, and does not validate segmentation.
