# InspectIQ v2 — product-aware dashboard

Extract the four files into the existing InspectIQ project root. No files are
replaced. Requires the Phase 1 calibration and evaluation modules and original
Streamlit/SQLite dashboard dependencies. Keep the existing app.py and api.py
unchanged until this preview has been verified.

```powershell
python -m unittest discover -s tests -v
python -m streamlit run app_v2.py
```

## Verify your existing product
- Select metal-nut in the sidebar. Open **Model benchmarks** and confirm the
  reported 115 images, 0.9712 AUROC and 92.17% accuracy from your local report.
- Open **Inspect products**, upload independent images from
  data/mvtec/metal_nut/test/good and a defect folder. Review classifications,
  scores, thresholds and heatmap overlays.
- Open **Inspection history** and verify the new rows. Switch to the original
  bottle profile and confirm its earlier history is unchanged.
- Open **Product profiles** to create another profile from 20–250 verified
  normal images. The uploader needs 12 MB/file or less and 256 MiB total or
  less. Use distinct product IDs; existing profiles are never overwritten.
  The new product is selected after creation.

Calibrations use the original frozen encoder and run on the CPU. Reference
uploads are temporarily staged in the OS temporary directory; cleanup occurs
on normal completion and handled errors. As with any temporary-file workflow,
an abrupt termination can leave a temporary directory. Raw reference images
are not permanently written to the repository. Derived model data and filenames
are persisted. Normal images used for calibration must not be used as
independent test data.

The existing legacy SQLite file is preserved; each new product stores its own
inspection_history.sqlite3 under its artifacts/products/<id> folder. Benchmark
reports are checked against saved profile/model hashes before display. The
original API and original dashboard remain bottle-only during this preview.

Not certified for production quality decisions. Heatmaps are qualitative
feature distances; scores are not defect probabilities.
