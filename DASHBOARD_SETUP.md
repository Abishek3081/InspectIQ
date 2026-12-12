# Local dashboard upgrade
Extract this ZIP directly into your existing InspectIQ project root. It adds files and does not overwrite the original model engine, notebook, or model artifacts.
From the active virtual environment run:
```powershell
python -m pip install -r requirements-dashboard.txt
python -m unittest discover -s tests -p "test_dashboard.py"
python -m streamlit run app.py
```
The dashboard loads artifacts/model_bundle.pt and artifacts/report.json, and optionally artifacts/confusion_matrices.png. It can use data/normal_sample.png and data/defect_sample.png, or uploaded PNG/JPEG/WEBP/BMP files. Up to 20 images per batch.
The SQLite database is created in artifacts/ and is ignored by the starter project's .gitignore. Do not publish dataset images or private data without the applicable permissions. The dashboard shows qualitative heatmaps, not validated segmentation masks. Stop the server using Ctrl+C.
