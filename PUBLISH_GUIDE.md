# Update the existing InspectIQ GitHub repository to v2.0

This package replaces README.md, docs/benchmark.md and PUBLISH_GUIDE.md, and
adds CHANGELOG.md. It does not modify code, data, model bundles, or history.

## 1. Verify the installed project

```powershell
python -m unittest discover -s tests -v
git status --short
git remote -v
git ls-files -- artifacts data
```

Expect 41 tests to pass on the existing PyTorch environment. If tests fail or
raw data/model files appear in the tracked paths, resolve before committing.
Only placeholder files should normally be tracked beneath artifacts/ or data/.
The current remote should point to the existing InspectIQ repository.

## 2. Stage only the release files

```powershell
git add -- README.md PUBLISH_GUIDE.md CHANGELOG.md docs/benchmark.md calibrate.py inspect_product.py evaluate_product.py app_v2.py api_v2.py Dockerfile.v2 PHASE1_PRODUCT_CALIBRATION.md PHASE1_EVALUATION.md PHASE2_DASHBOARD.md PHASE3_API.md src/inspectiq/profiles.py src/inspectiq/evaluation.py src/inspectiq/dashboard_profiles.py tests/test_profiles.py tests/test_evaluation.py tests/test_dashboard_profiles.py tests/test_api_v2.py
git --no-pager diff --cached --name-only
git --no-pager diff --cached --stat
```

Review all staged files. Do not commit raw images, model artifacts, personal
inspection logs, passwords, tokens, downloads or temporary environments.
Review any additional intended source changes individually before staging.
Do not reinitialize the repository, overwrite the remote, or force-push.

## 3. Commit and push

```powershell
git commit -m "Upgrade InspectIQ with normal-only multi-product calibration and inspection"
git push origin main
```

After the push succeeds, optionally create a release tag, if it does not
already exist:

```powershell
git tag -a v2.0.0 -m "InspectIQ 2.0 - configurable product inspection"
git push origin v2.0.0
```

Verify the GitHub repository reflects the new README and source files.
No dataset images, artifacts or private logs are included in this update.
The code and dataset licensing arrangements are distinct.

## Suggested repository description

Normal-only configurable visual anomaly inspection with ResNet-18, Streamlit,
FastAPI, SQLite and Docker; evaluated on three MVTec AD product categories.

## Resume description example

Developed an adaptive visual quality inspection platform that creates
product-specific anomaly profiles from defect-free images using frozen
ResNet-18 features. Evaluated on 240 held-out images across three MVTec AD
categories (0.914–1.000 AUROC) and implemented local CPU inference, visual
evidence, product history and a Dockerized API.

Do not suggest that the system detects every defect or has been deployed in
industrial production.
