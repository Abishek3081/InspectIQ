# Publish InspectIQ

Extract into the existing InspectIQ root. Replace only README.md; docs/benchmark.md and PUBLISH_GUIDE.md are new. Do not replace your working Python code or database.

## 1. Test locally

```powershell
python -m unittest discover -s tests -v
git --version
git status
```

If git status says this is not a Git repository, use git init -b main in the InspectIQ root. If it is already a Git repository, preserve its history and inspect git remote -v before changing a remote.

## 2. Stage source only

```powershell
git add -- README.md PUBLISH_GUIDE.md docs/benchmark.md .gitignore .dockerignore Dockerfile requirements.txt requirements-dashboard.txt requirements-api.txt API_SETUP.md DASHBOARD_SETUP.md app.py api.py predict.py src notebooks tests .streamlit
git diff --cached --stat
git diff --cached --name-only
```

Inspect every staged path. Do not publish .venv/, model weights, downloaded datasets, API keys, credentials, SQLite history, or private information. Inspect notebook cells/outputs for credentials and personal paths. Remove any unintended staged file with git restore --staged <path> (when a prior commit exists), or git rm --cached <path> for a newly staged file; this does not delete the local file.

## 3. Commit

```powershell
git commit -m "Add evaluated visual anomaly detection pipeline and local inference service"
```

If Git prompts for identity, configure your own name and email for this repository. Use your GitHub-provided no-reply email if you prefer not to expose your address.

## 4. Create a new repository

Visit https://github.com/new and create a public repository named InspectIQ when you are comfortable with publishing the checked source. Description: Computer vision anomaly detection with frozen ResNet-18 features, FastAPI, Streamlit and Docker.

Do not initialize the remote with another README, license or .gitignore. Choose a code license only when you are sure you have rights to license the source; dataset rights are separate.

Copy your new repository's HTTPS URL.

```powershell
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/InspectIQ.git
git remote -v
git push -u origin main
```

Replace YOUR_USERNAME with your real username. If an origin already exists, stop and verify it rather than overwriting it blindly. Complete GitHub sign-in if prompted. Never paste an access token in a chat or commit it.

## 5. Verify

Open the repository in your browser. Confirm README, benchmark, notebook, source and tests are visible. Confirm dataset, model artifacts, database and secrets are absent. Use the actual repository link on your resume and portfolio.

Optional: create a screenshot of the benchmark-only dashboard and save it under docs/ after checking that it contains no private information or dataset images. Embed it in README only after the file is present. A short local demo is also useful, subject to the dataset license.

For the resume:
- Developed a normal-only visual anomaly detection pipeline using frozen ResNet-18 embeddings and patch-level nearest-neighbor scoring, achieving 1.00 AUROC and 0.977 F1 on 83 held-out MVTec AD bottle images.
- Built a CPU inference workflow with Streamlit, FastAPI, SQLite inspection history and Docker; verified normal/defective predictions in the running container.
