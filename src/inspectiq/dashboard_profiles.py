"""Shared helpers for the product-aware dashboard (independent of Streamlit)."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import re
import tempfile

from .profiles import (MIN_NORMAL, MAX_NORMAL, IMAGE_EXTENSIONS, fit_profile,
                       read_profile, validate_product_id)
from .visuals import MAX_BYTES

# A distinct internal key; it cannot collide with a valid custom product ID.
LEGACY_KEY = "@bottle"
MAX_UPLOAD_TOTAL = 256 * 1024 * 1024


@dataclass(frozen=True)
class Product:
    key: str
    label: str
    model: Path
    history: Path
    metadata: dict | None = None

    @property
    def ready(self):
        return self.model.is_file()


def catalog(artifact_dir):
    """Always preserve access to the original bottle model and history."""
    artifact_dir = Path(artifact_dir)
    products = [Product(LEGACY_KEY, "Bottle · original benchmark",
                        artifact_dir / "model_bundle.pt",
                        artifact_dir / "inspection_history.sqlite3")]
    warnings = []
    root = artifact_dir / "products"
    if root.is_dir():
        for folder in sorted(root.iterdir()):
            if not folder.is_dir() or folder.name.startswith("."):
                continue
            try:
                info = read_profile(folder.name, root)
                threshold = float(info["thresholds"]["patch"])
                if not 0 <= threshold < float("inf"):
                    raise ValueError("Invalid patch threshold")
                if not isinstance(info["normal_count"], int):
                    raise ValueError("Invalid normal count")
                products.append(Product(folder.name, folder.name,
                    folder / "model_bundle.pt", folder / "inspection_history.sqlite3", info))
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                warnings.append(f"Unavailable profile {folder.name}: {exc}")
    return products, warnings


def safe_filename(name):
    """Metadata and staging names never use a user-supplied directory."""
    name = (str(name or "upload")).replace("\\", "/").split("/")[-1]
    return name[:255] or "upload"


def fit_uploaded_profile(product_id, uploads, artifact_dir, *, progress=None, fitter=None):
    """Stage reference uploads in a temporary directory and call the existing fitter."""
    validate_product_id(product_id)
    artifact_dir = Path(artifact_dir)
    base = artifact_dir / "model_bundle.pt"
    root = artifact_dir / "products"
    if not base.is_file():
        raise FileNotFoundError("Original encoder bundle missing.")
    if (root / product_id).exists():
        raise FileExistsError("Product ID already exists. Choose a new ID.")
    uploads = list(uploads)
    if not MIN_NORMAL <= len(uploads) <= MAX_NORMAL:
        raise ValueError(f"Provide {MIN_NORMAL}-{MAX_NORMAL} verified normal images.")
    total = 0
    with tempfile.TemporaryDirectory(prefix="inspectiq-calibration-") as tmp:
        for i, upload in enumerate(uploads):
            name = safe_filename(upload.name)
            suffix = Path(name).suffix.lower()
            if suffix not in IMAGE_EXTENSIONS:
                raise ValueError(f"Unsupported file extension: {name}")
            data = upload.getvalue()
            if not data or len(data) > MAX_BYTES:
                raise ValueError(f"Empty image or exceeds 12 MB: {name}")
            total += len(data)
            if total > MAX_UPLOAD_TOTAL:
                raise ValueError("Reference uploads exceed the 256 MiB batch limit.")
            # Numeric prefix avoids collisions; sanitized basename is recognizable.
            stem = re.sub(r"[^a-zA-Z0-9_.-]", "_", Path(name).stem)[:120] or "image"
            (Path(tmp) / f"{i+1:03d}_{stem}{suffix}").write_bytes(data)
        return (fitter or fit_profile)(product_id, Path(tmp), base_model=base,
                                        root=root, progress=progress)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verified_evaluation(product):
    """Display only a report tied to the exact active product model and metadata."""
    if product.metadata is None:
        return None
    folder = product.model.parent
    path = folder / "evaluation.json"
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    if (report.get("evaluation_schema_version") != 1
        or report.get("product_id") != product.key
        or report.get("model_sha256") != file_hash(product.model)
        or report.get("profile_sha256") != file_hash(folder / "profile.json")
        or float(report["threshold"]) != float(product.metadata["thresholds"]["patch"])):
        raise ValueError("Evaluation does not match the current product model and metadata.")
    return report
