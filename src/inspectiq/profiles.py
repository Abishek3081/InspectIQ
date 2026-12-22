"""Normal-only product calibration; compatible with InspectIQ's v1 engine."""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from .visuals import decode_image, MAX_BYTES

MIN_NORMAL = 20
MAX_NORMAL = 250
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DEFAULT_ROOT = Path("artifacts/products")
BASE_MODEL = Path("artifacts/model_bundle.pt")
_RESERVED = {"con", "prn", "aux", "nul", *[f"com{i}" for i in range(1, 10)],
             *[f"lpt{i}" for i in range(1, 10)]}


def validate_product_id(value: str) -> str:
    # Explicit ASCII IDs work on Windows and prevent directory traversal.
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", value) or value in _RESERVED:
        raise ValueError("Product ID must be 1-48 lowercase ASCII letters, digits, hyphens or underscores; no reserved names.")
    return value


def product_dir(product_id: str, root: Path = DEFAULT_ROOT) -> Path:
    return Path(root) / validate_product_id(product_id)


def load_image(path: Path):
    with Path(path).open("rb") as f:
        return decode_image(f.read(MAX_BYTES + 1))


def image_hash(image) -> str:
    # Reject exact RGB-pixel duplicates, including files with different names
    # or metadata. Near-duplicates still require careful human curation.
    h = hashlib.sha256()
    h.update(f"{image.width}x{image.height}:RGB:".encode())
    h.update(image.tobytes())
    return h.hexdigest()


def image_paths(directory: Path) -> list[Path]:
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"Normal image directory not found: {directory}")
    paths = sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: (p.name.casefold(), p.name),
    )
    if not MIN_NORMAL <= len(paths) <= MAX_NORMAL:
        raise ValueError(f"Provide {MIN_NORMAL}-{MAX_NORMAL} normal images in one folder; found {len(paths)}.")
    return paths


def split_indices(count: int, seed: int = 42, val_fraction: float = 0.25):
    """Separate reference and calibration before scoring; no test data used."""
    if not MIN_NORMAL <= count <= MAX_NORMAL:
        raise ValueError(f"Need {MIN_NORMAL}-{MAX_NORMAL} distinct normal images.")
    if not 0.2 <= val_fraction <= 0.4:
        raise ValueError("Validation fraction must be between 0.2 and 0.4.")
    indices = list(range(count))
    random.Random(seed).shuffle(indices)
    n_val = max(5, math.ceil(count * val_fraction))
    return sorted(indices[n_val:]), sorted(indices[:n_val])


def calibration_threshold(scores) -> float:
    """Same 95th-percentile operating rule as v1; not a guaranteed FPR."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1 or len(arr) < 5 or not np.isfinite(arr).all() or (arr < 0).any():
        raise ValueError("Need at least five finite, nonnegative calibration scores.")
    return float(np.quantile(arr, 0.95))


def fit_profile(
    product_id: str, normal_dir: Path, *, base_model: Path = BASE_MODEL,
    root: Path = DEFAULT_ROOT, seed: int = 42, val_fraction: float = 0.25,
    progress=None,
) -> dict:
    """Create one profile. Frozen encoder only; no gradient training.

    No original artifact is modified. The reference bank excludes calibration
    images. Only a model bundle and metadata are persisted (no raw image copies).
    """
    import torch
    import torch.nn.functional as F
    from .engine import InspectionEngine

    output = product_dir(product_id, root)
    if output.exists():
        raise FileExistsError(f"Profile already exists: {output}. Choose a new product ID to preserve it.")
    paths = image_paths(normal_dir)
    source = Path(base_model)
    def say(message):
        if progress is not None:
            progress(message)
    say("Loading the existing frozen ResNet-18 encoder on CPU...")
    engine = InspectionEngine(source)
    maps = []
    records = []
    seen = {}
    with torch.inference_mode():
        for i, path in enumerate(paths):
            try:
                image = load_image(path)
                digest = image_hash(image)
                if digest in seen:
                    raise ValueError(f"Exact duplicate of {seen[digest]}; remove one copy.")
                seen[digest] = path.name
                fmap = engine.encoder(engine.preprocess(image).unsqueeze(0)).cpu().float()
                if not torch.isfinite(fmap).all():
                    raise ValueError("Non-finite encoder features.")
                maps.append(fmap)
                records.append({"filename": path.name, "rgb_sha256": digest})
            except Exception as exc:
                raise ValueError(f"{path.name}: {exc}") from exc
            say(f"Extracted features {i+1}/{len(paths)}")

        ref_idx, val_idx = split_indices(len(maps), seed, val_fraction)
        ref_maps = torch.cat([maps[i] for i in ref_idx])
        c = ref_maps.shape[1]
        all_patches = F.normalize(ref_maps.permute(0, 2, 3, 1).reshape(-1, c), dim=1)
        generator = torch.Generator().manual_seed(seed)
        count = min(4096, len(all_patches))
        bank = all_patches[torch.randperm(len(all_patches), generator=generator)[:count]].contiguous()
        global_bank = F.normalize(ref_maps.mean(dim=(2, 3)), dim=1)
        patch_scores, global_scores = [], []
        say(f"Calibrating with {len(val_idx)} separate normal images...")
        for i in val_idx:
            fmap = maps[i]
            _, _, h, w = fmap.shape
            patches = F.normalize(fmap.permute(0, 2, 3, 1).reshape(-1, c), dim=1)
            # Identical scoring rule to existing InspectionEngine.predict.
            distances = (1 - (patches @ bank.T).max(dim=1).values).clamp_min(0)
            patch_scores.append(float(distances.topk(max(1, int(0.05*h*w))).values.mean()))
            vec = F.normalize(fmap.mean(dim=(2, 3)), dim=1)
            global_scores.append(float((1 - (vec @ global_bank.T).max(dim=1).values).clamp_min(0).item()))
        thresholds = {"patch": calibration_threshold(patch_scores),
                      "global": calibration_threshold(global_scores)}
        # Keep the existing v1 schema and serialize CPU tensors.
        bundle = {
            "schema_version": 1,
            "encoder_state_dict": {k: v.detach().cpu() for k, v in engine.encoder.state_dict().items()},
            "patch_bank": bank.cpu(),
            "global_bank": global_bank.cpu(),
            "thresholds": thresholds,
            "seed": seed,
        }

    for i in ref_idx:
        records[i]["split"] = "reference"
    for i, score in zip(val_idx, patch_scores):
        records[i]["split"] = "calibration"
        records[i]["patch_score"] = score
    warnings = [
        "Calibration is not independent performance evaluation; test on unseen normal and defective images.",
        "Exact duplicates are rejected, but near-duplicate images can still undermine validation.",
        "Scores are feature distances, not calibrated defect probabilities.",
    ]
    if len(val_idx) < 20:
        warnings.append("Fewer than 20 calibration images: the 95th percentile is especially uncertain. Prefer 80+ diverse normal images total.")
    source_hash = hashlib.sha256()
    with source.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            source_hash.update(chunk)
    profile = {
        "profile_schema_version": 1, "product_id": product_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "encoder": "Frozen ResNet-18 layer3 from supplied InspectIQ v1 bundle",
        "base_model_sha256": source_hash.hexdigest(),
        "normal_count": len(paths), "reference_count": len(ref_idx),
        "calibration_count": len(val_idx), "seed": seed,
        "validation_fraction": val_fraction, "patch_bank_size": count,
        "threshold_rule": "95th percentile of separate normal calibration scores",
        "thresholds": thresholds, "calibration_patch_scores": patch_scores,
        "model_filename": "model_bundle.pt", "records": records,
        "warnings": warnings, "evaluation_status": "not_evaluated",
    }
    # Exclusive profile creation; never overwrite existing models.
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    bundle_path = output / "model_bundle.pt"
    report_path = output / "profile.json"
    try:
        torch.save(bundle, bundle_path)
        # Check actual saved bundle reloads in the v1 engine.
        reloaded = InspectionEngine(bundle_path)
        if reloaded.bank.shape != bank.shape or reloaded.threshold != thresholds["patch"]:
            raise RuntimeError("Saved profile validation failed.")
        report_path.write_text(json.dumps(profile, indent=2, allow_nan=False), encoding="utf-8")
    except Exception:
        for p in (report_path, bundle_path):
            p.unlink(missing_ok=True)
        output.rmdir()
        raise
    return profile


def read_profile(product_id: str, root: Path = DEFAULT_ROOT) -> dict:
    directory = product_dir(product_id, root)
    profile = json.loads((directory / "profile.json").read_text(encoding="utf-8"))
    if profile.get("profile_schema_version") != 1 or profile.get("product_id") != product_id:
        raise ValueError("Invalid product profile.")
    if not (directory / "model_bundle.pt").is_file():
        raise FileNotFoundError("Product model bundle is missing.")
    return profile
