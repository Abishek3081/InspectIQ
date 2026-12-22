"""Independent image-level evaluation of a fixed InspectIQ product profile."""
from __future__ import annotations

from datetime import datetime, timezone
from itertools import groupby
import hashlib
import math
from pathlib import Path

import numpy as np

from .profiles import DEFAULT_ROOT, IMAGE_EXTENSIONS, image_hash, load_image, product_dir, read_profile


def discover_test_images(test_dir):
    """MVTec-style layout: good/ and one or more defect directories."""
    root = Path(test_dir)
    if not root.is_dir():
        raise ValueError(f"Test directory not found: {root}")
    groups = {}
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        files = sorted(p for p in folder.iterdir()
                       if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if files:
            groups[folder.name] = files
    if not groups.get("good") or not any(k != "good" for k in groups):
        raise ValueError("Test folder must contain good/ and at least one defect folder with images.")
    return [(group, path) for group, paths in groups.items() for path in paths]


def _ratio(n, d):
    return n / d if d else None


def summarize(rows):
    """Image-level metrics; ANOMALY is the positive class."""
    if not rows:
        raise ValueError("No predictions.")
    for r in rows:
        if r["expected"] not in {"NORMAL", "ANOMALY"} or r["decision"] not in {"NORMAL", "ANOMALY"}:
            raise ValueError("Invalid label.")
        if not math.isfinite(r["score"]) or r["score"] < 0:
            raise ValueError("Invalid anomaly score.")
        if not math.isfinite(r["latency_ms"]) or r["latency_ms"] < 0:
            raise ValueError("Invalid latency.")
    tn = sum(r["expected"] == r["decision"] == "NORMAL" for r in rows)
    tp = sum(r["expected"] == r["decision"] == "ANOMALY" for r in rows)
    fp = sum(r["expected"] == "NORMAL" and r["decision"] == "ANOMALY" for r in rows)
    fn = sum(r["expected"] == "ANOMALY" and r["decision"] == "NORMAL" for r in rows)
    positives, negatives = tp + fn, tn + fp
    if not (positives and negatives):
        raise ValueError("Metrics require both normal and anomalous test images.")
    # Group identical scores, so all ties cross each threshold together.
    # AUC = trapezoidal area under ROC; AP = stepwise area under precision-recall.
    roc_auc = ap = 0.0
    cumulative_tp = cumulative_fp = 0
    ordered = sorted(rows, key=lambda r: r["score"], reverse=True)
    for _, tied in groupby(ordered, key=lambda r: r["score"]):
        block = list(tied)
        block_tp = sum(r["expected"] == "ANOMALY" for r in block)
        block_fp = len(block) - block_tp
        old_tpr = cumulative_tp / positives
        cumulative_tp += block_tp
        cumulative_fp += block_fp
        roc_auc += (block_fp / negatives) * (old_tpr + cumulative_tp / positives) / 2
        ap += (block_tp / positives) * cumulative_tp / (cumulative_tp + cumulative_fp)
    breakdown = {}
    for r in rows:
        counts = breakdown.setdefault(r["group"], {"images": 0, "normal": 0, "anomaly": 0, "correct": 0})
        counts["images"] += 1
        counts[r["decision"].lower()] += 1
        counts["correct"] += int(r["decision"] == r["expected"])
    for counts in breakdown.values():
        counts["accuracy"] = counts["correct"] / counts["images"]
    return {
        "test_count": len(rows), "normal_count": negatives, "defect_count": positives,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "accuracy": (tn + tp) / len(rows),
        "precision": _ratio(tp, tp + fp),
        "recall": tp / positives, "specificity": tn / negatives,
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "balanced_accuracy": (tp / positives + tn / negatives) / 2,
        "false_positive_rate": fp / negatives, "false_negative_rate": fn / positives,
        "roc_auc": min(1.0, max(0.0, roc_auc)),
        "average_precision": min(1.0, max(0.0, ap)),
        "median_inference_ms": float(np.median([r["latency_ms"] for r in rows])),
        "p95_inference_ms": float(np.quantile([r["latency_ms"] for r in rows], 0.95)),
        "by_group": breakdown,
    }


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate_profile(product_id, test_dir, *, root=DEFAULT_ROOT, progress=None, engine_factory=None):
    """Apply the existing threshold, without fitting or changing the profile."""
    profile = read_profile(product_id, root)
    folder = product_dir(product_id, root)
    model = folder / "model_bundle.pt"
    profile_path = folder / "profile.json"
    profile_digest = _sha256(profile_path)
    model_digest = _sha256(model)
    records = profile.get("records", [])
    known = {r.get("rgb_sha256") for r in records}
    if None in known or len(known) != profile.get("normal_count") or len(records) != len(known):
        raise ValueError("Profile is missing valid unique calibration/reference hashes.")
    images = discover_test_images(test_dir)
    if engine_factory is None:
        from .engine import InspectionEngine
        engine_factory = InspectionEngine
    engine = engine_factory(model)
    threshold = float(profile["thresholds"]["patch"])
    if not math.isfinite(threshold) or threshold < 0 or float(engine.threshold) != threshold:
        raise ValueError("Profile threshold does not match loaded model.")
    seen = set()
    rows = []
    for i, (group, path) in enumerate(images, 1):
        image = load_image(path)
        digest = image_hash(image)
        relative = path.relative_to(Path(test_dir)).as_posix()
        if digest in known:
            raise ValueError(f"Test image overlaps calibration/reference data: {relative}")
        if digest in seen:
            raise ValueError(f"Exact duplicate within test set: {relative}")
        seen.add(digest)
        prediction = engine.predict(image)
        score = float(prediction["score"])
        decision = prediction["decision"]
        if float(prediction["threshold"]) != threshold or decision != ("ANOMALY" if score > threshold else "NORMAL"):
            raise ValueError(f"Inconsistent threshold or decision: {relative}")
        rows.append({
            "file": relative, "group": group, "rgb_sha256": digest,
            "expected": "NORMAL" if group == "good" else "ANOMALY",
            "decision": decision, "score": score,
            "latency_ms": float(prediction["latency_ms"]),
        })
        if progress is not None and (i % 10 == 0 or i == len(images)):
            progress(f"Evaluated {i}/{len(images)}")
    metrics = summarize(rows)
    if _sha256(profile_path) != profile_digest or _sha256(model) != model_digest:
        raise RuntimeError("Profile or model changed during evaluation.")
    return {
        "evaluation_schema_version": 1, "product_id": product_id,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "profile_sha256": profile_digest, "model_sha256": model_digest,
        "threshold": threshold, "positive_class": "ANOMALY",
        "test_dir": str(test_dir), "metrics": metrics, "predictions": rows,
        "limitations": [
            "Fixed-threshold retrospective image-level evaluation, not production validation.",
            "Exact pixel overlap checks cannot detect near-duplicates or guarantee independence.",
            "Inference latency excludes file decoding and model initialization.",
            "No pixel-level localization evaluation.",
        ],
    }
