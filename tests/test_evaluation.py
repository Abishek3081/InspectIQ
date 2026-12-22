import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
from src.inspectiq.evaluation import summarize, evaluate_profile, discover_test_images
from src.inspectiq.profiles import image_hash


def row(expected, predicted, score):
    return {"expected": expected, "decision": predicted, "score": score,
            "group": "good" if expected == "NORMAL" else "scratch", "latency_ms": 10}


class EvaluationTests(unittest.TestCase):
    def test_known_metrics(self):
        result = summarize([row("NORMAL", "NORMAL", .1), row("NORMAL", "ANOMALY", .7),
                            row("ANOMALY", "NORMAL", .4), row("ANOMALY", "ANOMALY", .9)])
        self.assertEqual(result["confusion"], {"tn": 1, "fp": 1, "fn": 1, "tp": 1})
        self.assertEqual(result["accuracy"], .5)
        self.assertEqual(result["roc_auc"], .75)
        self.assertAlmostEqual(result["average_precision"], 5/6)
        self.assertEqual(result["by_group"]["scratch"]["correct"], 1)

    def test_tied_scores(self):
        result = summarize([row("NORMAL", "NORMAL", .2), row("ANOMALY", "NORMAL", .2)])
        self.assertEqual(result["roc_auc"], .5)
        self.assertEqual(result["average_precision"], .5)
        self.assertIsNone(result["precision"])
        self.assertEqual(result["f1"], 0)

    def test_single_class_and_invalid_score(self):
        with self.assertRaises(ValueError):
            summarize([row("NORMAL", "NORMAL", .1)])
        with self.assertRaises(ValueError):
            summarize([row("ANOMALY", "NORMAL", float("nan"))])

    def test_discovery_requires_both_classes(self):
        with tempfile.TemporaryDirectory() as d:
            good = Path(d) / "good"
            good.mkdir()
            Image.new("RGB", (4, 4)).save(good / "a.png")
            with self.assertRaises(ValueError):
                discover_test_images(d)

    def _fixture(self, directory):
        directory = Path(directory)
        root = directory / "profiles"
        product = root / "metal"
        product.mkdir(parents=True)
        base = Image.new("RGB", (4, 4), (0, 0, 0))
        profile = {"profile_schema_version": 1, "product_id": "metal",
                   "normal_count": 1, "records": [{"rgb_sha256": image_hash(base)}],
                   "thresholds": {"patch": .5}}
        (product / "profile.json").write_text(json.dumps(profile), encoding="utf-8")
        (product / "model_bundle.pt").write_bytes(b"fixture")
        class MockEngine:
            threshold = .5
            def __init__(self, _path): pass
            def predict(self, image):
                score = image.getpixel((0, 0))[0] / 255
                return {"score": score, "decision": "ANOMALY" if score > self.threshold else "NORMAL",
                        "threshold": self.threshold, "latency_ms": 10}
        test = directory / "test"
        (test / "good").mkdir(parents=True)
        (test / "scratch").mkdir()
        Image.new("RGB", (4, 4), (20, 0, 0)).save(test / "good/a.png")
        Image.new("RGB", (4, 4), (220, 0, 0)).save(test / "scratch/a.png")
        return root, test, MockEngine

    def test_fixed_profile_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            root, test, mock = self._fixture(d)
            report = evaluate_profile("metal", test, root=root, engine_factory=mock)
            self.assertEqual(report["metrics"]["accuracy"], 1)
            self.assertEqual(report["metrics"]["test_count"], 2)
            self.assertEqual(report["predictions"][1]["group"], "scratch")

    def test_calibration_overlap(self):
        with tempfile.TemporaryDirectory() as d:
            root, test, mock = self._fixture(d)
            Image.new("RGB", (4, 4)).save(test / "good/b.png")
            with self.assertRaisesRegex(ValueError, "overlaps"):
                evaluate_profile("metal", test, root=root, engine_factory=mock)

    def test_test_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            root, test, mock = self._fixture(d)
            Image.new("RGB", (4, 4), (20, 0, 0)).save(test / "scratch/b.png")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                evaluate_profile("metal", test, root=root, engine_factory=mock)

if __name__ == "__main__":
    unittest.main()
