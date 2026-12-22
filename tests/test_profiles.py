import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from src.inspectiq.profiles import (validate_product_id, split_indices,
    image_hash, image_paths, load_image, calibration_threshold, read_profile,
    fit_profile)

class ProfileTests(unittest.TestCase):
    def test_id_validation(self):
        self.assertEqual(validate_product_id("gear-01"), "gear-01")
        for bad in ("../gear", "C:/gear", "UPPER", "con", "lpt1", "", "a"*49, "a/b"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_product_id(bad)

    def test_split_is_disjoint_complete_and_stable(self):
        ref, val = split_indices(20)
        self.assertEqual((len(ref), len(val)), (15, 5))
        self.assertFalse(set(ref) & set(val))
        self.assertEqual(set(ref + val), set(range(20)))
        self.assertEqual((ref, val), split_indices(20))

    def test_minimum_and_fraction(self):
        for count in (0, 19, 251):
            with self.assertRaises(ValueError):
                split_indices(count)
        with self.assertRaises(ValueError):
            split_indices(20, val_fraction=.9)

    def test_threshold(self):
        self.assertAlmostEqual(calibration_threshold([0, .1, .2, .3, .4]), .38)
        for scores in ([1, 2, 3], [0, 0, 0, 0, np.nan], [0, 0, 0, 0, -1]):
            with self.assertRaises(ValueError):
                calibration_threshold(scores)

    def test_duplicates_across_file_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a.png", Path(tmp)/"b.bmp"
            image = Image.new("RGB", (20, 20), (20, 40, 60))
            image.save(a)
            image.save(b)
            self.assertEqual(image_hash(load_image(a)), image_hash(load_image(b)))

    def test_input_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                image_paths(Path(tmp))

    def test_read_profile_requires_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"gear"
            p.mkdir()
            (p/"profile.json").write_text(json.dumps({"product_id":"gear","profile_schema_version":1}))
            with self.assertRaises(FileNotFoundError):
                read_profile("gear", Path(tmp))

    def test_real_engine_roundtrip_synthetic(self):
        try:
            import torch
            from torchvision import models
            from src.inspectiq.engine import InspectionEngine
        except (ImportError, RuntimeError, OSError) as exc:
            self.skipTest(f"Compatible torch/torchvision not installed: {exc}")
        # No downloaded weights or real dataset: structural smoke test only.
        # Random backbone cannot establish anomaly-detection quality.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            torch.manual_seed(42)
            encoder = torch.nn.Sequential(*list(models.resnet18(weights=None).children())[:7])
            base = p/"base.pt"
            torch.save({"schema_version":1, "encoder_state_dict":encoder.state_dict(),
                        "patch_bank":torch.nn.functional.normalize(torch.randn(4,256),dim=1),
                        "thresholds":{"patch":.1}}, base)
            before = base.read_bytes()
            normals = p/"normals"; normals.mkdir()
            rng = np.random.default_rng(42)
            for i in range(20):
                Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(normals/f"{i}.png")
            root = p/"products"
            result = fit_profile("gear", normals, base_model=base, root=root)
            self.assertEqual((result["reference_count"], result["calibration_count"]), (15,5))
            self.assertEqual(before, base.read_bytes())
            profile = read_profile("gear", root)
            engine = InspectionEngine(root/"gear"/"model_bundle.pt")
            score = engine.predict(load_image(normals/"0.png"))
            self.assertTrue(np.isfinite(score["score"]))
            self.assertEqual(profile["thresholds"]["patch"], score["threshold"])
            # Check calibration scores are identical to the existing v1 scorer.
            for record in profile["records"]:
                if record["split"] == "calibration":
                    actual = engine.predict(load_image(normals/record["filename"]))["score"]
                    self.assertAlmostEqual(actual, record["patch_score"], places=5)
            with self.assertRaises(FileExistsError):
                fit_profile("gear", normals, base_model=base, root=root)

if __name__ == "__main__":
    unittest.main()
