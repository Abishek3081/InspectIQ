import json
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from src.inspectiq.dashboard_profiles import (LEGACY_KEY, catalog, safe_filename,
                                               fit_uploaded_profile, file_hash, verified_evaluation)


class Uploaded(BytesIO):
    def __init__(self, name, data):
        super().__init__(data)
        self.name = name


def uploads(n=20, name="normal.png"):
    data = BytesIO()
    Image.new("RGB", (4, 4)).save(data, "PNG")
    return [Uploaded(name, data.getvalue()) for _ in range(n)]


def make_profile(root, key="metal-nut"):
    folder = root / "products" / key
    folder.mkdir(parents=True)
    (folder / "model_bundle.pt").write_bytes(b"fixture")
    profile = {"profile_schema_version": 1, "product_id": key, "normal_count": 20,
               "reference_count": 15, "calibration_count": 5, "thresholds":{"patch":.2}}
    (folder / "profile.json").write_text(json.dumps(profile), encoding="utf-8")
    return folder


class DashboardProfileTests(unittest.TestCase):
    def test_catalog_and_history_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = make_profile(root)
            (root / "products" / "unfinished").mkdir()
            products, warnings = catalog(root)
            self.assertEqual([p.key for p in products], [LEGACY_KEY, "metal-nut"])
            self.assertEqual(products[0].history, root / "inspection_history.sqlite3")
            self.assertEqual(products[1].history, folder / "inspection_history.sqlite3")
            self.assertFalse(products[0].ready)
            self.assertTrue(products[1].ready)
            self.assertEqual(len(warnings), 1)

    def test_filename(self):
        self.assertEqual(safe_filename(r"..\folder\image.png"), "image.png")
        self.assertEqual(safe_filename("../../image.png"), "image.png")
        self.assertEqual(safe_filename(""), "upload")

    def test_upload_staging_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model_bundle.pt").write_bytes(b"base")
            staged = []
            def fake_fit(key, path, **kwargs):
                staged.append(path)
                self.assertEqual(key, "mug")
                self.assertEqual(kwargs["root"], root / "products")
                self.assertEqual(kwargs["base_model"], root / "model_bundle.pt")
                self.assertEqual(len(list(path.glob("*.png"))), 20)
                self.assertTrue((path / "001_normal.png").is_file())
                return {"product_id": key}
            self.assertEqual(fit_uploaded_profile("mug", uploads(), root, fitter=fake_fit),
                             {"product_id":"mug"})
            self.assertFalse(staged[0].exists())
            self.assertEqual((root / "model_bundle.pt").read_bytes(), b"base")

    def test_failed_upload_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model_bundle.pt").write_bytes(b"base")
            staged = []
            def fail_fit(key, path, **kwargs):
                staged.append(path)
                raise RuntimeError("failed")
            with self.assertRaisesRegex(RuntimeError, "failed"):
                fit_uploaded_profile("mug", uploads(), root, fitter=fail_fit)
            self.assertFalse(staged[0].exists())

    def test_invalid_and_existing_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model_bundle.pt").write_bytes(b"base")
            make_profile(root)
            with self.assertRaises(ValueError):
                fit_uploaded_profile("../escape", uploads(), root)
            with self.assertRaises(FileExistsError):
                fit_uploaded_profile("metal-nut", uploads(), root)
            with self.assertRaises(ValueError):
                fit_uploaded_profile("mug", uploads(19), root)

    def test_reject_invalid_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model_bundle.pt").write_bytes(b"base")
            with self.assertRaisesRegex(ValueError, "extension"):
                fit_uploaded_profile("mug", uploads(name="bad.exe"), root)

    def test_evaluation_verifies_model_and_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = make_profile(root)
            product = catalog(root)[0][1]
            self.assertIsNone(verified_evaluation(product))
            report = {"evaluation_schema_version":1, "product_id":product.key,
                      "threshold":.2, "model_sha256":file_hash(product.model),
                      "profile_sha256":file_hash(folder / "profile.json")}
            (folder / "evaluation.json").write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(verified_evaluation(product), report)
            product.model.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "does not match"):
                verified_evaluation(product)

if __name__ == "__main__":
    unittest.main()
