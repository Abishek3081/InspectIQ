import json
from io import BytesIO
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from api_v2 import create_app
from src.inspectiq.dashboard_profiles import file_hash


def png():
    data = BytesIO()
    Image.new("RGB", (8, 8), "white").save(data, format="PNG")
    return data.getvalue()


class FakeEngine:
    def __init__(self, path):
        self.threshold = .05 if Path(path).parent.name != "metal-nut" else .2
    def predict(self, image):
        score = .1
        return {"score": score, "decision": "ANOMALY" if score > self.threshold else "NORMAL",
                "threshold": self.threshold, "latency_ms": 1, "heatmap": np.zeros((2, 2))}


def make_profile(root, key, threshold=.05):
    folder = root / key
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "model_bundle.pt").write_bytes(b"fixture")
    metadata = {"profile_schema_version":1, "product_id":key, "normal_count":20,
                "reference_count":15, "calibration_count":5, "thresholds":{"patch":threshold}}
    (folder / "profile.json").write_text(json.dumps(metadata), encoding="utf-8")
    return folder, metadata


class ProductAPITest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "model_bundle.pt").write_bytes(b"base")
        (self.root / "report.json").write_text(json.dumps({"dataset":"bottle-fixture"}))
        self.profiles = self.root / "products"
        self.folder, _ = make_profile(self.profiles, "metal-nut", .2)
        self.other, _ = make_profile(self.profiles, "brush", .05)
        self.staged = []
        def fitter(key, path, **kw):
            self.staged.append(path)
            self.assertEqual(len(list(path.glob("*.png"))), 20)
            self.assertEqual(kw["base_model"], self.root / "model_bundle.pt")
            return make_profile(kw["root"], key)[1]
        self.client = TestClient(create_app(self.root, FakeEngine, fitter))

    def tearDown(self):
        self.client.close()
        self.temp.cleanup()

    def _predict(self, key, content=None):
        return self.client.post(f"/products/{key}/predict?include_heatmap=true",
                                files={"file": ("sample.png", png() if content is None else content, "image/png")})

    def _create(self, key, *, count=20, confirm="true"):
        return self.client.post("/products", data={"product_id": key, "confirm_normal":confirm},
            files=[("files", (f"{i}.png", png(), "image/png")) for i in range(count)])

    def test_catalog_legacy_and_custom(self):
        response = self.client.get("/products")
        self.assertEqual(response.status_code, 200)
        self.assertEqual({p["product_id"] for p in response.json()["products"]},
                         {"@bottle","brush","metal-nut"})
        self.assertEqual(self.client.get("/products/metal-nut").json()["threshold"], .2)
        self.assertEqual(self.client.get("/benchmarks").json()["dataset"], "bottle-fixture")

    def test_predictions_use_independent_thresholds_and_history(self):
        metal = self._predict("metal-nut")
        brush = self._predict("brush")
        self.assertEqual(metal.status_code,200,metal.text)
        self.assertEqual(brush.status_code,200,brush.text)
        self.assertEqual(metal.json()["decision"],"NORMAL")
        self.assertEqual(brush.json()["decision"],"ANOMALY")
        self.assertEqual(brush.json()["heatmap"], [[0,0],[0,0]])
        self.assertEqual(self.client.get("/products/metal-nut/history").json()["inspections"][0]["decision"],"NORMAL")
        self.assertEqual(self.client.get("/products/brush/history").json()["inspections"][0]["decision"],"ANOMALY")
        self.assertEqual(self.client.get("/history").json()["inspections"], [])

    def test_legacy_predict(self):
        result = self.client.post("/predict", files={"file":("legacy.png",png(),"image/png")})
        self.assertEqual(result.status_code,200)
        self.assertEqual(len(self.client.get("/history").json()["inspections"]),1)
        self.assertEqual(self.client.get("/products/brush/history").json()["inspections"],[])

    def test_invalid_and_missing_product(self):
        self.assertEqual(self.client.get("/products/INVALID").status_code,422)
        self.assertEqual(self.client.get("/products/not-present").status_code,404)
        (self.folder / "model_bundle.pt").unlink()
        self.assertEqual(self.client.get("/products/metal-nut").status_code,503)

    def test_bad_upload_and_limit(self):
        self.assertEqual(self._predict("brush", b"not an image").status_code,422)
        self.assertEqual(self._predict("brush", b"0"*(12*1024*1024+1)).status_code,413)
        self.assertEqual(self.client.get("/products/brush/history?limit=0").status_code,422)

    def test_calibrate_and_discover(self):
        response = self._create("new-mug")
        self.assertEqual(response.status_code,201,response.text)
        self.assertEqual(response.json()["reference_count"],15)
        self.assertFalse(self.staged[0].exists())
        self.assertEqual(self.client.get("/products/new-mug").status_code,200)
        self.assertEqual(self._create("new-mug").status_code,409)

    def test_calibration_rejects_invalid_inputs(self):
        self.assertEqual(self._create("mug", count=19).status_code,422)
        self.assertEqual(self._create("mug", confirm="false").status_code,422)
        self.assertEqual(self._create("Bad ID").status_code,422)
        self.assertFalse((self.profiles / "mug").exists())

    def test_benchmark_report_integrity(self):
        self.assertEqual(self.client.get("/products/brush/benchmarks").status_code,404)
        report = {"evaluation_schema_version":1,"product_id":"brush","threshold":.05,
                  "model_sha256":file_hash(self.other / "model_bundle.pt"),
                  "profile_sha256":file_hash(self.other / "profile.json"),
                  "evaluated_at":"test","metrics":{"accuracy":.75}, "limitations":[],
                  "test_dir":"private","predictions":[]}
        (self.other / "evaluation.json").write_text(json.dumps(report),encoding="utf-8")
        response = self.client.get("/products/brush/benchmarks")
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()["metrics"]["accuracy"],.75)
        self.assertNotIn("test_dir",response.json())
        (self.other / "model_bundle.pt").write_bytes(b"changed")
        self.assertEqual(self.client.get("/products/brush/benchmarks").status_code,503)

    def test_openapi(self):
        schema = self.client.get("/openapi.json").json()
        self.assertIn("/products/{product_id}/predict",schema["paths"])
        self.assertIn("/predict",schema["paths"])
        self.assertEqual(schema["info"]["version"],"2.0.0")

if __name__ == "__main__":
    unittest.main()
