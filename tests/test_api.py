import json
import tempfile
import unittest
from pathlib import Path
from io import BytesIO
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from api import create_app

class FakeEngine:
    """Deterministic test fixture, not a model benchmark."""
    def __init__(self, path):
        pass

    def predict(self, image):
        return {"decision":"NORMAL", "score":0.02, "threshold":0.05,
                "latency_ms":1.0, "heatmap":np.zeros((2,2))}

class APITest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root/"model_bundle.pt").touch()
        (self.root/"report.json").write_text(json.dumps({"dataset":"fixture"}))
        self.client = TestClient(create_app(self.root, FakeEngine))

    def tearDown(self):
        self.client.close()
        self.temp.cleanup()

    @staticmethod
    def png():
        data = BytesIO()
        Image.new("RGB", (32,32), "white").save(data, format="PNG")
        return data.getvalue()

    def test_health(self):
        self.assertTrue(self.client.get("/health").json()["model_file_present"])

    def test_prediction_and_history(self):
        response = self.client.post("/predict?include_heatmap=true",
            files={"file":("item.png",self.png(),"image/png")})
        self.assertEqual(response.status_code,200,response.text)
        result = response.json()
        self.assertEqual(result["decision"],"NORMAL")
        self.assertEqual(result["heatmap"],[[0.0,0.0],[0.0,0.0]])
        saved = self.client.get("/history").json()["inspections"]
        self.assertEqual(saved[0]["id"], result["inspection_id"])

    def test_invalid_image(self):
        response = self.client.post("/predict",files={"file":("bad.png",b"not an image","image/png")})
        self.assertEqual(response.status_code,422)

    def test_missing_model(self):
        (self.root/"model_bundle.pt").unlink()
        response = self.client.post("/predict",files={"file":("x.png",self.png(),"image/png")})
        self.assertEqual(response.status_code,503)

    def test_benchmarks(self):
        self.assertEqual(self.client.get("/benchmarks").json()["dataset"],"fixture")

    def test_history_limit_validation(self):
        self.assertEqual(self.client.get("/history?limit=0").status_code,422)

    def test_oversized_upload(self):
        response = self.client.post("/predict", files={"file":("big.png",b"0"*(12*1024*1024+1),"image/png")})
        self.assertEqual(response.status_code,413)

if __name__ == "__main__":
    unittest.main()
