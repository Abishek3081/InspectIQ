import tempfile
from pathlib import Path
from io import BytesIO
import unittest
import numpy as np
from PIL import Image
from src.inspectiq.storage import record, history, export_csv
from src.inspectiq.visuals import decode_image, overlay_heatmap

class TestDashboard(unittest.TestCase):
    def test_persistent_history_and_csv(self):
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "history.sqlite3"
            result = {"decision":"ANOMALY","score":0.3,"threshold":0.05,"latency_ms":100.0}
            new_id = record(db, "=example.png", result)
            rows = history(db)
            self.assertEqual(rows[0]["id"], new_id)
            self.assertEqual(rows[0]["decision"], "ANOMALY")
            self.assertIn("'=example.png", export_csv(rows))

    def test_image_decode_and_heatmap(self):
        bio = BytesIO()
        Image.new("RGB", (90,60), (120,120,120)).save(bio, format="PNG")
        image = decode_image(bio.getvalue())
        overlay = overlay_heatmap(image, np.array([[0,0.5],[0.1,0.2]]))
        self.assertEqual(overlay.size, image.size)
        self.assertFalse(np.array_equal(np.asarray(overlay), np.asarray(image)))

    def test_invalid_heatmap(self):
        with self.assertRaises(ValueError):
            overlay_heatmap(Image.new("RGB", (10,10)), np.array([[np.nan]]))

if __name__ == "__main__":
    unittest.main()
