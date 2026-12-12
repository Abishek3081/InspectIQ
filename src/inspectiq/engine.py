"""CPU inference using a fitted InspectIQ model bundle."""
from pathlib import Path
import time
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

class InspectionEngine:
    def __init__(self, artifact_path: str | Path):
        path = Path(artifact_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Model bundle not found: {path}. Run the Colab benchmark first."
            )
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        if bundle.get("schema_version") != 1:
            raise ValueError("Unsupported model bundle schema")
        backbone = models.resnet18(weights=None)
        self.encoder = torch.nn.Sequential(*list(backbone.children())[:7]).eval()
        self.encoder.load_state_dict(bundle["encoder_state_dict"], strict=True)
        self.bank = bundle["patch_bank"].float()
        self.threshold = float(bundle["thresholds"]["patch"])
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> dict:
        start = time.perf_counter()
        tensor = self.preprocess(image.convert("RGB")).unsqueeze(0)
        feature = self.encoder(tensor)
        n, c, h, w = feature.shape
        patches = F.normalize(feature.permute(0, 2, 3, 1).reshape(-1, c), dim=1)
        distances = (1 - (patches @ self.bank.T).max(dim=1).values).clamp_min(0)
        k = max(1, int(0.05 * h * w))
        score = float(distances.topk(k).values.mean())
        return {
            "decision": "ANOMALY" if score > self.threshold else "NORMAL",
            "score": score,
            "threshold": self.threshold,
            "heatmap": distances.reshape(h, w).numpy(),
            "latency_ms": (time.perf_counter() - start) * 1000,
        }
