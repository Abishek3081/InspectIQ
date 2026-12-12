"""Image decoding and qualitative anomaly visualization."""
from io import BytesIO
import numpy as np
from PIL import Image, ImageOps

MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 16_000_000

def decode_image(data: bytes) -> Image.Image:
    if len(data) > MAX_BYTES:
        raise ValueError("Image must be at most 12 MB.")
    with Image.open(BytesIO(data)) as raw:
        if raw.width * raw.height > MAX_PIXELS:
            raise ValueError("Image exceeds 16 megapixels.")
        if raw.format not in {"PNG", "JPEG", "WEBP", "BMP"}:
            raise ValueError("Unsupported image format.")
        return ImageOps.exif_transpose(raw).convert("RGB")

def overlay_heatmap(image: Image.Image, heatmap: np.ndarray, scale_max: float = 0.5) -> Image.Image:
    """Fixed color scale across images; not a validated segmentation mask."""
    heatmap = np.asarray(heatmap, dtype=np.float32)
    if heatmap.ndim != 2 or not heatmap.size or not np.isfinite(heatmap).all():
        raise ValueError("Expected a finite, two-dimensional anomaly map.")
    if scale_max <= 0:
        raise ValueError("Scale must be positive.")
    base = image.convert("RGB").copy()
    base.thumbnail((850, 850), Image.Resampling.LANCZOS)
    level = np.clip(heatmap / scale_max, 0, 1)
    mask = Image.fromarray(np.uint8(level * 255)).resize(base.size, Image.Resampling.BILINEAR)
    intensity = np.asarray(mask).astype(np.float32) / 255
    # Dark blue -> orange -> bright yellow, with higher opacity at higher distances.
    positions = [0, 0.35, 0.65, 1]
    colors = [[26, 52, 102], [117, 42, 137], [245, 72, 42], [255, 225, 80]]
    rgb = np.stack([np.interp(intensity, positions, [c[i] for c in colors]) for i in range(3)], axis=-1)
    alpha = (0.08 + 0.65 * intensity)[..., None]
    result = np.asarray(base).astype(np.float32) * (1-alpha) + rgb * alpha
    return Image.fromarray(np.uint8(np.clip(result, 0, 255)))
