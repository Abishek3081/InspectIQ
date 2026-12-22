"""Inspect an image using a calibrated profile; optionally save a heatmap."""
import argparse
import json
from pathlib import Path
from src.inspectiq.profiles import DEFAULT_ROOT, load_image, product_dir, read_profile
from src.inspectiq.visuals import overlay_heatmap

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product", required=True)
    parser.add_argument("image", type=Path)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--overlay", type=Path, help="Optional new PNG path for qualitative evidence overlay")
    args = parser.parse_args()
    try:
        from src.inspectiq.engine import InspectionEngine
        read_profile(args.product, args.root)
        image = load_image(args.image)
        engine = InspectionEngine(product_dir(args.product, args.root) / "model_bundle.pt")
        result = engine.predict(image)
        if args.overlay:
            if args.overlay.suffix.lower() != ".png":
                raise ValueError("Overlay path must end in .png.")
            args.overlay.parent.mkdir(parents=True, exist_ok=True)
            with args.overlay.open("xb") as f:
                overlay_heatmap(image, result["heatmap"]).save(f, format="PNG")
        print(json.dumps({"product_id": args.product, "filename": args.image.name,
                          **{k: v for k, v in result.items() if k != "heatmap"}}, indent=2,
                         allow_nan=False))
        if args.overlay:
            print(f"Saved qualitative overlay: {args.overlay}")
    except Exception as exc:
        parser.exit(1, f"Inspection failed: {exc}\n")

if __name__ == "__main__":
    main()
