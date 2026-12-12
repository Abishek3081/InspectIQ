"""Local command-line demo. Usage: python predict.py path/to/bottle.png"""
import argparse
from pathlib import Path
from PIL import Image
from src.inspectiq.engine import InspectionEngine

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=Path("artifacts/model_bundle.pt"))
    args = parser.parse_args()
    engine = InspectionEngine(args.model)
    with Image.open(args.image) as im:
        result = engine.predict(im)
    for key, value in result.items():
        if key != "heatmap":
            print(f"{key}: {value}")

if __name__ == "__main__":
    main()
