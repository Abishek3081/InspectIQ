"""Evaluate a product profile on separately labeled test images."""
import argparse
import json
from pathlib import Path
from src.inspectiq.evaluation import evaluate_profile
from src.inspectiq.profiles import DEFAULT_ROOT, product_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product", required=True)
    parser.add_argument("--test-dir", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        output = args.output or product_dir(args.product, args.root) / "evaluation.json"
        if output.exists():
            raise FileExistsError(f"{output} already exists. Use --output with a new filename.")
        report = evaluate_profile(args.product, args.test_dir, root=args.root,
                                  progress=lambda s: print(s, flush=True))
        payload = json.dumps(report, indent=2, allow_nan=False)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
        print(json.dumps({"product_id": report["product_id"], "threshold": report["threshold"],
                          **report["metrics"]}, indent=2, allow_nan=False))
        print(f"Saved: {output}")
    except Exception as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
