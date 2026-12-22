"""Create an independent normal-only product profile."""
import argparse
import json
from pathlib import Path
from src.inspectiq.profiles import fit_profile, BASE_MODEL, DEFAULT_ROOT

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product", required=True, help="Unique ID, e.g. demo-mug")
    parser.add_argument("--normal-dir", required=True, type=Path, help="Folder of 20-250 distinct defect-free images")
    parser.add_argument("--base-model", type=Path, default=BASE_MODEL)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.25)
    args = parser.parse_args()
    try:
        profile = fit_profile(args.product, args.normal_dir, base_model=args.base_model,
                              root=args.root, seed=args.seed, val_fraction=args.validation_fraction,
                              progress=lambda s: print(s, flush=True))
    except Exception as exc:
        parser.exit(1, f"Calibration failed: {exc}\n")
    summary = {k: profile[k] for k in ("product_id", "normal_count", "reference_count",
                "calibration_count", "patch_bank_size", "thresholds", "evaluation_status", "warnings")}
    print(json.dumps(summary, indent=2))
    print(f"Saved: {args.root / args.product}")

if __name__ == "__main__":
    main()
