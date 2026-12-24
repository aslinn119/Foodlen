"""CLI for a single image or a five-value CLIP vector."""

import argparse
import json

from .api import MODES, from_clip, predict_rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image")
    source.add_argument(
        "--clip", type=float, nargs=5, metavar=("GRAMS", "KCAL", "PROTEIN", "FAT", "CARBS")
    )
    parser.add_argument("--mode", choices=MODES, default="B6")
    args = parser.parse_args()
    try:
        result = (
            predict_rgb(args.image, args.mode)
            if args.image is not None
            else from_clip(args.clip, args.mode)
        )
    except (OSError, ValueError, ModuleNotFoundError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
