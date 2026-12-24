"""Check demo inference or replay all validation and test images."""
import argparse
import json
from pathlib import Path
import numpy as np

from .model import HERE, ROOT, Session, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, help="Folder containing images/ for all 920 photos")
    args = parser.parse_args()
    chosen = json.loads((HERE / "freeze.json").read_bytes())["selected"]
    valid = json.loads((HERE / "val_comparison.json").read_bytes())["new"]
    for key, target in [("micro", "micro_f1"), ("precision", "micro_p"), ("recall", "micro_r")]:
        np.testing.assert_allclose(chosen[key], valid[target], atol=1e-10)

    examples = []
    for split in ("val", "test"):
        data = map(json.loads, (HERE / f"{split}_predictions.jsonl").read_bytes().splitlines())
        for record, item in zip(rows(split), data, strict=True):
            if record["dish_id"] != item["dish_id"]:
                raise ValueError("Unexpected prediction order")
            if args.data_root:
                photo = args.data_root / record["image"]
                if not photo.is_file():
                    raise FileNotFoundError(photo)
            else:
                photo = ROOT / "demo_images" / (record["dish_id"] + ".png")
            if photo.is_file():
                examples.append((photo, item["parsed"]))
    expected = 920 if args.data_root else 4
    if len(examples) != expected:
        raise ValueError(f"Expected {expected} photos, found {len(examples)}")
    session = Session()
    photos, refs = zip(*examples)
    for size in ([16] if args.data_root else [1, 4]):
        for result, ref in zip(session.predict_many(photos, size), refs, strict=True):
            if [i["name"] for i in result["items"]] != [i["name"] for i in ref["items"]]:
                raise ValueError("Ingredient names changed")
            np.testing.assert_allclose([i["weight_g"] for i in result["items"]],
                                       [i["weight_g"] for i in ref["items"]], atol=.101, rtol=0)
            for key in ref:
                if key != "items":
                    np.testing.assert_allclose(result[key], ref[key], atol=.101, rtol=0)
        print("PASS", len(examples), "images, batch size", size, flush=True)


if __name__ == "__main__":
    main()
