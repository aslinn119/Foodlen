"""Optional check using training-side source images only. Run from the base project."""


def main():
    import io
    import json
    import zipfile

    import numpy as np
    import torch
    from PIL import Image

    from challenge_external.runtime import ROOT, PointPredictor

    from .api import HERE, MODES, limits, read

    rows = [
        json.loads(line)
        for line in (HERE.parent / "challenge_external/results/calibration_predictions.jsonl").read_bytes().splitlines()
    ]
    roles = read("group_roles.json")
    required = set(roles["calibrate"] + roles["evaluate"])
    model = PointPredictor()
    h = dict(np.load(HERE / "head.npz"))
    cal = read("thresholds.json")
    actual = []
    expected = []
    with zipfile.ZipFile(ROOT / "0-OminiFood8k.zip") as archive:
        for i in range(0, len(rows), 32):
            group = rows[i : i + 32]
            if not any(r["scene_id"] in required for r in group):
                continue
            imgs = []
            for r in group:
                with Image.open(io.BytesIO(archive.read(r["image_member"]))) as im:
                    imgs.append(model.tf(im.convert("RGB")))
            points = model.predict_tensors(torch.stack(imgs))["clip"]
            for r, a in zip(group, points, strict=True):
                if r["scene_id"] in required:
                    actual.append(a)
                    expected.append(r["points"]["clip"])
    assert len(actual) == len(required) == 1277
    x = np.array(actual)
    ref = np.array(expected)
    print("CLIP max deviation", abs(x - ref).max())
    np.testing.assert_allclose(x, ref, atol=0.10001, rtol=0)
    for mode in MODES:
        delta = abs(np.array(limits(x, h, mode, cal)) - np.array(limits(ref, h, mode, cal)))
        print(mode, "max point/lower/upper difference", delta.max(axis=(1, 2)))
    print("PASS", len(x))


if __name__ == "__main__":
    main()
