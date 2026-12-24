"""Single RGB inference and vectorized calibration for frozen CLIP predictions."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIELDS = ("total_weight_g", "total_calories_kcal", "protein_g", "fat_g", "carbohydrate_g")
MODES = {
    "B5": (0.90, False),
    "B6": (0.90, False),
    "B7": (0.95, False),
    "J90": (0.90, True),
    "J95": (0.95, True),
    "E90": (0.90, True),
    "E95": (0.95, True),
}
POWER, RATIO = 0.7, 0.9  # Frozen by screen.py on grouped development folds.


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(file):
    return json.loads((HERE / file).read_bytes())


def save(file, data):
    with (HERE / file).open("x", encoding="utf8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)


def forward(points, head):
    """Ensemble quantiles with shape (images, fields, quantiles)."""
    inputs = (np.log1p(points) - head["mu"]) / head["sd"]
    estimates = []
    for i in range(len(head["w0"])):
        hidden = inputs
        for layer in range(3):
            hidden = hidden @ head[f"w{layer}"][i].T + head[f"b{layer}"][i]
            if layer < 2:
                hidden = hidden / (1 + np.exp(-np.clip(hidden, -60, 60)))
        estimates.append(np.logaddexp(0, hidden).reshape(len(points), 5, 5))
    return np.sort(np.mean(estimates, axis=0), axis=2) * head["median"][None, :, None]


def shape(points, head, level, efficient=False):
    quantiles = forward(points, head)
    point = quantiles[:, :, 2]
    k = 0 if level == 0.95 else 1
    scale = head["median"]
    left = np.maximum(scale * 0.03, point - quantiles[:, :, k])
    right = np.maximum(scale * 0.03, quantiles[:, :, 4 - k] - point)
    if efficient:
        left = scale * (left / scale) ** POWER * RATIO
        right = scale * (right / scale) ** POWER
    return point, left, right


def scores(points, truth, head, mode):
    center, left, right = shape(points, head, MODES[mode][0], mode.startswith("E"))
    return np.maximum((center - truth) / left, (truth - center) / right)


def limits(points, head, mode, calibration):
    center, left, right = shape(points, head, MODES[mode][0], mode.startswith("E"))
    q = np.asarray(calibration["thresholds"][mode]["q"])
    return center, np.maximum(0, center - left * q), center + right * q


def _check_mode(mode):
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError(f"Choose a mode from {', '.join(MODES)}")


def _validate_files(root, hashes):
    for file, expected in hashes.items():
        if digest(root / file) != expected:
            raise ValueError(f"Frozen file changed: {file}")


@lru_cache(maxsize=1)
def _load(signature):
    # A changed file timestamp invalidates the cached session.
    _validate_files(HERE, read("lock.json"))
    cal = read("thresholds.json")
    if digest(HERE / "freeze.json") != cal["freeze"]:
        raise ValueError("Model/calibration mismatch")
    for mode, (_, joint) in MODES.items():
        q = np.asarray(cal["thresholds"][mode]["q"])
        if q.shape != ((1,) if joint else (5,)) or not np.isfinite(q).all() or (q <= 0).any():
            raise ValueError(f"Invalid threshold: {mode}")
    with np.load(HERE / "head.npz", allow_pickle=False) as archive:
        head = dict(archive)
    return head, cal, digest(HERE / "thresholds.json")[:16]


def _assets():
    files = ("api.py", "head.npz", "plan.json", "freeze.json", "thresholds.json", "lock.json")
    stats = ((HERE / name).stat() for name in files)
    return _load((HERE, tuple((s.st_size, s.st_mtime_ns) for s in stats)))


def from_clip(points, mode="B6"):
    """Calibrate five nonnegative outputs in FIELDS order. No labels are read."""
    _check_mode(mode)
    raw = np.asarray(points)
    if (
        raw.shape != (5,)
        or raw.dtype.kind not in "iuf"
        or not np.isfinite(raw).all()
        or (raw < 0).any()
    ):
        raise ValueError("Expected five finite, nonnegative CLIP numbers")
    head, cal, version = _assets()
    point, low, high = limits(raw[None, :].astype(float), head, mode, cal)
    level, joint = MODES[mode]
    return {
        "model_version": cal["freeze"][:16],
        "calibration_version": f"{version}-{mode}",
        "mode": mode,
        "target_coverage": 0.9,
        "calibration_level": level,
        "scope": "joint_five" if joint else "per_field",
        "fields": {
            key: {
                "point": float(point[0, j]),
                "lower": float(low[0, j]),
                "upper": float(high[0, j]),
                "unit": "kcal" if key == "total_calories_kcal" else "g",
            }
            for j, key in enumerate(FIELDS)
        },
    }


@lru_cache(maxsize=1)
def _encoder():
    """Load the original image backbone once. Its old intervals are not used."""
    from challenge_external.runtime import RESULTS, ROOT, PointPredictor

    base = json.loads((RESULTS / "calibration.json").read_bytes())
    if base["version"] != read("plan.json")["base_version"]:
        raise ValueError("Unexpected CLIP version")
    _validate_files(ROOT, base["inference_dependencies"])
    return PointPredictor()


def predict_rgb(image_path, mode="B6"):
    """Predict all five intervals using a single RGB photograph."""
    _check_mode(mode)
    _assets()
    from PIL import Image

    with Image.open(image_path) as image:
        encoder = _encoder()
        pixels = encoder.tf(image.convert("RGB")).unsqueeze(0)
    return from_clip(encoder.predict_tensors(pixels)["clip"][0], mode)
