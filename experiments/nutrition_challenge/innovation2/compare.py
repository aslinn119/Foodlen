"""Reproduce frozen B0-B4 comparisons from the six shipped prediction files."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .api import FIELDS

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / "protocol.json").read_bytes())


DOMAINS = {
    "OmniFood8K": ("results", 2267, 1700),
    "MetaFood3D": ("metafood_extension", 75, 75),
    "NutritionVerse": ("nutritionverse_extension", 30, 30),
}


def read(folder, split):
    ext = ".jsonl" if folder == "results" else ".json"
    name = f"{folder}/{split}_predictions{ext}"
    raw = (ROOT.parent / "challenge_external" / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPEC["inputs"][name]:
        raise ValueError(name)
    if ext == ".jsonl":
        rows = [json.loads(line) for line in raw.splitlines()]
        ids = [r["scene_id"] for r in rows]
        x = [r["points"]["clip"] for r in rows]
        y = [[r["target"][k] for k in FIELDS] for r in rows]
    else:
        data = json.loads(raw)
        ids, y = data["ids"], data["targets"]
        x = data["points"]["clip_lora" if folder == "nutritionverse_extension" else "clip"]
    x, y = np.asarray(x, float), np.asarray(y, float)
    assert x.shape == y.shape == (len(ids), 5)
    assert np.isfinite([x, y]).all() and min(x.min(), y.min()) >= 0
    return ids, x, y


def point_scale(x, method, fit):
    point = np.maximum(0, x * fit["a"] + fit["b"]) if method in ("B1", "B4") else x
    scale = np.sqrt(0.25 + point / fit["median"]) if method in ("B3", "B4") else 1.0
    return point, scale


def intervals(x, method, fit):
    point, scale = point_scale(np.asarray(x), method, fit)
    q = np.asarray(fit["offsets"][method])
    lo, hi = np.maximum(0, point + q[:, None, :] * scale)
    return point, lo, hi


def calibrate(x, y, cx, cy):
    slopes, intercepts = [], []
    for j in range(5):
        design = np.column_stack([x[:, j], np.ones(len(x))])
        a, b = np.linalg.lstsq(design, y[:, j], rcond=None)[0]
        slopes.append(a)
        intercepts.append(b)
    n = len(cx)
    rank = (9 * (n + 1) + 9) // 10
    left, right = (n + 1) // 20, (19 * (n + 1) + 19) // 20
    assert 1 <= left < right <= n
    fit = {
        "a": slopes,
        "b": intercepts,
        "median": np.maximum(1e-6, np.median(y, axis=0)).tolist(),
        "n": n,
        "ranks": [rank, left, right],
        "offsets": {},
    }
    for method in ["B0", "B1", "B2", "B3", "B4"]:
        point, scale = point_scale(cx, method, fit)
        residual = (cy - point) / scale
        if method == "B2":
            offsets = np.sort(residual, axis=0)[[left - 1, right - 1]]
        else:
            radius = np.sort(abs(residual), axis=0)[rank - 1]
            offsets = np.array([-radius, radius])
        fit["offsets"][method] = offsets.tolist()
    return fit


def measure(domain, split, ids, x, y, fit):
    rows = []
    for method in fit["offsets"]:
        point, lo, hi = intervals(x, method, fit)
        assert np.all(lo <= hi)
        for j, field in enumerate(FIELDS):
            error = point[:, j] - y[:, j]
            low = lo[:, j] - y[:, j]
            high = y[:, j] - hi[:, j]
            width = hi[:, j] - lo[:, j]
            score = width + 20 * np.maximum(0, np.maximum(low, high))
            below, above = np.flatnonzero(low > 0), np.flatnonzero(high > 0)
            rows.append(
                {
                    "domain": domain,
                    "split": split,
                    "method": method,
                    "field": field,
                    "n": len(ids),
                    "mae": float(abs(error).mean()),
                    "mse": float((error**2).mean()),
                    "coverage": 1 - (len(below) + len(above)) / len(ids),
                    "width": float(width.mean()),
                    "interval_score": float(score.mean()),
                    "below": len(below),
                    "above": len(above),
                    "point_outside": int(
                        ((point[:, j] < lo[:, j]) | (point[:, j] > hi[:, j])).sum()
                    ),
                    "below_ids": [ids[i] for i in below],
                    "above_ids": [ids[i] for i in above],
                }
            )
    return rows


def save(name, obj):
    (ROOT / name).write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8"
    )


def main():
    frozen = {}
    metrics = []
    for domain, (folder, n, m) in DOMAINS.items():
        ids, x, y = read(folder, "calibration")
        order = sorted(
            range(len(ids)),
            key=lambda i: hashlib.sha256((SPEC["seed"] + "|" + ids[i]).encode()).digest(),
        )
        dev, cal, val = order[:n], order[n : n + m], order[n + m :]
        assert len(cal) == m and len(set(ids)) == len(ids)
        fit = calibrate(x[dev], y[dev], x[cal], y[cal])
        roles = {
            role: [ids[i] for i in indices]
            for role, indices in [("fit", dev), ("calibration", cal), ("internal", val)]
        }
        frozen[domain] = {"roles": roles, "fit": fit}
    save("frozen.json", frozen)
    for domain, (folder, n, m) in DOMAINS.items():
        roles, fit = frozen[domain]["roles"], frozen[domain]["fit"]
        ids, x, y = read(folder, "calibration")
        if roles["internal"]:
            index = {v: i for i, v in enumerate(ids)}
            val = [index[v] for v in roles["internal"]]
            metrics.extend(measure(domain, "internal", roles["internal"], x[val], y[val], fit))
        eids, ex, ey = read(folder, "evaluation")
        assert len(set(ids + eids)) == len(ids) + len(eids)
        metrics.extend(measure(domain, "historical", eids, ex, ey, fit))
    assert len(metrics) == 100
    save("metrics.json", metrics)


if __name__ == "__main__":
    if (ROOT / "metrics.json").exists() or (ROOT / "frozen.json").exists():
        raise SystemExit("Use python -m innovation2.verify for the existing frozen results.")
    main()
