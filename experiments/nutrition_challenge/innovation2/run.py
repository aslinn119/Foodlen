"""Two distinct steps. Calibration never loads original evaluation predictions."""

import functools
import json
import math
import operator
import sys

import numpy as np

from . import compare as c
from .api import FIELDS, HERE, MODES, digest, limits, read, save, scores


def groups(ids):
    refs = read("component_sets.json")
    ix = {}
    for j, s in enumerate(ids):
        ix.setdefault(tuple(refs[s]) or (s,), []).append(j)
    return ix


def lock_model():
    save(
        "lock.json",
        {
            key: digest(HERE / key)
            for key in ("freeze.json", "thresholds.json", "api.py", "head.npz", "plan.json")
        },
    )


def check():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    roles = read("group_roles.json")
    assert sorted(functools.reduce(operator.iadd, roles.values(), [])) == sorted(
        read("component_sets.json")
    )
    seen = set()
    for k, n in zip(["fit", "select", "calibrate", "evaluate"], [3694, 697, 640, 637]):
        assert len(roles[k]) == n
        g = groups(roles[k])
        assert not seen.intersection(g)
        seen.update(g)
    for f, h in read("freeze.json")["hashes"].items():
        if digest(HERE / f) != h:
            raise ValueError(f)
    return roles


def part(k):
    ids = read("group_roles.json")[k]
    path = HERE.parent / "challenge_external/results/calibration_predictions.jsonl"
    assert (
        digest(path) == read("protocol.json")["inputs"]["results/calibration_predictions.jsonl"]
    )
    needed = set(ids)
    lookup = {}
    for line in path.read_bytes().splitlines():
        r = json.loads(line)
        if r["scene_id"] in needed:
            lookup[r["scene_id"]] = r
    return (
        ids,
        np.array([lookup[s]["points"]["clip"] for s in ids]),
        np.array([[lookup[s]["target"][k] for k in FIELDS] for s in ids]),
    )


def tolerance(n, p, delta):
    # Minimum k such that P(Bin(n,p) >= k) <= delta.
    tail = 0.0
    for k in range(n, 0, -1):
        tail += math.comb(n, k) * p**k * (1 - p) ** (n - k)
        if tail > delta:
            return k + 1
    raise ValueError("invalid quantile")


def compute():
    check()
    ids, x, y = part("calibrate")
    with np.load(HERE / "head.npz") as archive:
        h = dict(archive)
    group = groups(ids)
    out = {}
    for mode, (p, joint) in MODES.items():
        s = scores(x, y, h, mode)
        if joint:
            s = s.max(1, keepdims=True)
        mat = np.stack([s[ix].max(0) for ix in group.values()])
        rank = math.ceil((len(s) + 1) * p)
        q = np.sort(s, axis=0)[rank - 1]
        k = None
        if mode != "B5":
            k = tolerance(len(mat), p, 0.05 if joint else 0.01)
            assert k <= len(mat)
            q = np.maximum(q, np.sort(mat, axis=0)[k - 1])
        out[mode] = {
            "q": q.tolist(),
            "group_rank": k,
            "scene_rank": rank,
            "groups": len(group),
            "scenes": len(s),
        }
    return {"freeze": digest(HERE / "freeze.json"), "thresholds": out}


def measure(ids, y, p, lo, hi):
    assert np.isfinite([lo, hi, p]).all() and (lo <= hi).all()
    covered = (y >= lo) & (y <= hi)
    result = {"n": len(ids), "all_five": int(covered.all(1).sum()), "fields": {}}
    for j, k in enumerate(FIELDS):
        error = p[:, j] - y[:, j]
        a = lo[:, j] - y[:, j]
        b = y[:, j] - hi[:, j]
        gap = np.maximum(0, np.maximum(a, b))
        width = hi[:, j] - lo[:, j]
        i = int(gap.argmax())
        result["fields"][k] = {
            "mae": float(abs(error).mean()),
            "mse": float((error**2).mean()),
            "coverage": float(covered[:, j].mean()),
            "width": float(width.mean()),
            "interval_score": float((width + 20 * gap).mean()),
            "below_ids": [s for s, m in zip(ids, a > 0) if m],
            "above_ids": [s for s, m in zip(ids, b > 0) if m],
            "worst": {
                "id": ids[i],
                "truth": y[i, j],
                "point": p[i, j],
                "lower": lo[i, j],
                "upper": hi[i, j],
            } if gap[i] > 0 else None,
        }
    return result


def evaluate():
    check()
    with np.load(HERE / "head.npz") as archive:
        h = dict(archive)
    cal = read("thresholds.json")
    assert cal["freeze"] == digest(HERE / "freeze.json")
    _, x, y = part("fit")
    _, cx, cy = part("calibrate")
    base = c.calibrate(x, y, cx, cy)
    out = {}
    for split in ["internal", "historical"]:
        ids, x, y = part("evaluate") if split == "internal" else c.read("results", "evaluation")
        assert len(ids) == len(set(ids)) and len(ids) == (637 if split == "internal" else 2368)
        if split == "historical":
            assert not set(ids) & set(read("component_sets.json"))
        result = {}
        for mode in list(base["offsets"]) + list(MODES):
            preds = (
                c.intervals(x, mode, base)
                if mode in base["offsets"]
                else limits(x, h, mode, cal)
            )
            r = measure(ids, y, *preds)
            result[mode] = r
            print(
                split,
                mode,
                r["all_five"],
                np.round([v["coverage"] for v in r["fields"].values()], 4),
                np.round([v["width"] for v in r["fields"].values()], 2),
            )
        out[split] = result
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["calibrate"]:
        save("thresholds.json", compute())
        lock_model()
    elif sys.argv[1:] == ["evaluate"]:
        save("results90.json", evaluate())
    else:
        raise ValueError("calibrate or evaluate")
