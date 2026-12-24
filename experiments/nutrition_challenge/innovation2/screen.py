"""Development-only search for shorter joint intervals with the frozen point model."""

import math

import numpy as np

from .api import HERE, shape
from .run import groups, part, tolerance


def evaluate_level(level, center, left, right, y, scale, folds, blocks):
    # Candidate widths are interpolated geometrically with a constant scale.
    results = []
    for power in (1.0, 0.85, 0.7, 0.5, 1.15):
        for ratio in (1.0, 0.9, 1.1):
            lo = scale * (left / scale) ** power * ratio
            hi = scale * (right / scale) ** power
            residual = np.maximum((center - y) / lo, (y - center) / hi).max(1)
            block_scores = np.array([residual[ix].max() for ix in blocks])
            radii = np.empty(len(y))
            for fold in range(5):
                keep = folds != fold
                cal = residual[keep]
                maxima = block_scores[np.array([keep[ix[0]] for ix in blocks])]
                k = tolerance(len(maxima), level, 0.05)
                radii[~keep] = max(
                    np.sort(cal)[math.ceil((len(cal) + 1) * level) - 1], np.sort(maxima)[k - 1]
                )
            lower = np.maximum(0, center - lo * radii[:, None])
            upper = center + hi * radii[:, None]
            gap = np.maximum(0, np.maximum(lower - y, y - upper))
            results.append(
                {
                    "power": power,
                    "ratio": ratio,
                    "width": float(((upper - lower) / scale).mean()),
                    "score": float(((upper - lower + 20 * gap) / scale).mean()),
                    "covered": int((gap == 0).all(1).sum()),
                }
            )
    return results


def screen():
    ids, x, y = part("select")
    blocks = list(groups(ids).values())
    folds = np.empty(len(y), int)
    for i, j in enumerate(np.random.default_rng(301).permutation(len(blocks))):
        folds[blocks[j]] = i % 5
    with np.load(HERE / "head.npz") as archive:
        head = dict(archive)
    tables = [
        evaluate_level(p, *shape(x, head, p), y, head["median"], folds, blocks)
        for p in (0.9, 0.95)
    ]

    def safe(r, base):
        return (
            r["covered"] >= base["covered"]
            and r["width"] < base["width"]
            and r["score"] <= base["score"]
        )

    eligible = [
        i for i in range(1, len(tables[0])) if all(safe(rows[i], rows[0]) for rows in tables)
    ]
    best = min(eligible, key=lambda i: sum(rows[i]["score"] for rows in tables), default=0)
    return {
        "n": len(ids),
        "groups": len(blocks),
        "eligible": eligible,
        "selected": best,
        "J90": tables[0],
        "J95": tables[1],
    }


if __name__ == "__main__":
    import json

    print(json.dumps(screen(), indent=2))
