"""Repeat the five frozen methods on pre-existing component-disjoint roles."""

import functools
import json
import operator
from itertools import combinations

import numpy as np

from . import compare as c

ROOT = c.ROOT


def read(name):
    return json.loads((ROOT / name).read_bytes())


def main():
    ids, x, y = c.read("results", "calibration")
    groups = read("component_sets.json")
    roles = read("group_roles.json")
    prior = read("frozen.json")["OmniFood8K"]["roles"]
    assert len(set(ids)) == 5668 and sorted(
        functools.reduce(operator.iadd, roles.values(), [])
    ) == sorted(ids) == sorted(groups)
    assert [len(roles[k]) for k in ("fit", "select", "calibrate", "evaluate")] == [
        3694,
        697,
        640,
        637,
    ]

    def overlaps(parts):
        sets = {k: {tuple(groups[s]) or (s,) for s in samples} for k, samples in parts.items()}
        return {a + " / " + b: len(sets[a] & sets[b]) for a, b in combinations(sets, 2)}

    assert not any(overlaps(roles).values())
    index = {v: i for i, v in enumerate(ids)}
    tr, ca, ev = [[index[s] for s in roles[k]] for k in ("fit", "calibrate", "evaluate")]
    fit = c.calibrate(x[tr], y[tr], x[ca], y[ca])
    assert fit["ranks"] == [577, 32, 609]
    metrics = c.measure(
        "OmniFood8K", "grouped_retrospective", roles["evaluate"], x[ev], y[ev], fit
    )
    assert len(metrics) == 25
    for row in metrics:
        j = c.FIELDS.index(row["field"])
        p, lower, h = c.intervals(x[ev], row["method"], fit)
        ref = y[ev, j]
        lower = lower[:, j]
        upper = h[:, j]
        score = upper - lower + 20 * (np.maximum(lower - ref, 0) + np.maximum(ref - upper, 0))
        np.testing.assert_allclose(
            [row[k] for k in ["mae", "mse", "coverage", "width", "interval_score"]],
            [
                abs(p[:, j] - ref).mean(),
                ((p[:, j] - ref) ** 2).mean(),
                ((ref >= lower) & (ref <= upper)).mean(),
                (upper - lower).mean(),
                score.mean(),
            ],
        )
        assert row["below_ids"] == [s for s, b in zip(roles["evaluate"], ref < lower) if b]
        assert row["above_ids"] == [s for s, b in zip(roles["evaluate"], ref > upper) if b]
    out = {
        "original_group_overlap": overlaps(prior),
        "group_overlap": overlaps(roles),
        "fit": fit,
        "metrics": metrics,
    }
    path = ROOT / "grouped_metrics.json"
    if path.exists():
        before = read(path.name)
        assert (
            out["group_overlap"] == before["group_overlap"]
            and out["original_group_overlap"] == before["original_group_overlap"]
        )
        for r, a in zip(metrics, before["metrics"], strict=True):
            for k, v in r.items():
                if isinstance(v, float):
                    np.testing.assert_allclose(v, a[k], atol=1e-8)
                else:
                    assert v == a[k]
    else:
        c.save(path.name, out)
    print("PASS grouped split, 25 comparisons, all miss IDs")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run verification without -O")
    main()
