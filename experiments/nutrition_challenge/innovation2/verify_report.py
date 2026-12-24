"""Independently verify the original three-domain B0-B4 results."""

import functools
import json
import math
import operator
import statistics as st

import numpy as np

from .compare import DOMAINS, FIELDS, ROOT, read


def verify():
    metrics = json.loads((ROOT / "metrics.json").read_bytes())
    frozen = json.loads((ROOT / "frozen.json").read_bytes())
    for domain, (folder, nd, nc) in DOMAINS.items():
        ids, x, y = read(folder, "calibration")
        eids, ex, ey = read(folder, "evaluation")
        roles = frozen[domain]["roles"]
        fit = frozen[domain]["fit"]
        assert sorted(functools.reduce(operator.iadd, roles.values(), [])) == sorted(
            ids
        ) and set(ids).isdisjoint(eids)
        lookup = {k: i for i, k in enumerate(ids)}
        dev, cal, val = [
            [lookup[k] for k in roles[role]] for role in ("fit", "calibration", "internal")
        ]
        assert len(dev) == nd and len(cal) == nc
        for j in range(5):
            a, b = st.linear_regression(x[dev, j].tolist(), y[dev, j].tolist())
            np.testing.assert_allclose(
                [a, b, st.median(y[dev, j])], [fit["a"][j], fit["b"][j], fit["median"][j]]
            )
        for split in ["internal", "historical"] if val else ["historical"]:
            keys, xx, yy = (
                (roles["internal"], x[val], y[val]) if split == "internal" else (eids, ex, ey)
            )

            for j in [1, 3, 0, 2, 4]:
                for idx in range(5):
                    code = f"B{idx}"
                    (record,) = [
                        r
                        for r in metrics
                        if (r["domain"], r["split"], r["method"], r["field"])
                        == (domain, split, code, FIELDS[j])
                    ]

                    def transform(v, fit=fit, j=j, idx=idx):
                        p = max(0.0, fit["a"][j] * v + fit["b"][j]) if idx in (1, 4) else v
                        s = math.sqrt(0.25 + p / fit["median"][j]) if idx in (3, 4) else 1.0
                        return p, s

                    scores = []
                    for i in cal:
                        p, s = transform(x[i, j])
                        scores.append((y[i, j] - p) / s)
                    radius = sorted(map(abs, scores))[math.ceil(0.9 * (nc + 1)) - 1]
                    lower, u = -radius, radius
                    if idx == 2:
                        lower = sorted(scores)[math.floor(0.05 * (nc + 1)) - 1]
                        u = sorted(scores)[math.ceil(0.95 * (nc + 1)) - 1]
                    np.testing.assert_allclose([lower, u], np.array(fit["offsets"][code])[:, j])
                    below, above, values = [], [], []
                    for key, v, t in zip(keys, xx[:, j], yy[:, j], strict=True):
                        p, s = transform(v)
                        lo, hi = max(0.0, p + lower * s), max(0.0, p + u * s)
                        if t < lo:
                            below.append(key)
                        if t > hi:
                            above.append(key)
                        values.append(
                            [
                                abs(p - t),
                                (p - t) ** 2,
                                lo <= t <= hi,
                                hi - lo,
                                hi - lo + 20 * max(lo - t, t - hi, 0),
                                int(p < lo or p > hi),
                            ]
                        )
                    assert below == record["below_ids"] and above == record["above_ids"]
                    assert [len(keys), len(below), len(above)] == [
                        record[k] for k in ("n", "below", "above")
                    ]
                    np.testing.assert_allclose(
                        np.mean(values, axis=0)[:5],
                        [
                            record[k]
                            for k in ("mae", "mse", "coverage", "width", "interval_score")
                        ],
                    )
                    assert sum(v[-1] for v in values) == record["point_outside"]
    print("PASS original 100 B0-B4 rows and all miss IDs")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run verification without -O")
    verify()
