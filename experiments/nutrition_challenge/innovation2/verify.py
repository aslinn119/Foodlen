"""Independent checks of thresholds, observed hits, misses, widths, and point errors."""

import json
import math

import numpy as np

from . import compare as c
from .api import FIELDS, HERE, MODES, POWER, RATIO, digest, forward, from_clip, read
from .run import check, groups, part


def verify():
    from .screen import screen

    trial = screen()
    recorded = read("screen.json")
    for key in ("n", "groups", "eligible", "selected"):
        assert trial[key] == recorded[key]
    for level in ("J90", "J95"):
        for result, saved in zip(trial[level], recorded[level], strict=True):
            for name, value in result.items():
                np.testing.assert_allclose(value, saved[name])
    selected = trial["J90"][trial["selected"]]
    assert (selected["power"], selected["ratio"]) == (POWER, RATIO)
    check()
    for file, sha in read("lock.json").items():
        assert digest(HERE / file) == sha
    ids, x, y = part("calibrate")
    groups_ix = list(groups(ids).values())
    with np.load(HERE / "head.npz") as data:
        h = dict(data)
    config = read("thresholds.json")["thresholds"]
    metrics = read("results90.json")

    assert set(metrics) == {"internal", "historical"}
    assert set(config) == set(MODES)

    def center(a, p, mode):
        quant = forward(a, h)
        pred = quant[:, :, 2]
        i = 1 if p == 0.90 else 0
        minimum = 0.03 * h["median"]
        left = np.maximum(pred - quant[:, :, i], minimum)
        right = np.maximum(quant[:, :, 4 - i] - pred, minimum)
        if mode.startswith("E"):
            selection = read("screen.json")
            spec = selection["J90"][selection["selected"]]
            coefficient = h["median"] ** (1 - spec["power"])
            left = coefficient * left ** spec["power"] * spec["ratio"]
            right = coefficient * right ** spec["power"]
        return pred, left, right

    for mode, (p, joint) in MODES.items():
        pred, lower, u = center(x, p, mode)
        residual = np.where(y > pred, (y - pred) / u, (pred - y) / lower)
        if joint:
            residual = np.amax(residual, axis=1, keepdims=True)
        k = math.ceil((len(ids) + 1) * p)
        q = np.sort(residual, axis=0)[k - 1]
        assert k == config[mode]["scene_rank"]
        if mode != "B5":
            n = len(groups_ix)
            a = 0.05 if joint else 0.01
            prob = [math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(n + 1)]
            rank = next(i + 1 for i in range(n) if math.fsum(prob[: i + 1]) >= 1 - a)
            assert rank == config[mode]["group_rank"]
            largest = np.stack([np.max(residual[ix], axis=0) for ix in groups_ix])
            q = np.maximum(q, np.sort(largest, axis=0)[rank - 1])
        np.testing.assert_allclose(q, config[mode]["q"])
    _, fx, fy = part("fit")
    base = c.calibrate(fx, fy, x, y)
    cuts = np.quantile(x, [0.25, 0.5, 0.75], axis=0)
    qr = {}
    for split in ["internal", "historical"]:
        s, a, t = part("evaluate") if split == "internal" else c.read("results", "evaluation")
        qr[split] = {}
        assert set(metrics[split]) == set(base["offsets"]) | set(MODES)
        for mode, row in metrics[split].items():
            if mode in MODES:
                pred, lower, u = center(a, MODES[mode][0], mode)
                q = np.array(config[mode]["q"])
                low = np.clip(pred - lower * q, 0, None)
                high = pred + u * q
                api = from_clip(a[0], mode)
                for j, k in enumerate(FIELDS):
                    np.testing.assert_allclose(
                        [api["fields"][k][v] for v in ["point", "lower", "upper"]],
                        [pred[0, j], low[0, j], high[0, j]],
                    )
            else:
                pred, low, high = c.intervals(a, mode, base)
            assert len(s) == row["n"] and (low <= high).all()
            good = (low <= t) & (high >= t)
            assert int(np.sum(np.all(good, axis=1))) == row["all_five"]
            qr[split][mode] = {}
            for j, k in enumerate(FIELDS):
                r = row["fields"][k]
                e = pred[:, j] - t[:, j]
                width = high[:, j] - low[:, j]
                distance = abs(np.clip(t[:, j], low[:, j], high[:, j]) - t[:, j])
                assert [sid for sid, v in zip(s, t[:, j] < low[:, j]) if v] == r["below_ids"]
                assert [sid for sid, v in zip(s, t[:, j] > high[:, j]) if v] == r["above_ids"]
                np.testing.assert_allclose(
                    [
                        abs(e).mean(),
                        np.mean(e**2),
                        good[:, j].mean(),
                        width.mean(),
                        width.mean() + 20 * distance.mean(),
                    ],
                    [r[k] for k in ["mae", "mse", "coverage", "width", "interval_score"]],
                )
                if distance.max() == 0:
                    assert r["worst"] is None
                else:
                    i = int(distance.argmax())
                    case = r["worst"]
                    assert case["id"] == s[i]
                    np.testing.assert_allclose(
                        [case[k] for k in ("truth", "point", "lower", "upper")],
                        [t[i, j], pred[i, j], low[i, j], high[i, j]],
                    )
                bins = np.searchsorted(cuts[:, j], a[:, j], side="left")
                qr[split][mode][k] = [
                    {"n": int((bins == i).sum()), "hits": int(good[bins == i, j].sum())}
                    for i in range(4)
                ]
    payload = {"cuts": cuts.tolist(), "results": qr}
    if (HERE / "quartiles.json").exists():
        saved = read("quartiles.json")
        np.testing.assert_allclose(saved["cuts"], cuts)
        assert saved["results"] == qr
    else:
        (HERE / "quartiles.json").write_text(json.dumps(payload, indent=2))
    print(
        "PASS 120 field rows, 24 joint counts, failure IDs, quantile ranks and prediction API"
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run verification without -O")
    from . import grouped, verify_report

    verify()
    verify_report.verify()
    grouped.main()
