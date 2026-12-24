"""Train quantile heads using only fit and select. Never open historical evaluation."""

import numpy as np
import torch
from torch import nn

from .api import HERE, digest, forward, save
from .run import part


def main():
    if (HERE / "freeze.json").exists() or (HERE / "head.npz").exists():
        raise FileExistsError("Train in a clean copy")
    torch.set_num_threads(2)
    _, x, y = part("fit")
    _, v, t = part("select")
    assert len(x) == 3694 and len(v) == 697
    mu = np.log1p(x).mean(0)
    sd = np.log1p(x).std(0)
    med = np.median(y, axis=0)

    def tensors(a, b):
        return torch.Tensor((np.log1p(a) - mu) / sd), torch.Tensor(b / med)

    x, y = tensors(x, y)
    valid, truth = tensors(v, t)
    levels = torch.Tensor([0.025, 0.05, 0.5, 0.95, 0.975])
    w = torch.Tensor([2.0, 1.5, 1.0, 1.5, 2.0])
    history = []
    states = []

    def loss(net, a, b):
        vals = net(a).view(-1, 5, 5)
        e = b[:, :, None] - vals
        return (w * torch.maximum(e * levels, e * (levels - 1))).mean() + 0.05 * torch.relu(
            vals[:, :, :-1] - vals[:, :, 1:]
        ).mean()

    for seed in range(8):
        torch.manual_seed(3300 + seed)
        net = nn.Sequential(
            nn.Linear(5, 64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
            nn.Linear(48, 25),
            nn.Softplus(),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.015)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 100, eta_min=0.0003)
        best = float("inf")
        curve = []
        for _ in range(100):
            for ix in torch.randperm(len(x)).split(192):
                opt.zero_grad(set_to_none=True)
                obj = loss(net, x[ix], y[ix])
                obj.backward()
                opt.step()
            schedule.step()
            with torch.no_grad():
                s = float(loss(net, valid, truth))
            curve.append(s)
            if s < best:
                best = s
                state = {
                    k + str(j): v.detach().numpy().copy()
                    for j, layer in enumerate([net[0], net[2], net[4]])
                    for k, v in [("w", layer.weight), ("b", layer.bias)]
                }
        history.append(curve)
        states.append(state)
        print(seed, 1 + np.argmin(curve), best, flush=True)
    h = dict(
        mu=mu, sd=sd, median=med, **{k: np.stack([r[k] for r in states]) for k in states[0]}
    )
    np.savez_compressed(HERE / "head.npz", **h)
    save("history.json", history)
    keys = [
        "plan.json",
        "train.py",
        "api.py",
        "run.py",
        "head.npz",
        "group_roles.json",
        "component_sets.json",
        "protocol.json",
        "compare.py",
        "screen.py",
    ]
    save(
        "freeze.json",
        {
            "hashes": {k: digest(HERE / k) for k in keys},
            "select_mae": np.abs(forward(v, h)[:, :, 2] - t).mean(0).tolist(),
            "epochs": [int(np.argmin(a)) + 1 for a in history],
        },
    )


if __name__ == "__main__":
    main()
