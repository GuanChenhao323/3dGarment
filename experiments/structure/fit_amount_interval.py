"""Train paired mean-error and tolerance-aware multipliers inside the proposal hull."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.structure import interpolation_examples as source

old = source.old
STUDY = "fit_amount_interval"
WIDTH = {"mean4": 4, "tolerance4": 4, "mean6": 6, "tolerance6": 6}


class Mixer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.net = nn.Sequential(
            nn.Linear(width + 3, 32), nn.SiLU(), nn.Linear(32, width)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].bias[0] = 2.0

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != 9:
            raise ValueError("Expected six estimates and three context values")
        v = x[:, : self.width]
        h = torch.cat([v.log(), x[:, 6:]], 1)
        return (self.net(h).softmax(1) * v).sum(1)


def objective(key, e, epoch, epochs):
    if key not in WIDTH:
        raise ValueError("Unknown model")
    if key.startswith("mean"):
        return F.smooth_l1_loss(e / 30, torch.zeros_like(e), beta=0.1)
    s = 30.0 * 10 ** (-epoch / (epochs - 1))
    return -torch.exp(-0.5 * (e / s).square()).mean()


def load(root, small=False):
    out = root / STUDY / ("small" if small else "full")
    tag = old.read(out / "protocol.json")
    done = old.read(out / "done.json")
    if (
        tag["code"] != old.digest(Path(__file__))
        or done["source"] != old.digest(out / "protocol.json")
        or tag["spec"] != old.digest(source.SPEC)
        or tag["small"] != small
    ):
        raise ValueError("Fit changed")
    models = {}
    for k, w in WIDTH.items():
        p = out / (k + ".pt")
        if old.digest(p) != done["weights"][k]:
            raise ValueError("Weights changed")
        net = Mixer(w).double()
        net.load_state_dict(torch.load(p, weights_only=True, map_location="cpu"))
        models[k] = net.eval()
    return models


def init(width, n):
    torch.manual_seed(1212)
    net = Mixer(width).double()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n, eta_min=0.0003)
    return net, opt, sched


def run(root, small):
    old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    size = "small" if small else "full"
    inputs = root / source.STUDY / size
    out = root / STUDY / size
    meta = old.read(inputs / "protocol.json")
    done = old.read(inputs / "done.json")
    if (
        meta["small"] != small
        or meta["code"] != old.digest(Path(source.__file__))
        or done["source"] != old.digest(inputs / "protocol.json")
        or done["file"] != old.digest(inputs / "examples.npy")
    ):
        raise ValueError("Examples changed")
    tag = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(source.SPEC),
        "examples": old.digest(inputs / "done.json"),
        "small": small,
        "seed": 1212,
    }
    if not small:
        pilot = out.parent / "small"
        load(root, True)
        if old.read(pilot / "replay.json") != {
            "verified": old.digest(pilot / "done.json")
        }:
            raise ValueError("Missing pilot")
        tag["pilot"] = old.digest(pilot / "done.json")
    out.mkdir(parents=True, exist_ok=True)
    old.record_json(out / "protocol.json", tag)
    a = np.load(inputs / "examples.npy", allow_pickle=False)
    if (
        a.shape != (done["n"], 13)
        or not np.isfinite(a).all()
        or (a[:, 0] % 5).any()
        or (a[:, 11] <= 1).any()
        or (a[:, 12] < 0).any()
        or len(np.unique(a[:, :2], axis=0)) != len(a)
    ):
        raise ValueError("Wrong calibration data")
    data = torch.from_numpy(a)
    epochs = 2 if small else 24
    models = {k: init(w, epochs) for k, w in WIDTH.items()}
    generator = torch.Generator().manual_seed(1212)
    history = []
    for ep in range(epochs):
        order = torch.randperm(len(data), generator=generator)
        loss = {k: 0.0 for k in WIDTH}
        for ids in order.split(128):
            b = data[ids]
            x, r, y = b[:, 2:11], b[:, 11], b[:, 12]
            for k, (net, opt, _) in models.items():
                opt.zero_grad(set_to_none=True)
                err = (net(x) - r) * y / r
                obj = objective(k, err, ep, epochs)
                obj.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                loss[k] += float(obj.detach()) * len(ids)
        for _, _, s in models.values():
            s.step()
        history.append({k: v / len(data) for k, v in loss.items()})
        if small or (ep + 1) % 6 == 0:
            print("epoch", ep + 1, len(data), flush=True)
    replay = (out / "done.json").exists()
    weights = {}
    for k, (net, _, _) in models.items():
        p = out / (k + ".pt")
        if p.exists():
            saved = torch.load(p, weights_only=True, map_location="cpu")
            if any(not torch.equal(saved[n], t) for n, t in net.state_dict().items()):
                raise ValueError("Training not deterministic")
        elif replay:
            raise ValueError("Lost prior weights")
        else:
            torch.save(net.state_dict(), p)
        weights[k] = old.digest(p)
    old.record_json(
        out / "done.json",
        {
            "source": old.digest(out / "protocol.json"),
            "weights": weights,
            "history": history,
        },
    )
    load(root, small)
    receipt = old.digest(out / "done.json")
    if small and replay:
        old.record_json(out / "replay.json", {"verified": receipt})
    print(size, receipt, "replay", replay, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--small", action="store_true")
    run(**vars(p.parse_args()))
