"""Learn total stitch count and its decomposition from frozen image features."""

import argparse
import hashlib
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import LIMIT, plan
from torch import nn
from torch.nn import functional as F
from train_pair_readout import backbone

from experiments.structure import count_vote as vote

old = vote.old
model = vote.model
SPEC = Path("docs/contact-count-selector.md")
FIT = "fit_contact_counts"
K = LIMIT // 2 + 1
ARMS = ("direct", "joint")


def amounts(stitches):
    total = len(stitches)
    contacts = len({tuple(sorted((a[0], b[0]))) for a, b, _ in stitches})
    if not 1 <= contacts <= total < K:
        raise ValueError("Invalid stitch count")
    return total, contacts, total - contacts


def labels(data, small):
    path = data / "shapes.npz"
    if old.digest(path) != old.read(data / "protocol.json")["files"][path.name]:
        raise ValueError("Changed shapes")
    with np.load(path, allow_pickle=False) as f:
        tokens = f["steps"][:, 0]
        offsets = f["offsets"]
    if len(offsets) != 10001 or offsets[0] != 0 or offsets[-1] != len(tokens):
        raise ValueError("Training offsets")
    n = 128 if small else 10000
    y = torch.tensor(
        [amounts(plan(tokens[a:b].tolist())[1]) for a, b in pairwise(offsets[: n + 1])]
    )
    if int(y[:, 0].sum()) != (3971 if small else 301662):
        raise ValueError("Incorrect number of stitches")
    return y


def network():
    return nn.Sequential(
        nn.Linear(1440, 192),
        nn.SiLU(),
        nn.Dropout(0.2),
        nn.Linear(192, 3 * K),
        nn.Unflatten(1, (3, K)),
    )


def objective(out, y, arm):
    losses = F.cross_entropy(out.transpose(1, 2), y, reduction="none").mean(0)
    return (losses[0] if arm == "direct" else losses.mean()), losses.detach()


def fit(x, y, epochs, arm):
    torch.manual_seed(1212)
    gen = torch.Generator().manual_seed(1212)
    net = network()
    optim = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs, eta_min=0.0003)
    history = []
    for epoch in range(epochs):
        totals = torch.zeros(3, dtype=torch.double)
        for j in torch.randperm(len(y), generator=gen).split(64):
            loss, values = objective(net(x[j]), y[j], arm)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()
            totals += values * len(j)
        history.append((totals / len(y)).tolist())
        sched.step()
        print(arm, epoch + 1, history[-1], flush=True)
    return net.state_dict(), history


def prepare(features, data, serial, plain, paired, split):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, split)
    if (
        cfg["pilot"]
        or cfg["paired"] != old.digest(paired / "paired.json")
        or x.shape != ((10000 if split == "train" else 500), 1440)
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Wrong features")
    return x.float(), {
        "spec": old.digest(SPEC),
        "code": old.digest(Path(__file__)),
        "modules": [old.digest(Path(m.__file__)) for m in (vote, model, old)],
        "helpers": model.signature(
            (
                "anonymous_pattern",
                "edge_program",
                "train_pair_readout",
                "train_serial_plain",
                "mate_image_features",
            )
        ),
        "cfg": cfg,
        "targets": old.digest(data / "protocol.json"),
        "weights": old.digest(plain / "done.json"),
    }


def digest(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def run(features, data, serial, plain, paired, root, small):
    old.private(root)
    x, meta = prepare(features, data, serial, plain, paired, "train")
    out = root / FIT / ("small" if small else "full")
    stamp = {**meta, "small": small}
    if not small:
        pilot = out.parent / "small"
        if old.read(pilot / "protocol.json") != {**meta, "small": True} or old.read(
            pilot / "replay.json"
        ) != {"verified": old.digest(pilot / "done.json")}:
            raise ValueError("Pilot not reproduced")
        stamp["pilot"] = old.digest(pilot / "done.json")
    out.mkdir(parents=True, exist_ok=True)
    old.record_json(out / "protocol.json", stamp)
    y = labels(data, small)
    freq = [torch.bincount(t, minlength=K).tolist() for t in y.T]
    print(
        "support",
        len(y),
        y.sum(0).tolist(),
        [sum(v > 0 for v in row) for row in freq],
        flush=True,
    )
    replay = (out / "done.json").exists()
    weights = {}
    history = {}
    for arm in ARMS:
        state, history[arm] = fit(x[: len(y)], y, 2 if small else 12, arm)
        path = out / (arm + ".pt")
        if path.exists():
            prev = torch.load(path, map_location="cpu", weights_only=True)
            if set(prev) != set(state) or any(
                not torch.equal(prev[k], v) for k, v in state.items()
            ):
                raise ValueError("Training mismatch")
        elif replay:
            raise ValueError("Missing model")
        else:
            torch.save(state, path)
        weights[arm] = old.digest(path)
    old.record_json(
        out / "done.json",
        {
            "source": old.digest(out / "protocol.json"),
            "weights": weights,
            "hist": history,
            "freq": freq,
            "labels": digest(y),
        },
    )
    receipt = old.digest(out / "done.json")
    if small and replay:
        old.record_json(out / "replay.json", {"verified": receipt})
    print(out.name, receipt, "replay", replay, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "data", "serial", "plain", "paired", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--small", action="store_true")
    run(**vars(cli.parse_args()))
