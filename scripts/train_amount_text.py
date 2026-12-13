"""Same-budget donor-conditional amount heads with optional design descriptions."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from encode_amount_text import WIDTH
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED
from train_pair_readout import backbone
from train_reachable_vertex import prepare
from train_signed_feed import HIGH, LOW, SCALE, K, directions, encode_label

MODES = ("silent", "caption", "shuffled")
BATCH = 256


def rotate(x):
    ids = x.abs().sum(1).nonzero().flatten()
    if len(ids) < 2:
        raise ValueError("Insufficient distinct indices")
    z = x.clone()
    z[ids] = x[ids.roll(len(ids) // 2)]
    return z


def vectors(folder, part, paired):
    root = folder / part
    meta = read(root / "done.json")
    f = root / "features.npy"
    if (
        meta["features"] != digest(f)
        or meta["inputs"]["paired"] != paired
        or meta["inputs"]["code"]
        != digest(Path(__file__).with_name("encode_amount_text.py"))
    ):
        raise ValueError("Different description cache")
    return torch.from_numpy(np.load(f, allow_pickle=False)), meta["n"]


class Amount(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge = nn.Linear(392, 96)
        self.words = nn.Linear(WIDTH, 32, bias=False)
        self.read = nn.Sequential(
            nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, K)
        )

    def forward(self, x, w):
        return self.read(torch.cat((self.edge(x), self.words(w)), 1))


def median(logits):
    dist = logits.double().softmax(1)
    if not torch.isfinite(dist).all():
        raise ValueError("Bad predictive mass")
    j = (dist.cumsum(1) < 0.5).sum(1).clamp_max(K - 1)
    return [
        min(3.0, max(1.1, 1 / (1 - LOW - i * (HIGH - LOW) / (K - 1))))
        for i in j.tolist()
    ]


def collect(rows):
    parts = []
    for i, (a, _, idx, _, _, labels) in enumerate(rows):
        y = labels[:, 1]
        selected = torch.where(y[:, 0] >= 3)[0]
        side = y[selected, 0].long() - 3
        if len(side):
            parts.append(
                (
                    directions(a, idx)[selected, side],
                    torch.full((len(side),), i),
                    y[selected],
                )
            )
    x, index, y = [torch.cat(v) for v in zip(*parts, strict=True)]
    _, hist = encode_label(y)
    return x, index, hist


def fit(folder, m, batch, w, epochs):
    x, idx, hist = batch
    torch.manual_seed(SEED)
    net = Amount()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    history = []
    for e in range(epochs):
        order = torch.randperm(
            len(idx), generator=torch.Generator().manual_seed(SEED + e)
        )
        total = 0.0
        for i in order.split(BATCH):
            y = hist[i]
            logits = net(x[i], w[idx[i]])
            ce = F.cross_entropy(logits, y)
            crps = (
                logits.softmax(1).cumsum(1)[:, :-1] - y.cumsum(1)[:, :-1]
            ).square().mean() * (HIGH - LOW)
            loss = ce + SCALE * crps
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(i)
        sched.step()
        history.append(total / len(idx))
        print(m, e + 1, len(idx), round(history[-1], 5), flush=True)
    path = folder / (m + ".pt")
    with path.open("xb") as f:
        torch.save(net.state_dict(), f)
    return {
        "history": history,
        "weights": digest(path),
        "steps": epochs * math.ceil(len(idx) / BATCH),
    }


def paths(plain, relations, text, part, paired):
    return {
        "code": digest(Path(__file__)),
        "paired": paired,
        "seed": SEED,
        "models": [digest(d / "done.json") for d in (plain, relations, text / part)],
        "helpers": signature(
            (
                "train_signed_feed",
                "train_inverse_gather",
                "train_reachable_vertex",
                "train_pair_readout",
                "predict_pair_readout",
                "encode_amount_text",
                "train_anonymous",
            )
        ),
    }


def run(features, data, serial, plain, relations, text, out, first):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Private home only")
    net, x, cfg = backbone(features, data, serial, plain, "train")
    part = "first" if first else "all"
    w, n = vectors(text, part, cfg["paired"])
    if n != (128 if first else len(x)) or cfg["pilot"]:
        raise ValueError("Unexpected training count")
    folder = out / part
    folder.mkdir(parents=True, exist_ok=True)
    if not first and read(out / "first/protocol.json") != paths(
        plain, relations, text, "first", cfg["paired"]
    ):
        raise ValueError("Different pilot")
    record_json(
        folder / "protocol.json", paths(plain, relations, text, part, cfg["paired"])
    )
    _, rows = prepare(net, x, heads(relations, plain, cfg), data, first)
    batch = collect(rows)
    del rows
    if not first and len(batch[1]) != 55096:
        raise ValueError("Unexpected training targets")
    epochs = 2 if first else 18
    print("prepared", len(batch[1]), flush=True)
    controls = (torch.zeros_like(w[:n]), w[:n], rotate(w[:n]))
    models = {
        m: fit(folder, m, batch, z, epochs)
        for m, z in zip(MODES, controls, strict=True)
    }
    record_json(
        folder / "done.json",
        {
            "models": models,
            "source": digest(folder / "protocol.json"),
            "n": len(batch[1]),
        },
    )
    print("complete", n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "text", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
