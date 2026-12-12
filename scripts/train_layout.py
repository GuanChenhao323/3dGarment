"""Predict anonymous panel edge counts independently of pointers and coordinates."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import END, NEXT
from mate_image_features import load
from panel_slots import MAX_EDGES as E
from panel_slots import MAX_PANELS as P
from predict_stitch_program import digest, read, record_json
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_slots import sources


def boundaries(steps, offsets):
    t = steps[:, 0]
    cuts = np.flatnonzero((t == END) | (t == NEXT))
    if (
        offsets[0] != 0
        or offsets[-1] != len(t)
        or not np.array_equal(np.flatnonzero(t == END) + 1, offsets[1:])
    ):
        raise ValueError("Broken boundaries")
    n = np.diff(np.searchsorted(cuts, offsets))
    if np.any((n < 1) | (n > P)):
        raise ValueError("Panel limit")
    m = np.diff(np.r_[-1, cuts]) - 1
    i = np.arange(len(cuts)) - np.repeat(np.cumsum(n) - n, n)
    if np.any((m < 3) | (m > E)) or not np.array_equal(
        steps[cuts, 1:3], np.column_stack((i, m))
    ):
        raise ValueError("Broken edge counts")
    out = torch.zeros(len(n), P, dtype=torch.long)
    out[np.repeat(np.arange(len(n)), n), i] = torch.from_numpy(m)
    return out


class Planner(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(192, 96),
        )
        self.count = nn.Linear(96, P)
        self.previous = nn.Embedding(E + 1, 32)
        self.index = nn.Embedding(P, 16)
        self.left = nn.Embedding(P, 16)
        self.rnn = nn.GRU(160, 128, batch_first=True)
        self.length = nn.Linear(128, E - 2)

    def step(self, z, n, prev, start=0, state=None):
        j = torch.arange(start, start + prev.shape[1])[None].expand_as(prev)
        emb = torch.cat(
            [
                z[:, None].expand(-1, j.shape[1], -1),
                self.previous(prev),
                self.index(j),
                self.left((n[:, None] - 1 - j).clamp_min(0)),
            ],
            -1,
        )
        y, h = self.rnn(emb, state)
        return self.length(y), h

    def loss(self, x, rings):
        z = self.encoder(x)
        n = (rings > 0).sum(1)
        y = rings[:, : int(n.max())]
        out, _ = self.step(z, n, F.pad(y[:, :-1], (1, 0)))
        return F.cross_entropy(self.count(z), n - 1) + F.cross_entropy(
            out.transpose(1, 2), y - 3, ignore_index=-3
        )

    @torch.no_grad()
    def greedy(self, x):
        z = self.encoder(x)
        n = self.count(z).argmax(1) + 1
        prev = torch.zeros_like(n[:, None])
        state = None
        result = []
        for i in range(int(n.max())):
            logits, state = self.step(z, n, prev, i, state)
            prev = logits.argmax(-1) + 3
            result.append(prev)
        return [r[:k].tolist() for r, k in zip(torch.cat(result, 1), n, strict=True)]


def run(features, data, fit, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cfg = sources(data, features)
    x = torch.from_numpy(load(features, "train", cfg["pilot"]))
    mean, std = x.mean(0), x.std(0).clamp_min(0.01)
    x = ((x - mean) / std).clamp(-5, 5)
    if {**cfg, "images": hashlib.sha256(x.numpy().tobytes()).hexdigest()} != read(
        fit / "protocol.json"
    ):
        raise ValueError("Mismatched training set")
    if (
        digest(data / "shapes.npz")
        != read(data / "protocol.json")["files"]["shapes.npz"]
    ):
        raise ValueError("Changed training file")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        offsets = f["offsets"]
        rings = boundaries(f["steps"], offsets)
    if len(x) != len(rings) or len(x) != (128 if cfg["pilot"] else 10000):
        raise ValueError("Unpaired sample")
    net = Planner(x.shape[1])
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "fit": digest(fit / "protocol.json"),
            "code": digest(Path(__file__)),
            "parameters": sum(p.numel() for p in net.parameters()),
        },
    )
    ck = out / "final.pt"
    proof = digest(out / "protocol.json")
    orders = read(fit / "plain/done.json")["orders"]
    if (out / "done.json").exists():
        note = read(out / "done.json")
        if (
            note["weights"] != digest(ck)
            or note["source"] != proof
            or note["orders"] != orders
        ):
            raise ValueError("Conflicting fit")
        return
    epochs = cfg["epochs"]
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    hist = []
    started = time.monotonic()
    for epoch in range(epochs):
        groups = batches(offsets, epoch)
        order = np.concatenate(groups)
        if (
            not np.array_equal(np.sort(order), np.arange(len(x)))
            or hashlib.sha256(order.tobytes()).hexdigest() != orders[epoch]
        ):
            raise ValueError("Different training order")
        total = 0.0
        for idx in groups:
            opt.zero_grad(set_to_none=True)
            loss = net.loss(x[idx], rings[idx])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(idx)
        lr.step()
        hist.append(total / len(x))
        print(
            epoch + 1,
            round(hist[-1], 5),
            round(time.monotonic() - started, 2),
            flush=True,
        )
    torch.save({"net": net.state_dict(), "mean": mean, "std": std}, ck)
    record_json(
        out / "done.json",
        {"source": proof, "weights": digest(ck), "orders": orders, "loss": hist},
    )
    print("complete", len(x), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "fit", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
