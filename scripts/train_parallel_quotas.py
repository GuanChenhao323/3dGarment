"""Predict per-panel quotas from image and panel count without feeding previous quotas."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import LIMIT
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_panel_counts import CAP, examples, extract
from train_remaining_counts import order_hash

MAX = LIMIT // 4
SOURCES = (
    "train_anonymous",
    "train_pair_readout",
    "train_panel_counts",
    "train_remaining_counts",
    "anonymous_pattern",
)


class Parallel(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.image = nn.Sequential(
            nn.Linear(dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(192, 64),
        )
        self.count = nn.Linear(64, MAX)
        self.left = nn.Embedding(MAX, 16)
        self.right = nn.Embedding(MAX, 16)
        self.rnn = nn.LSTM(96, 64, bidirectional=True, batch_first=True)
        self.out = nn.Linear(128, 3 * (CAP + 1))

    def fields(self, z, n):
        if not 1 <= n <= MAX:
            raise ValueError("Panel count")
        left = torch.arange(n)
        idx = torch.cat((self.left(left), self.right(left.flip(0))), 1)
        h, _ = self.rnn(
            torch.cat(
                (z[:, None].expand(-1, n, -1), idx[None].expand(len(z), -1, -1)), -1
            )
        )
        return self.out(h).reshape(len(z), n, 3, CAP + 1)

    def loss(self, x, y, count):
        z = self.image(x)
        panels = F.cross_entropy(self.count(z), count - 1)
        span = torch.arange(y.size(1))
        left = span.expand(len(x), -1)
        right = (count[:, None] - 1) - span
        mask = right >= 0
        inputs = torch.cat(
            (
                z[:, None].expand(-1, y.size(1), -1),
                self.left(left),
                self.right(right.clamp_min(0)),
            ),
            -1,
        )
        packed = nn.utils.rnn.pack_padded_sequence(
            inputs, count, batch_first=True, enforce_sorted=False
        )
        states, _ = self.rnn(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(states, batch_first=True)
        logits = self.out(h[mask]).reshape(-1, CAP + 1)
        terms = F.cross_entropy(logits, y[mask].flatten())
        return torch.stack([panels, terms])


def config(data, plain, cfg):
    return {
        "code": digest(Path(__file__)),
        "helpers": signature(SOURCES),
        "seed": SEED,
        "paired": cfg["paired"],
        "training": digest(data / "protocol.json"),
        "plain": digest(plain / "done.json"),
    }


def run(features, data, serial, plain, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    src = data / "shapes.npz"
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and len(x) == 10000
        and len(cfg["orders"]) == 18
        and read(data / "protocol.json")["files"][src.name] == digest(src)
    ):
        raise ValueError("Bad input")
    with np.load(src, allow_pickle=False) as arrays:
        offsets = arrays["offsets"]
        tokens = arrays["steps"][:, 0]
    if len(offsets) != len(x) + 1 or offsets[0] != 0 or offsets[-1] != len(tokens):
        raise ValueError("Incomplete actions")
    if first:
        offsets = offsets[:129]
    records = []
    for a, b in pairwise(offsets):
        p = extract(tokens[a:b].tolist())
        examples(p)
        records.append(torch.tensor(p))
    counts = torch.tensor(list(map(len, records)))
    plans = nn.utils.rnn.pad_sequence(records, batch_first=True)
    orders = (
        [order_hash(batches(offsets, i)) for i in range(2)] if first else cfg["orders"]
    )
    out.mkdir(exist_ok=True, parents=True)
    record_json(out / "protocol.json", config(data, plain, cfg))
    stamp = digest(out / "protocol.json")
    if not first:
        load(out, data, plain, cfg, x, True)
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=False)
    torch.manual_seed(SEED)
    net = Parallel(x.size(1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    print("train", len(records), counts.sum().item(), flush=True)
    for e, ref in enumerate(orders):
        chunks = batches(offsets, e)
        if order_hash(chunks) != ref:
            raise ValueError("Schedule mismatch")
        total = torch.zeros(2)
        visits = 0
        for ids in chunks:
            n = counts[ids]
            opt.zero_grad(set_to_none=True)
            terms = net.loss(x[ids], plans[ids, : n.max().item()], n)
            (terms[0] + 3 * terms[1]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += terms.detach() * len(ids)
            visits += len(ids)
        if visits != len(records):
            raise ValueError("Incomplete epoch")
        sched.step()
        history.append((total / visits).tolist())
        print(e + 1, *history[-1], flush=True)
    torch.save(net.state_dict(), folder / "final.pt")
    record_json(
        folder / "done.json",
        {
            "source": stamp,
            "items": len(records),
            "weights": digest(folder / "final.pt"),
            "history": history,
            "orders": orders,
        },
    )


def load(out, data, plain, cfg, x, first):
    folder = out / ("first" if first else "all")
    done = read(folder / "done.json")
    if not (
        read(out / "protocol.json") == config(data, plain, cfg)
        and done["source"] == digest(out / "protocol.json")
        and done["weights"] == digest(folder / "final.pt")
        and done["items"] == (128 if first else 10000)
        and len(done["history"]) == (2 if first else 18)
        and (first or done["orders"] == cfg["orders"])
    ):
        raise ValueError("Stale fit")
    net = Parallel(x.size(1))
    net.load_state_dict(
        torch.load(folder / "final.pt", weights_only=True, map_location="cpu")
    )
    return net.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
