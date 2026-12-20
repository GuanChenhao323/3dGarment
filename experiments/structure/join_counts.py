"""Learn separate contact odds and conditional stitch totals using only training rows."""

import argparse
from pathlib import Path

import numpy as np
import torch
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from torch.nn import functional as F
from train_typed_links import (
    SEED,
    Slots,
    backbone,
    batches,
    order_hash,
    pool,
    train_rows,
)

from experiments.structure import atomic_edges as atom

STUDY = "join_counts"
SPEC = Path("docs/join-counts.md")


def stamp(data, plain, cfg):
    return {
        "code": digest(Path(__file__)),
        "atomic": atom.stamp(data, plain, cfg),
        "helpers": digest(Path(atom.__file__)),
        "spec": digest(SPEC),
    }


def labels(keys, vocab, y):
    menu = []
    gold = []
    pos = 0
    for g, (key, opts) in enumerate(zip(keys, vocab, strict=True)):
        if len(key) == 2:
            sizes = torch.tensor(list(map(len, opts)))
            v = sizes[y[:, g] - pos]
            counts, hist = v[v > 0].unique(sorted=True, return_counts=True)
            if counts.tolist() != sorted(set(sizes.tolist()) - {0}):
                raise ValueError("Unobserved alternatives")
            menu.append([list(key), counts.tolist(), hist.tolist()])
            gold.append(v)
        pos += len(opts)
    return menu, torch.stack(gold, dim=1)


class Contact:
    def __init__(self, menu):
        self.keys = [tuple(k) for k, _, _ in menu]
        self.counts = [v for _, v, _ in menu]
        self.n = len(menu)
        self.groups = torch.repeat_interleave(
            torch.arange(self.n), torch.tensor(list(map(len, self.counts)))
        )
        self.k = torch.tensor([n for row in self.counts for n in row])
        self.prior = np.concatenate([np.log(np.array(h) / sum(h)) for _, _, h in menu])
        self.width = self.n + len(self.k)

    def net(self, dim):
        return Slots(dim, [range(self.width)]).net

    def split(self, z):
        u, v = z[:, : self.n], z[:, self.n :]
        return u, v - pool(v, self.groups, self.n)[:, self.groups]

    def loss(self, z, y):
        u, v = self.split(z)
        active = y > 0
        idx = y[:, self.groups] == self.k
        return (
            F.binary_cross_entropy_with_logits(u, active.float(), reduction="sum")
            - v[idx].sum()
        ) / len(y)


def fit(x, t, meta, offsets, c):
    torch.manual_seed(SEED)
    net = c.net(x.size(1))
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, len(meta["orders"]), eta_min=0.0003
    )
    history = []
    for epoch, check in enumerate(meta["orders"]):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != check:
            raise ValueError("Batch drift")
        total = 0.0
        for idx in chunks:
            opt.zero_grad(set_to_none=True)
            loss = c.loss(net(x[idx]), t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(idx)
        scheduler.step()
        history.append(total / meta["n"])
        print("contact", epoch + 1, round(history[-1], 6), flush=True)
    return net.state_dict(), history


def train(features, data, serial, plain, root, paired, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    part = "first" if first else "all"
    meta = atom.original(root, part)
    out = root / STUDY
    path = out / part
    path.mkdir(exist_ok=True, parents=True)
    record_json(out / "protocol.json", stamp(data, plain, cfg))
    h = digest(out / "protocol.json")
    if not first and read(out / "first/done.json")["source"] != h:
        raise ValueError("Missing pilot")
    n = 128 if first else 10000
    if meta["n"] != n or (not first and cfg["orders"] != meta["orders"]):
        raise ValueError("Training mismatch")
    keys, vocab, y, offsets = train_rows(data, paired, cfg, n)
    menu, t = labels(keys, vocab, y)
    c = Contact(menu)
    info = {
        "pairs": c.n,
        "single": sum(len(v) == 1 for v in c.counts),
        "contacts": int((t > 0).sum()),
        "stitches": int(t.sum()),
    }
    if not first and list(info.values()) != [202, 155, 181942, 301662]:
        raise ValueError("Training support")
    record_json(path / "menu.json", menu)
    state, hist = fit(x, t, meta, offsets, c)
    weights = path / "model.pt"
    if weights.exists():
        old = torch.load(weights, map_location="cpu", weights_only=True)
        if set(old) != set(state) or any(
            not torch.equal(v, old[k]) for k, v in state.items()
        ):
            raise ValueError("Retraining changed")
    else:
        torch.save(state, weights)
    record_json(
        path / "done.json",
        {
            "source": h,
            "info": info,
            "weights": digest(weights),
            "loss": hist,
            "menu": digest(path / "menu.json"),
        },
    )
    print(part, info, digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    train(**vars(p.parse_args()))
