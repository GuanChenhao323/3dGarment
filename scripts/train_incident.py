"""Fit the same panel-combination classifier with joint or field supervision."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import train_rows
from incident_groups import Context
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import FIT, Search
from seam_fragments import signature
from train_typed_links import SEED, Slots, backbone, batches, order_hash, pool

ARMS = ("joint", "marginal")
READOUTS = (*ARMS, "factorized")


def training(s, ids):
    ctx = Context(s, ids, "mask")
    fields = ctx.code[ids]
    labels = []
    start = 0
    for ix, pat in ctx.patterns:
        a, inv = np.unique(fields[:, ix], axis=0, return_inverse=True)
        if not np.array_equal(a, pat):
            raise ValueError("Unstable class order")
        labels.append(start + inv.reshape(-1))
        start += len(pat)
    return ctx, torch.tensor(np.stack(labels, 1), dtype=torch.long)


def dictionary(ctx):
    return [[ix.tolist(), pat.tolist()] for ix, pat in ctx.patterns]


class Fields:
    def __init__(self, patterns):
        self.width = [len(pat) for _, pat in patterns]
        self.group = torch.repeat_interleave(
            torch.arange(len(patterns)), torch.tensor(self.width)
        )
        src = []
        dest = []
        weight = []
        self.panels = []
        left = 0
        count = 0
        for j, (ix, pat) in enumerate(patterns):
            if not len(ix) or len(pat) != len(np.unique(pat, axis=0)):
                raise ValueError("Invalid dictionary")
            for col in np.asarray(pat).T:
                values, code = np.unique(col, return_inverse=True)
                if len(values) > 1:
                    src.extend(range(left, left + len(pat)))
                    dest.extend(count + code)
                    weight.extend([1 / len(ix)] * len(pat))
                    self.panels.extend([j] * len(values))
                    count += len(values)
            left += len(pat)
        self.src = torch.tensor(src, dtype=torch.long)
        self.dest = torch.tensor(dest, dtype=torch.long)
        self.weight = torch.tensor(weight, dtype=torch.float64)
        self.panels = torch.tensor(self.panels, dtype=torch.long)

    def model(self, dim):
        return Slots(dim, [range(n) for n in self.width])

    def cost(self, z, joint):
        norm = pool(z, self.group, len(self.width))
        if joint:
            return norm[:, self.group] - z
        if not len(self.src):
            return z * 0
        # Constant fields contribute exactly zero, but count in the denominator.
        sums = pool(z.index_select(1, self.src), self.dest, len(self.panels))
        diff = (norm.index_select(1, self.panels) - sums).index_select(1, self.dest)
        return torch.zeros_like(z).scatter_add_(
            1, self.src.expand(len(z), -1), diff * self.weight.to(z.dtype)
        )


def protocol(data, plain, cfg, root):
    if digest(root.parent / "fit/all/done.json") != FIT or len(cfg["orders"]) != 18:
        raise ValueError("Different base")
    return {
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "boundary_bundles",
                "train_anonymous",
                "train_aligned_quotas",
                "train_pair_readout",
                "train_remaining_counts",
                "incident_groups",
                "train_typed_links",
                "propose_bundle_graphs",
                "decode_boundary_bundles",
                "plan_conditional_links",
            )
        ),
        "fit": FIT,
        "paired": cfg["paired"],
        "data": digest(data / "protocol.json"),
        "plain": digest(plain / "done.json"),
        "seed": SEED,
        "plan": digest(Path("docs/incident-learning.md")),
    }


def fit(fields, x, y, offsets, orders, arm):
    torch.manual_seed(SEED)
    net = fields.model(x.size(1))
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    hist = []
    for epoch, h in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != h:
            raise ValueError("Training order changed")
        total = 0.0
        for idx in chunks:
            opt.zero_grad(set_to_none=True)
            z = net.net(x[idx])
            loss = fields.cost(z, arm == "joint").gather(1, y[idx]).sum(1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        hist.append(total / len(y))
        print(arm, epoch + 1, hist[-1], flush=True)
    return net, hist


def train(features, data, serial, plain, paired, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    stamp = protocol(data, plain, cfg, root)
    n = 128 if first else 10000
    keys, vocab, ids, offsets = train_rows(data, paired, cfg, n)
    s = Search(keys, vocab)
    ctx, y = training(s, ids.numpy())
    d = dictionary(ctx)
    fields = Fields(d)
    out = root / "incident_fit"
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    h = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        ref = read(root / "typed_fit/all/done.json")
        if (
            pilot["source"] != h
            or pilot["n"] != 128
            or json.loads(json.dumps([keys, vocab])) != [ref["keys"], ref["vocab"]]
        ):
            raise ValueError("Different fit")
    folder = out / ("first" if first else "all")
    folder.mkdir()
    orders = (
        [order_hash(batches(offsets, e)) for e in range(2)] if first else cfg["orders"]
    )
    print(n, len(d), sum(fields.width), len(fields.src), flush=True)
    fits = {}
    for k in ARMS:
        net, loss = fit(fields, x, y, offsets, orders, k)
        p = folder / (k + ".pt")
        torch.save(net.state_dict(), p)
        fits[k] = {
            "loss": loss,
            "hash": digest(p),
            "parameters": sum(u.numel() for u in net.parameters()),
        }
    record_json(
        folder / "done.json",
        {
            "source": h,
            "n": n,
            "dict": d,
            "orders": orders,
            "fits": fits,
            "keys": keys,
            "vocab": vocab,
        },
    )
    print("finished", n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    train(**vars(p.parse_args()))
