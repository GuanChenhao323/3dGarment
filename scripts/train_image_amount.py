"""Test direct visual evidence for gather amount alongside fixed directed endpoints."""

import argparse
from pathlib import Path

import numpy as np
import torch
from mate_image_features import load as images
from mate_image_features import parts
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_gather_contrast import HIGH, LOW, WIDTH, training_samples
from train_gather_contrast import helpers as previous
from train_pair_readout import backbone
from train_reachable_vertex import prepare
from train_remaining_counts import order_hash

ARMS = ("endpoint", "cells", "projected")


def helpers():
    return {
        **previous(),
        **signature(
            (
                "mate_image_features",
                "train_image_amount",
                "train_gather_contrast",
                "train_pair_readout",
                "train_reachable_vertex",
            )
        ),
    }


def blocks(features, cells, split, paired):
    a, b = (read(d / "protocol.json") for d in (features, cells))
    if (
        a["paired"] != paired
        or b["paired"] != paired
        or b["code"] != digest(Path(__file__).with_name("mate_image_features.py"))
    ):
        raise ValueError("Wrong feature sources")
    result = []
    for start, f in parts(features, split, {"train": 10000, "val": 500}[split]):
        c = cells / f.name
        u, v = (k.with_suffix(".json") for k in (f, c))
        p, q = read(u), read(v)
        if not p["renders"] or p["renders"] != q["renders"] or p["count"] != q["count"]:
            raise ValueError("Unpaired renders")
        result.append([start, digest(u), digest(v)])
    return result


def stats(x):
    return x.mean(0), x.std(0).clamp_min(0.01)


def standard(x, params):
    mu, sd = params
    return ((x - mu) / sd).clamp(-5, 5)


def lifted(z):
    if z.ndim != 2 or z.shape[1] != 392:
        raise ValueError("Bad endpoint shape")
    return z.repeat(1, 4)[:, :1440]


class Amount(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge = nn.Linear(392, 64)
        self.context = nn.Linear(1440, 32)
        self.regress = nn.Sequential(nn.Linear(96, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, z, c):
        if z.shape != (len(z), 392) or c.shape != (len(z), 1440):
            raise ValueError("Unpaired context")
        h = F.silu(torch.cat([self.edge(z), self.context(c)], 1))
        return LOW + (HIGH - LOW) * self.regress(h).flatten().sigmoid()


def fit(mode, prepared, context, offsets, orders, out):
    z, u, indexes, _ = prepared
    torch.manual_seed(SEED)
    model = Amount()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for epoch, ref in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != ref:
            raise ValueError("Wrong schedule")
        total = n = steps = 0
        for ids in chunks:
            a = torch.from_numpy(np.concatenate([indexes[i] for i in ids])).long()
            if not len(a):
                continue
            opt.zero_grad(set_to_none=True)
            loss = F.smooth_l1_loss(model(z[a], context[a]), u[a], beta=WIDTH)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            n += len(a)
            total += float(loss.detach()) * len(a)
            steps += 1
        if n != len(u):
            raise ValueError("Dropped targets")
        history.append({"epoch": epoch + 1, "n": n, "steps": steps, "loss": total / n})
        sched.step()
        print(mode, epoch + 1, n, round(total / n, 6), flush=True)
    torch.save(model.state_dict(), out / (mode + ".pt"))
    record_json(out / (mode + ".json"), history)


def ownership(indexes, n):
    if not np.array_equal(np.concatenate(indexes), np.arange(n)):
        raise ValueError("Wrong design order")
    return torch.repeat_interleave(
        torch.arange(len(indexes)), torch.tensor(list(map(len, indexes)))
    )


def train(features, data, serial, plain, relations, cells, out, small):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or len(x) != 10000
        or len(cfg["orders"]) != 18
    ):
        raise ValueError("Wrong inputs")
    renders = blocks(features, cells, "train", cfg["paired"])
    c = torch.from_numpy(images(cells, "train", False))
    offsets, cache = prepare(net, x, heads(relations, plain, cfg), data, small)
    prepared = training_samples(data, cache, offsets)
    del cache
    z, u, indexes, _ = prepared
    if len(z) != (788 if small else 55096):
        raise ValueError("Wrong targets")
    owner = ownership(indexes, len(u))
    params = {"cells": stats(c[: len(indexes)]), "endpoint": stats(z)}
    orders = (
        [order_hash(batches(offsets, i)) for i in range(2)] if small else cfg["orders"]
    )
    out.mkdir(parents=True)
    record_json(
        out / "protocol.json",
        {
            "helpers": helpers(),
            "training": cfg,
            "small": small,
            "orders": orders,
            "plain": digest(plain / "done.json"),
            "relations": digest(relations / "done.json"),
            "width": WIDTH,
            "seed": SEED,
            "renders": renders,
            "arms": list(ARMS),
        },
    )
    torch.save(params, out / "stats.pt")
    for m in ARMS:
        if m == "endpoint":
            ctx = lifted(standard(z, params[m]))
        elif m == "cells":
            ctx = standard(c, params[m])[owner]
        else:
            ctx = x[owner]
        fit(m, prepared, ctx, offsets, orders, out)
        del ctx
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "files": {
                p.name: digest(p) for p in out.iterdir() if p.name != "protocol.json"
            },
        },
    )


def load(root, cfg, plain, relations, first):
    meta = read(root / "protocol.json")
    done = read(root / "done.json")
    if (
        meta["helpers"] != helpers()
        or meta["training"] != cfg
        or meta["arms"] != list(ARMS)
        or (meta["small"] and not first)
        or (not meta["small"] and meta["orders"] != cfg["orders"])
        or meta["plain"] != digest(plain / "done.json")
        or meta["relations"] != digest(relations / "done.json")
        or done["source"] != digest(root / "protocol.json")
        or set(done["files"])
        != {"stats.pt", *(m + ext for m in ARMS for ext in [".pt", ".json"])}
        or any(digest(root / k) != v for k, v in done["files"].items())
    ):
        raise ValueError("Changed fit")
    result = {}
    for m in ARMS:
        model = Amount()
        model.load_state_dict(
            torch.load(root / (m + ".pt"), weights_only=True, map_location="cpu")
        )
        result[m] = model.eval()
    return (
        result,
        torch.load(root / "stats.pt", weights_only=True, map_location="cpu"),
        meta["small"],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "cells", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    train(**vars(ap.parse_args()))
