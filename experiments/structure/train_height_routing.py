"""Generate typed layouts with spatial evidence assigned by train-only flat placement."""

import argparse
import json
import math
from collections import defaultdict
from itertools import islice
from pathlib import Path

import boundary_bundles as bundles
import numpy as np
import torch
import train_regional_programs as reg
from decode_regional_programs import FIT
from predict_stitch_program import digest, read, record_json
from torch import nn
from train_typed_links import protocol

SPEC = Path("docs/height-routing.md")
STUDY = "height_fit"
ARMS = ("height", "reverse", "mean")
ARGS = ("features", "data", "serial", "plain", "paired", "root", "tower", "cells")


def heights(obj):
    edges = {}
    values = defaultdict(list)
    for p in obj["panels"]:
        name = p["name"]
        _, dy, _, rx, ry, rz = p["place"]
        a, b, c = map(math.radians, (rx, ry, rz))
        u = math.sin(c) * math.cos(b)
        v = math.sin(c) * math.sin(b) * math.sin(a) + math.cos(c) * math.cos(a)
        y = [x * u + t * v + dy for x, t in p["verts"]]
        if len(y) != len(p["edges"]) or "ep" in p or name in edges:
            raise ValueError("Expected a cyclic contour")
        values[name,].append(sum(y) / len(y))
        edges[name] = [(q + y[(j + 1) % len(y)]) * 0.5 for j, q in enumerate(y)]
    for (a, i), (b, j), _ in obj["stitches"]:
        values[tuple(sorted((a, b)))].append((edges[a][i] + edges[b][j]) / 2)
    return {k: sum(v) / len(v) for k, v in values.items()}


def locate(paired, keys, n):
    rows = defaultdict(list)
    for record in islice(bundles.records(paired / "geometry.train.jsonl"), n):
        if record["split"] != "train":
            raise ValueError("Not training")
        for k, v in heights(json.loads(bundles.target_of(record))).items():
            rows[k].append(v)
    if set(rows) != set(keys):
        raise ValueError("Incomplete height assignment")
    anchors = np.array([np.median(rows[k]) for k in keys])
    if not np.isfinite(anchors).all():
        raise ValueError("Nonfinite heights")
    return anchors.tolist(), (
        3 - np.searchsorted([550, 900, 1250], anchors, side="right")
    ).tolist()


def windows(x):
    grid = x[:, -reg.D :].reshape(-1, 12, 12, 10)
    return torch.stack([grid[:, i : i + 5].flatten(1) for i in (0, 2, 5, 7)], 1)


class Routed(nn.Module):
    def __init__(self, global_net, groups, bands, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown routing rule")
        self.global_net = global_net
        self.project = nn.Sequential(nn.Linear(600, 64), nn.LayerNorm(64), nn.SiLU())
        self.readout = nn.Linear(64, len(groups))
        self.arm = arm
        self.index = torch.tensor(bands)[groups]
        if arm == "reverse":
            self.index = 3 - self.index

    def local(self, x):
        w = self.project(windows(x))
        if self.arm == "mean":
            return self.readout(w.mean(1))
        scores = self.readout(w)
        return scores.gather(
            1, self.index[None, None, :].expand(len(x), 1, -1)
        ).squeeze(1)

    def forward(self, x, local=None):
        return self.global_net(x) + self.local(x if local is None else local)


def network(width, bands, arm):
    model = reg.regional(width)
    model.net = Routed(model.net, model.group, bands, arm)
    return model


def stamp(root, features, tower, cells, cfg):
    if digest(root / "regional_fit/all/done.json") != FIT:
        raise ValueError("Regional control changed")
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "regional": reg.stamp(root, features, tower, cells, cfg),
        "fit": FIT,
        "sources": reg.signature(
            (
                "train_regional_programs",
                "decode_regional_programs",
                "train_typed_links",
                "boundary_bundles",
                "train_anonymous",
            )
        ),
    }


def train(features, data, serial, plain, paired, root, tower, cells, first):
    reg.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, _, cfg = reg.backbone(features, data, serial, plain, "train")
    info = stamp(root, features, tower, cells, cfg)
    n = 128 if first else 10000
    out = root / STUDY
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", info)
    h = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != h or pilot["n"] != 128 or set(pilot["fits"]) != set(ARMS):
            raise ValueError("Check training pilot")
    path = out / ("first" if first else "all")
    path.mkdir(exist_ok=True)
    keys, vocab, y, offsets = reg.train_rows(data, paired, cfg, n)
    if (
        digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Changed declarations")
    with np.load(data / "shapes.npz", allow_pickle=False) as s:
        bank, width, parent, targets, stats = reg.refine(
            keys,
            vocab,
            y,
            offsets,
            s["steps"][:, 0],
            np.load(data / "program.npy", allow_pickle=False),
        )
    ref = root / "typed_fit"
    m = read(ref / path.name / "done.json")
    if (
        m["source"] != digest(ref / "protocol.json")
        or read(ref / "protocol.json") != protocol(data, plain, cfg)
        or reg.compact([keys, vocab, bank, width, parent.tolist(), stats])
        != reg.compact(
            [m[t] for t in ("keys", "vocab", "bank", "width", "parent", "stats")]
        )
    ):
        raise ValueError("Changed targets")
    anchors, bands = locate(paired, keys, n)
    x, state = reg.visual(features, tower, cells, "train", n)
    orders = (
        [reg.order_hash(reg.batches(offsets, e)) for e in range(2)]
        if first
        else cfg["orders"]
    )
    old = read(root / "regional_fit" / path.name / "done.json")
    if (
        len(orders) != (2 if first else 18)
        or m["orders"] != orders
        or old["orders"] != orders
        or any(old[k] != m[k] for k in ("keys", "vocab", "parent", "width", "bank"))
        or any(
            not np.array_equal(
                a,
                np.load(
                    root / "regional_fit" / path.name / (k + ".npy"), allow_pickle=False
                ),
            )
            for k, a in state.items()
        )
    ):
        raise ValueError("Unmatched inputs")
    print(n, stats, np.bincount(bands, minlength=4), flush=True)
    fits = {}
    for arm in ARMS:
        p = path / (arm + ".pt")
        log = path / (arm + ".json")
        torch.manual_seed(reg.SEED)
        model = network(width, bands, arm)
        init = reg.parameters(model)
        if any(v["initial"] != init for v in fits.values()):
            raise ValueError("Different weights")
        if log.exists():
            f = read(log)
            if (
                f["hash"] != digest(p)
                or f["source"] != h
                or f["initial"] != init
                or len(f["loss"]) != len(orders)
            ):
                raise ValueError("Stale checkpoint")
            fits[arm] = f
            continue
        torch.manual_seed(reg.SEED)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, len(orders), eta_min=0.0003
        )
        hist = []
        for epoch, check in enumerate(orders):
            chunks = reg.batches(offsets, epoch)
            if reg.order_hash(chunks) != check:
                raise ValueError("Changed batches")
            total = 0.0
            for idx in chunks:
                opt.zero_grad(set_to_none=True)
                loss = model.loss(x[idx], targets["typed"][idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total += float(loss.detach()) * len(idx)
            sched.step()
            hist.append(total / n)
            print(arm, epoch + 1, hist[-1], flush=True)
        tmp = p.with_suffix(".pending")
        try:
            with tmp.open("xb") as f:
                torch.save(model.state_dict(), f)
            tmp.replace(p)
        finally:
            tmp.unlink(missing_ok=True)
        fits[arm] = {"hash": digest(p), "initial": init, "loss": hist, "source": h}
        record_json(log, fits[arm])
    record_json(
        path / "done.json",
        {
            "source": h,
            "n": n,
            "fits": fits,
            "anchors": anchors,
            "bands": bands,
            "orders": orders,
            "parameters": sum(t.numel() for t in model.parameters()),
            "state": old["state"],
        },
    )
    print(digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ARGS:
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    train(**vars(p.parse_args()))
