"""Fit matched conditional laws and per-bin 3 mm success probabilities."""

import argparse
import math
from pathlib import Path

import torch
from mate_image_features import load as images
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_amount_text import BATCH, median
from train_anonymous import SEED
from train_image_amount import blocks, lifted, standard, stats
from train_pair_readout import backbone
from train_reachable_vertex import prepare
from train_receiver import shape_targets
from train_signed_feed import HIGH, LOW, SCALE, K, directions, encode_label

MODES = ("edge_law", "cells_law", "edge_hit", "cells_hit")
GRID = torch.linspace(LOW, HIGH, K, dtype=torch.double)


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge = nn.Linear(392, 96)
        self.context = nn.Linear(1440, 32, bias=False)
        self.head = nn.Sequential(
            nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, K)
        )

    def forward(self, x, c):
        return self.head(torch.cat([self.edge(x), self.context(c)], 1))


def support(length, logr):
    if (
        length.shape != logr.shape
        or length.ndim != 1
        or not (torch.isfinite(logr) & torch.isfinite(length) & (length > 0)).all()
    ):
        raise ValueError("Invalid training donors")
    target = 1 - (-logr.double()).exp()
    return (length.double()[:, None] * (target[:, None] - GRID).abs() <= 3).float()


def decode(logits, mode):
    if mode not in MODES or not torch.isfinite(logits).all():
        raise ValueError("Invalid logits")
    if mode.endswith("_law"):
        return median(logits)
    return [max(1.1, min(3.0, 1 / (1 - v))) for v in GRID[logits.argmax(1)].tolist()]


def objective(logits, y, mode):
    if mode.endswith("_hit"):
        return F.binary_cross_entropy_with_logits(logits, y)
    ce = F.cross_entropy(logits, y)
    delta = (logits.softmax(1) - y).cumsum(1)[:, :-1]
    return ce + SCALE * delta.square().mean() * (HIGH - LOW)


def collect(rows):
    parts = []
    for i, (a, _, idx, _, _, y, size) in enumerate(rows):
        j = torch.where(y[:, 0] >= 3)[0]
        if not len(j):
            continue
        side = y[j, 0].long() - 3
        parts.append(
            (directions(a, idx)[j, side], torch.full((len(j),), i), y[j], size[j, side])
        )
    x, ids, y, length = [torch.cat(v) for v in zip(*parts, strict=True)]
    _, hist = encode_label(y)
    return x, ids, hist, support(length, y[:, 1])


def fit(out, mode, x, ctx, labels, epochs):
    torch.manual_seed(SEED)
    model = Readout()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    history = []
    for e in range(epochs):
        ids = torch.randperm(len(x), generator=torch.Generator().manual_seed(SEED + e))
        total = 0.0
        for j in ids.split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = objective(model(x[j], ctx[j]), labels[j], mode)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(j)
        sched.step()
        history.append(total / len(x))
        print(mode, e + 1, len(x), round(history[-1], 6), flush=True)
    p = out / (mode + ".pt")
    with p.open("xb") as f:
        torch.save(model.state_dict(), f)
    return {
        "weights": digest(p),
        "history": history,
        "steps": epochs * math.ceil(len(x) / BATCH),
    }


def paths(features, plain, relations, cells, paired):
    return {
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "train_amount_text",
                "train_image_amount",
                "train_reachable_vertex",
                "train_pair_readout",
                "train_receiver",
                "train_signed_feed",
                "mate_image_features",
                "predict_pair_readout",
                "train_anonymous",
                "train_inverse_gather",
            )
        ),
        "seed": SEED,
        "paired": paired,
        "weights": [digest(p / "done.json") for p in (plain, relations)],
        "renders": blocks(features, cells, "train", paired),
    }


def run(features, data, serial, plain, relations, cells, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or cfg["pilot"]
        or len(x) != 10000
    ):
        raise ValueError("Wrong cohort")
    meta = paths(features, plain, relations, cells, cfg["paired"])
    if not first and read(out / "first/done.json")["source"] != digest(
        out / "first/protocol.json"
    ):
        raise ValueError("Incomplete pilot")
    if not first and read(out / "first/protocol.json") != meta:
        raise ValueError("Different pilot")
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True, parents=True)
    record_json(folder / "protocol.json", meta)
    n = 128 if first else 10000
    w = torch.from_numpy(images(cells, "train", first))
    if w.shape != (n, 1440):
        raise ValueError("Bad images")
    _, rows = prepare(net, x, heads(relations, plain, cfg), data, first)
    a, ids, hist, mask = collect(shape_targets(rows, data))
    del rows
    if len(a) != (788 if first else 55096):
        raise ValueError("Unexpected training targets")
    norm = {"edge": stats(a), "cells": stats(w)}
    path = folder / "stats.pt"
    with path.open("xb") as f:
        torch.save(norm, f)
    models = {}
    print("ready", len(a), int(mask.sum()), int((mask.sum(1) == 0).sum()), flush=True)
    for mode in MODES:
        c = (
            lifted(standard(a, norm["edge"]))
            if mode.startswith("edge")
            else standard(w, norm["cells"])[ids]
        )
        models[mode] = fit(
            folder,
            mode,
            a,
            c,
            mask if mode.endswith("_hit") else hist,
            2 if first else 18,
        )
        del c
    record_json(
        folder / "done.json",
        {
            "source": digest(folder / "protocol.json"),
            "n": len(a),
            "models": models,
            "stats": digest(path),
            "positive": int(mask.sum()),
            "empty": int((mask.sum(1) == 0).sum()),
        },
    )
    print("complete", n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "cells", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
