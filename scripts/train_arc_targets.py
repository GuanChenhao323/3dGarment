"""Matched predictors of nominal size and acceptable relative gather arcs."""

import argparse
import json
import math
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from audit_stitch_novelty import records
from fit_gather_vectors import load as bank
from plan_conditional_links import private
from predict_gather_vectors import BANK
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_cycle_messages import SEED, setup
from train_cycle_shape import channels
from visual_gather_votes import FEATURES, features

from sewable.gen.train import target_of

PLAN = Path("docs/learn-arc-targets.md")
ARMS = ("regression", "point", "interval", "dark")


def descriptors(g, seq):
    # Shape channels contain no metric measurements in their first 22 columns.
    a = channels(g)[0][:, :22].reshape(-1, 2, 22)
    out = defaultdict(list)
    for pair, op, v in zip(g["stitches"], seq, a, strict=True):
        if op and op[0] == "gather":
            s = op[1]
            out[pair[s][0], pair[1 - s][0]].append(v[[s, 1 - s]].flatten())
    return {
        k: np.r_[np.mean(v, axis=0), math.log1p(len(v))].astype(np.float32)
        for k, v in out.items()
    }


def examples(data, rows):
    design = []
    inputs = []
    labels = []
    for i, (rec, (identity, groups)) in enumerate(
        zip(islice(records(data / "program.train.jsonl"), len(rows)), rows, strict=True)
    ):
        if identity != rec["design_id"] or rec["split"] != "train":
            raise ValueError("Training order")
        if not groups:
            continue
        g = json.loads(target_of(rec))
        attrs = descriptors(g, g["relations"])
        panels = {p["name"]: p for p in g["panels"]}
        receivers = defaultdict(list)
        for pair, op in zip(g["stitches"], g["relations"], strict=True):
            if op and op[0] == "gather":
                a, b = pair[op[1]], pair[1 - op[1]]
                receivers[a[0], b[0]].append(float(curve(panels[b[0]], b[1]).length()))
        if len(groups) != len(attrs):
            raise ValueError("Group count")
        for u, v, t, d, r, k in groups:
            lengths = receivers[u, v]
            if len(lengths) != k or sum(lengths) != r or min(d, r) <= 0:
                raise ValueError("Group drift")
            design.append(i)
            inputs.append(attrs[u, v])
            labels.append(
                [t, max(lengths), 0.5 * (math.log(d / 100) + math.log(r / 100))]
            )
    return (
        torch.tensor(design),
        torch.from_numpy(np.stack(inputs)),
        torch.tensor(labels, dtype=torch.float64),
    )


def actions(y):
    grid = torch.logspace(math.log10(1.1), math.log10(3), 513, dtype=torch.float64)
    grid[0], grid[-1] = 1.1, 3.0
    t, length = y[:, :1], y[:, 1:2]
    if (t < 1.1).any() or (t > 3).any():
        raise ValueError("Unexpected training range")

    def allowed(g):
        return torch.cat(
            [
                (
                    (g - t[i : i + 2048]).abs() * length[i : i + 2048] / t[i : i + 2048]
                    <= 3
                )
                for i in range(0, len(t), 2048)
            ]
        )

    missing = ~allowed(grid).any(1)
    grid = torch.unique(torch.cat([grid, t[missing].flatten()]), sorted=True)
    mask = allowed(grid)
    if not mask.any(1).all():
        raise ValueError("No feasible training target")
    nearest = torch.cat([(v.log() - grid.log()).abs().argmin(1) for v in t.split(2048)])
    return grid, mask, nearest


class Head(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.image = nn.Linear(1440, 48)
        self.trunk = nn.Sequential(
            nn.Linear(45 + 48, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, 1 + n),
        )

    def forward(self, attrs, im):
        out = self.trunk(torch.cat([attrs, self.image(im * math.sqrt(1440))], 1))
        return out[:, 0], out[:, 1:]


def interval_loss(logits, mask):
    return (
        torch.logsumexp(logits, 1)
        - torch.logsumexp(logits.masked_fill(~mask, -torch.inf), 1)
    ).mean()


def fit(arm, grid, mask, nearest, x, z, ids, y, orders):
    torch.manual_seed(SEED)
    net = Head(len(grid))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, len(orders) - 1, eta_min=0.0003
    )
    if arm == "dark":
        x = torch.zeros_like(x)
    log = grid.log().float()
    target = y.float()
    hist = []
    for epoch, order in enumerate(orders, 1):
        stats = torch.zeros(3)
        for ix in order.split(256):
            s, h = net(z[ix], x[ids[ix]])
            scale = F.smooth_l1_loss(s, target[ix, 2], beta=0.1)
            if arm == "regression":
                estimate = h.softmax(1) @ log
                cost = 10 * F.smooth_l1_loss(estimate, target[ix, 0].log(), beta=0.03)
            elif arm == "point":
                cost = F.cross_entropy(h, nearest[ix])
            else:
                cost = interval_loss(h, mask[ix])
            loss = cost + scale
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                v = estimate.exp() if arm == "regression" else grid[h.argmax(1)]
                good = (v - y[ix, 0]).abs() * y[ix, 1] / y[ix, 0] <= 3
                stats += torch.stack(
                    [
                        cost.detach() * len(ix),
                        scale.detach() * len(ix),
                        good.sum().float(),
                    ]
                )
        hist.append((stats / len(y)).tolist())
        if epoch < len(orders):
            sched.step()
    print(arm, len(orders), hist[-1], flush=True)
    return net, hist


def protocol():
    return {
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "seed": SEED,
        "torch": str(torch.__version__),
        "features": FEATURES,
        "bank": BANK,
        "helpers": signature(
            (
                "train_cycle_messages",
                "train_cycle_shape",
                "fit_gather_vectors",
                "predict_gather_vectors",
                "probe_mate_length",
                "visual_gather_votes",
                "audit_stitch_novelty",
                "stitch_topology",
                "plan_conditional_links",
            )
        ),
    }


def load(root, first=False):
    d = root / "arc_target_fit" / ("first" if first else "all")
    info = read(d / "done.json")
    if (
        info["protocol"] != protocol()
        or info["n"] != (128 if first else 10000)
        or any(info["models"][k]["hash"] != digest(d / (k + ".pt")) for k in ARMS)
    ):
        raise ValueError("Training drift")
    return d, info


def run(feat, data, root, first):
    setup()
    private(root)
    if digest(root / "vector_fit/all/done.json") != BANK:
        raise ValueError("Wrong training bank")
    if not first:
        load(root, True)
    rows = bank(data, root, first)
    n = len(rows)
    d = root / "arc_target_fit" / ("first" if first else "all")
    d.mkdir(parents=True, exist_ok=True)
    x = torch.from_numpy(features(feat)[0][:n]).float()
    ids, z, y = examples(data, rows)
    grid, mask, nearest = actions(y)
    print("observations", len(y), len(grid), flush=True)
    rng = np.random.default_rng(SEED)
    orders = [
        torch.from_numpy(rng.permutation(len(y))) for _ in range(2 if first else 16)
    ]
    meta = {
        "protocol": protocol(),
        "n": n,
        "groups": len(y),
        "grid": grid.tolist(),
        "models": {},
    }
    for arm in ARMS:
        net, hist = fit(arm, grid, mask, nearest, x, z, ids, y, orders)
        file = d / (arm + ".pt")
        with file.open("xb") as f:
            torch.save(net.state_dict(), f)
        meta["models"][arm] = {
            "hash": digest(file),
            "history": hist,
            "params": sum(p.numel() for p in net.parameters()),
        }
    record_json(d / "done.json", meta)
    load(root, first)
    print(digest(d / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("feat", "data", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
