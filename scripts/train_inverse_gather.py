"""Learn a discrete conditional law of receiver length per donor millimetre."""

import argparse
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import GATHER_MIN
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_reachable_vertex import prepare
from train_receiver import sources
from train_remaining_counts import order_hash

GRID = np.linspace(1 / 3, 1 / (1 + GATHER_MIN), 257)
POLICIES = ("median", "window")


def choose(probabilities, donor):
    """Maximize mass of atoms in a 6 mm wide band at this donor length."""
    p = np.asarray(probabilities, dtype=float)
    if (
        p.shape != GRID.shape
        or not np.isfinite(p).all()
        or p.min() < 0
        or not np.isclose(p.sum(), 1, rtol=1e-6)
        or not np.isfinite(donor)
        or donor < 0
    ):
        raise ValueError("Invalid law or donor")
    p = p / p.sum()
    loc = np.flatnonzero(p > 0)
    u = GRID[loc]
    cdf = np.r_[0.0, np.cumsum(p[loc])]
    median = u[np.searchsorted(cdf[1:], 0.5)]
    # For each left atom the farthest feasible right atom dominates all shorter runs.
    mm = u * donor
    right = np.searchsorted(mm, mm + 6.0, side="right") - 1
    mass = cdf[right + 1] - cdf[:-1]
    centers = 0.5 * (u + u[right])
    # For short donors many centers can cover the entire law. Keep the median if optimal.
    mid_mass = p[np.abs(GRID - median) * donor <= 3.0].sum()
    if mid_mass >= mass.max() - 1e-12:
        best = median
    else:
        ties = np.flatnonzero(mass >= mass.max() - 1e-12)
        j = ties[np.argmin(np.abs(centers[ties] - median))]
        best = centers[j]
    return {"median": float(1 / median), "window": float(1 / best)}


def directions(features, indices):
    z = features[indices, :98].reshape(-1, 2, 196)
    return torch.cat((z, z.flip(1)), 2)


def targets(log_r):
    u = (-log_r).exp()
    if (
        not torch.isfinite(u).all()
        or (u < GRID[0] - 1e-6).any()
        or (u > GRID[-1] + 1e-6).any()
    ):
        raise ValueError("Unsupported training ratio")
    pos = ((u - GRID[0]) / (GRID[1] - GRID[0])).clamp(0, len(GRID) - 1)
    left = pos.long().clamp(max=len(GRID) - 2)
    w = pos - left
    t = u.new_zeros((len(u), len(GRID)))
    return t.scatter_(1, torch.stack([left, left + 1], 1), torch.stack([1 - w, w], 1))


def subset(item):
    x, _, idx, _, _, labels = item
    y = labels[:, 1]
    selected = torch.where(y[:, 0] >= 3)[0]
    d = directions(x, idx)[selected, y[selected, 0].long() - 3]
    return d, targets(y[selected, 1])


def model():
    return nn.Sequential(nn.Linear(392, 64), nn.SiLU(), nn.Linear(64, len(GRID)))


def objective(logits, t):
    # Soft cross entropy resolves modes, the cumulative term respects grid order.
    return (
        F.cross_entropy(logits, t)
        + 10 * ((logits.softmax(1) - t).cumsum(1) ** 2).mean()
    )


def manifest(cfg, plain, relations, small):
    return {
        "code": digest(Path(__file__)),
        "helpers": {**sources(), **signature(("train_receiver",))},
        "training": cfg,
        "plain": digest(plain / "done.json"),
        "relations": digest(relations / "done.json"),
        "grid": GRID.tolist(),
        "small": small,
    }


def train(features, data, serial, plain, relations, out, small):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or len(x) != 10000
        or len(cfg["orders"]) != 18
    ):
        raise ValueError("Wrong cohort or output")
    offsets, cache = prepare(net, x, heads(relations, plain, cfg), data, small)
    cache = [subset(r) for r in cache]
    n = sum(len(r[0]) for r in cache)
    if not small and n != 55096:
        raise ValueError("Wrong training gathers")
    orders = (
        [order_hash(batches(offsets, i)) for i in range(2)] if small else cfg["orders"]
    )
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {**manifest(cfg, plain, relations, small), "orders": orders},
    )
    torch.manual_seed(SEED)
    head = model()
    opt = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for e, order in enumerate(orders):
        chunks = batches(offsets, e)
        if order_hash(chunks) != order:
            raise ValueError("Changed order")
        total = count = steps = 0
        for ids in chunks:
            f, t = (torch.cat([cache[i][j] for i in ids]) for j in range(2))
            if len(t) == 0:
                continue
            opt.zero_grad(set_to_none=True)
            loss = objective(head(f), t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(t)
            count += len(t)
            steps += 1
        sched.step()
        if count != n or not steps:
            raise ValueError("Dropped examples")
        history.append(
            {
                "steps": steps,
                "batches": len(chunks),
                "gathers": count,
                "loss": total / count,
            }
        )
        print(e + 1, count, steps, round(total / count, 5), flush=True)
    with (out / "head.pt").open("xb") as stream:
        torch.save(head.state_dict(), stream)
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "weights": digest(out / "head.pt"),
            "history": history,
        },
    )


def load(root, cfg, plain, relations, first):
    meta = read(root / "protocol.json")
    done = read(root / "done.json")
    small = meta["small"]
    if (
        (small and not first)
        or meta != {**manifest(cfg, plain, relations, small), "orders": meta["orders"]}
        or (not small and cfg["orders"] != meta["orders"])
        or len(done["history"]) != len(meta["orders"])
        or done["source"] != digest(root / "protocol.json")
        or done["weights"] != digest(root / "head.pt")
    ):
        raise ValueError("Invalid head")
    head = model()
    head.load_state_dict(
        torch.load(root / "head.pt", weights_only=True, map_location="cpu")
    )
    return head.eval(), small


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    train(**vars(ap.parse_args()))
