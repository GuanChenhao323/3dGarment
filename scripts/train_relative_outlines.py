"""Supervise shape differences within a design without changing inference inputs."""

import argparse
import math
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_closed_lengths import cache_rows
from train_pair_readout import backbone
from train_panel_vectors import Vectors, helpers, load, objective, sizes, topology
from train_receiver import pack
from train_remaining_counts import order_hash

MODES = ("individual", "relative")


def supports(xy, ids, n):
    angles = torch.arange(16, dtype=xy.dtype) * (math.pi / 8)
    directions = torch.stack([angles.cos(), angles.sin()])
    bounds = xy.new_full((n, 16), -torch.inf).scatter_reduce_(
        0, ids[:, None].expand(-1, 16), xy @ directions, "amax"
    )
    # Use the actual x/y extrema for an axis-aligned centre.
    lo = xy.new_full((n, 2), torch.inf).scatter_reduce_(
        0, ids[:, None].expand(-1, 2), xy, "amin"
    )
    hi = xy.new_full((n, 2), -torch.inf).scatter_reduce_(
        0, ids[:, None].expand(-1, 2), xy, "amax"
    )
    return bounds - ((lo + hi) * 0.5) @ directions


def neighbors(target, counts):
    if sum(counts) != len(target):
        raise ValueError("Panel grouping mismatch")
    owner = torch.arange(len(counts)).repeat_interleave(torch.as_tensor(counts))
    d = torch.cdist(target, target, p=1) / target.size(1)
    d.masked_fill_((d <= 0.001) | (owner[:, None] != owner[None, :]), torch.inf)
    gap, j = d.min(1)
    i = torch.where(torch.isfinite(gap))[0]
    return i, j[i]


def auxiliary(error, pairs, mode):
    i, j = pairs
    if not len(i):
        return error.sum() * 0

    def loss(x):
        return F.smooth_l1_loss(x / 120, torch.zeros_like(x), beta=0.1)

    if mode == "relative":
        return loss(error[i] - error[j])
    if mode == "individual":
        return (loss(error[i]) + loss(error[j])) / 2
    raise ValueError("Unknown supervision")


def protocol(cfg, base):
    return {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/relative-outlines.md")),
        "helpers": {
            **helpers(),
            **signature(("train_panel_vectors", "plan_conditional_links")),
        },
        "base": digest(base / "done.json"),
        "paired": cfg["paired"],
        "modes": list(MODES),
        "seed": SEED,
        "directions": 16,
        "weight": 0.25,
    }


def restore(cfg, base, out):
    m = read(out / "done.json")
    if not (
        read(out / "protocol.json") == protocol(cfg, base)
        and m["source"] == digest(out / "protocol.json")
        and len(m["history"]) == len(m["orders"])
        and (m["orders"] == cfg["orders"] if not m["small"] else len(m["orders"]) == 2)
    ):
        raise ValueError("Training protocol drift")
    nets = {}
    for mode in MODES:
        f = out / (mode + ".pt")
        if digest(f) != m["weights"][mode]:
            raise ValueError("Model changed")
        model = Vectors()
        model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        nets[mode] = model.eval()
    return nets, m["small"]


def run(features, data, serial, plain, relations, receiver, vectors, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    level = "small" if first else "full"
    base = vectors / level
    fit = receiver / level
    old, short = load(base, cfg, plain, relations, fit)
    out = root / "outlines" / level
    if short != first or len(cfg["orders"]) != 18:
        raise ValueError("Archive mismatch")
    if not first and not restore(cfg, vectors / "small", out.parent / "small")[1]:
        raise ValueError("Pilot missing")
    offsets, rows = cache_rows(net, x, cfg, data, plain, relations, fit, first)
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        seq = f["steps"][:, 0]
    counts = [sizes(seq[i:j]) for i, j in pairwise(offsets)]
    orders = read(base / "protocol.json")["orders"]
    if len(rows) != (128 if first else 10000) or len(orders) != (2 if first else 18):
        raise ValueError("Split")
    out.mkdir(parents=True, exist_ok=False)
    record_json(out / "protocol.json", protocol(cfg, base))
    models = {}
    for m in ("free", *MODES) if first else MODES:
        torch.manual_seed(SEED)
        model = Vectors()
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, len(orders), eta_min=0.0003
        )
        models[m] = model, opt, sched
    history = []
    for e, h in enumerate(orders):
        chunks = batches(offsets, e)
        if order_hash(chunks) != h:
            raise ValueError("Order mismatch")
        total = {m: torch.zeros(5) for m in models}
        n = links = 0
        for ids in chunks:
            a, y, idx, k, c, r, target = pack([rows[i] for i in ids])
            top = topology([n for i in ids for n in counts[i]], idx, len(a))
            num = len(top[3])
            ref = supports(y.sinh() * 120, top[0], num)
            pairs = neighbors(ref, [len(counts[i]) for i in ids])
            n += len(target)
            links += len(pairs[0])
            for m, (model, opt, _) in models.items():
                opt.zero_grad(set_to_none=True)
                output = model(a, idx, k, c, r, False, top)
                loss = objective(output, y, target, top[1])
                obj = loss[0] + 0.25 * loss[1:].sum()
                extra = torch.zeros(())
                if m != "free":
                    diff = supports(output[0], top[0], num) - ref
                    extra = auxiliary(diff, pairs, m)
                    obj = obj + 0.25 * extra
                obj.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total[m][:4] += loss.detach()
                total[m][4] += extra.detach()
        if n != (3971 if first else 301662) or links < 1:
            raise ValueError("Lost training data")
        for _, _, sched in models.values():
            sched.step()
        summary = {m: (v / len(chunks)).tolist() for m, v in total.items()}
        if (
            first
            and summary["free"][:4]
            != read(base / "done.json")["history"][e]["loss"]["free"]
        ):
            raise ValueError("Free losses changed")
        history.append(
            {"seams": n, "links": links, "steps": len(chunks), "loss": summary}
        )
        print(
            e + 1,
            n,
            links,
            {m: round(v[-1], 6) for m, v in summary.items()},
            flush=True,
        )
    if first and any(
        not torch.equal(a, b)
        for a, b in zip(
            models["free"][0].parameters(), old["free"].parameters(), strict=True
        )
    ):
        raise ValueError("Free weights changed")
    weights = {}
    for m in MODES:
        f = out / (m + ".pt")
        torch.save(models[m][0].state_dict(), f)
        weights[m] = digest(f)
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "small": first,
            "orders": orders,
            "history": history,
            "weights": weights,
        },
    )
    restore(cfg, base, out)
    print("sealed", level, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "receiver",
        "vectors",
        "root",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
