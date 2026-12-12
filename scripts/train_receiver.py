"""Matched gather readouts with and without a differentiable route to vertices."""

import argparse
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import FREE, GATHER_MIN
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_reachable_vertex import lengths, penalty, prepare
from train_remaining_counts import order_hash
from train_stitch_vertex import WIDTH, Vertex
from transfer_vertex import helpers

ARMS = ("independent", "shared")


def sources():
    return {
        **helpers(),
        **signature(
            (
                "train_reachable_vertex",
                "transfer_vertex",
                "train_stitch_vertex",
                "train_pair_readout",
                "predict_pair_readout",
            )
        ),
    }


def shape_targets(cache, data):
    # Ground-truth curves are available only to the auxiliary loss, never to forward().
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        s, v, o = (f[k] for k in ("steps", "values", "offsets"))
    rows = []
    for i, row in enumerate(cache):
        x, y, idx, kind, c, labels = row
        sl = slice(o[i], o[i + 1])
        keep = s[sl, 0] >= FREE
        xy = torch.from_numpy(v[sl][keep])
        if not torch.equal(y, xy[:, :2]):
            raise ValueError("Misaligned coordinates")
        a, b = idx.T
        k = torch.from_numpy(s[sl, -1][keep])[a]
        if not ((k >= 0) & (k <= 3)).all():
            raise ValueError("Bad curve target")
        size = lengths(
            120 * (y[b].sinh() - y[a].sinh()), k, 60 * xy[a, 2:6].sinh()
        ).view(-1, 2)
        if not torch.isfinite(size).all() or (size < 0).any():
            raise ValueError("Invalid edge length")
        rows.append((x, y, idx, kind, c, labels[:, 1], size))
    return rows


def pack(rows):
    offsets = np.cumsum([0] + [len(r[0]) for r in rows[:-1]])
    return tuple(
        torch.cat(
            [
                r[j] + int(d) if j == 2 else r[j]
                for r, d in zip(rows, offsets, strict=True)
            ]
        )
        for j in range(7)
    )


class Receiver(nn.Module):
    def __init__(self):
        super().__init__()
        self.vertex = Vertex()
        # Two directed evaluations per stitch, with shared weights for both orientations.
        self.readout = nn.Sequential(nn.Linear(4 * 98, 64), nn.SiLU(), nn.Linear(64, 2))

    def forward(self, x, idx, program, shared):
        ends = x[idx, :98].reshape(-1, 2, 196)
        z = self.readout(torch.cat([ends, ends.flip(1)], 2))
        scale = z[:, :, 0]
        log_ratio = z[:, :, 1]
        if shared:
            role = program[:, :5].softmax(1)[:, 3:5]
            amount = log_ratio.clamp_min(np.log1p(GATHER_MIN))
            donor = scale + amount
            # Each corner can have one incoming and one outgoing incident stitch.
            messages = torch.stack(
                [
                    role,
                    role * scale,
                    role * amount,
                    role * donor,
                    role.flip(1),
                    (role * scale).flip(1),
                    (role * amount).flip(1),
                ],
                2,
            ).reshape(-1, 7)
            x = x.clone()
            x[idx[:, 0], WIDTH - 7 :] = messages
            x[idx[:, 1], WIDTH - 36 : WIDTH - 29] = messages
        return self.vertex(x), scale, log_ratio


def auxiliary(scale, amount, labels, size):
    # log length in units of 120 mm, log gather ratio. Supervise the correct donor only.
    rows = torch.where(labels[:, 0] >= 3)[0]
    if len(rows) == 0:
        return (scale.sum() + amount.sum()) * 0
    side = labels[rows, 0].long() - 3
    if (size[rows] <= 0).any():
        raise ValueError("Degenerate training gather")
    target = (size[rows, 1 - side] / 120).log()
    a = F.smooth_l1_loss(scale[rows, side], target, beta=0.1)
    b = F.smooth_l1_loss(amount[rows, side], labels[rows, 1], beta=0.05)
    return a + b


def fit(arm, cache, offsets, orders, program, out):
    stamp = digest(out / "protocol.json")
    weight, mark = out / (arm + ".pt"), out / (arm + ".json")
    if mark.exists():
        meta = read(mark)
        if (
            meta["source"] != stamp
            or meta["weights"] != digest(weight)
            or meta["arm"] != arm
            or len(meta["history"]) != len(orders)
        ):
            raise ValueError("Stale model")
        return
    torch.manual_seed(SEED)
    model = Receiver()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for epoch, order in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != order:
            raise ValueError("Order mismatch")
        stats = np.zeros(3)
        count = 0
        for ids in chunks:
            x, y, idx, k, c, label, size = pack([cache[i] for i in ids])
            with torch.no_grad():
                logits = program(x[idx[:, 0], :96].reshape(-1, 2, 96))
            opt.zero_grad(set_to_none=True)
            pred, scale, amount = model(x, idx, logits, arm == "shared")
            pos = F.smooth_l1_loss(pred, y, beta=0.1)
            metric = penalty(pred, idx, k, c, label, 0.0)
            aux = auxiliary(scale, amount, label, size)
            (pos + 0.25 * metric + 0.25 * aux).backward()
            for module in (model.vertex, model.readout):
                torch.nn.utils.clip_grad_norm_(
                    module.parameters(), 1.0, error_if_nonfinite=True
                )
            opt.step()
            count += len(label)
            stats += np.array([float(t.detach()) for t in (pos, metric, aux)])
        sched.step()
        if count != sum(len(r[5]) for r in cache):
            raise ValueError("Missing stitch")
        history.append(
            {
                "steps": len(chunks),
                "count": count,
                "loss": (stats / len(chunks)).tolist(),
            }
        )
        print(arm, epoch + 1, count, (stats / len(chunks)).round(6), flush=True)
    torch.save(model.state_dict(), weight)
    record_json(
        mark,
        {"source": stamp, "weights": digest(weight), "history": history, "arm": arm},
    )


def manifest(cfg, plain, relations, small):
    return {
        "code": digest(Path(__file__)),
        "helpers": sources(),
        "training": cfg,
        "plain": digest(plain / "done.json"),
        "relations": digest(relations / "done.json"),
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
        raise ValueError("Wrong cohort or destination")
    models = heads(relations, plain, cfg)
    offsets, cache = prepare(net, x, models, data, small)
    cache = shape_targets(cache, data)
    orders = (
        [order_hash(batches(offsets, i)) for i in range(2)] if small else cfg["orders"]
    )
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {**manifest(cfg, plain, relations, small), "orders": orders},
    )
    for arm in ARMS:
        fit(arm, cache, offsets, orders, models["program"], out)
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "files": {arm: digest(out / (arm + ".json")) for arm in ARMS},
        },
    )
    print("trained", len(cache), len(orders), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "data", "serial", "plain", "relations", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--small", action="store_true")
    train(**vars(ap.parse_args()))
