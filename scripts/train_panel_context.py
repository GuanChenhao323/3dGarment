"""Train matched chord heads with fixed local, panel-neighbour or signed feed context."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from draw_closed_lengths import factors
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_panel_vectors import Vectors, objective, sizes, sums, topology
from train_reachable_vertex import prepare
from train_receiver import pack, shape_targets
from train_remaining_counts import order_hash
from train_signed_feed import decode, directions
from train_signed_feed import helpers as previous
from train_signed_feed import load as feed
from train_stitch_vertex import WIDTH

MODES = ("own", "peer", "feed")
PANEL = 12
DIM = WIDTH + 3 * PANEL + 8


def helpers():
    return {
        **previous(),
        **signature(
            (
                "train_panel_vectors",
                "train_closed_lengths",
                "train_signed_feed",
                "train_stitch_vertex",
                "draw_closed_lengths",
                "train_reachable_vertex",
            )
        ),
    }


def augment(x, idx, ratio, top):
    """Summarize predicted vertices only. idx rows are the two sides of consecutive stitches."""
    panel, nxt, sewn, count = top
    xy = x[:, 96:98].sinh()
    n = len(count)

    def pool(t):
        return sums(t, panel, n)

    ctr = xy - (pool(xy) / count[:, None])[panel]
    chord = (xy[nxt] - xy).norm(dim=1)
    u, v = ctr.unbind(1)
    moments = torch.stack(
        (
            torch.ones_like(u) / 8,
            sewn.float() / 8,
            chord / 10,
            chord * sewn / 10,
            u.abs() / count[panel],
            v.abs() / count[panel],
            (u * v[nxt] - u[nxt] * v) / 4,
            u * v / count[panel],
        ),
        1,
    )
    extent = torch.segment_reduce(torch.cat((ctr, -ctr), 1), "max", lengths=count)
    desc = torch.cat((pool(moments), extent), 1)
    ids = idx[:, 0]
    target = ids.reshape(-1, 2).flip(1).flatten()
    prev = torch.empty_like(nxt)
    prev[nxt] = torch.arange(len(nxt))

    def across(a):
        return a.new_zeros((len(x), a.size(1))).index_copy(0, ids, a[panel[target]])

    peer = across(desc)
    if (
        ratio.shape != (len(ids) // 2, 2)
        or torch.any(ratio < 1)
        or torch.any((ratio > 1).all(1))
    ):
        raise ValueError("Bad direction")
    signed = 1 - 1 / ratio
    signed = (signed - signed.flip(1)).flatten()
    side = x.new_zeros(len(x)).index_copy(0, ids, signed)
    # Each panel communicates the requested shortening and receipt along its boundary.
    donor = chord[ids] * signed.clamp_min(0)
    carry = x.new_zeros((len(x), 2)).index_copy(
        0, ids, torch.stack((donor, donor.reshape(-1, 2).flip(1).flatten()), 1)
    )
    flow = pool(carry)
    other = across(flow)
    z = torch.cat(
        (
            x,
            desc[panel],
            peer[prev],
            peer,
            side[prev, None],
            side[:, None],
            flow[panel],
            other[prev],
            other,
        ),
        1,
    )
    if z.shape != (len(x), DIM) or not torch.isfinite(z).all():
        raise ValueError("Bad context")
    return z


def masked(z, mode):
    if mode not in MODES:
        raise ValueError("Unknown ablation")
    if mode == "feed":
        return z
    a = z.clone()
    a[:, (WIDTH + PANEL if mode == "own" else DIM - 8) :] = 0
    return a


class Context(Vectors):
    def __init__(self):
        super().__init__()
        self.head[0] = nn.Linear(DIM, 96)


@torch.no_grad()
def cache_rows(net, x, cfg, data, plain, relations, model, small):
    predictor = feed(model, cfg, plain, relations)["separate"]
    offsets, cache = prepare(net, x, heads(relations, plain, cfg), data, small)
    rows = shape_targets(cache, data)
    del cache
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        seq = f["steps"][:, 0]
    counts = [sizes(seq[i:j]) for i, j in pairwise(offsets)]
    for lo in range(0, len(rows), 32):
        batch = rows[lo : lo + 32]
        a, _, idx, *_ = pack(batch)
        top = topology(
            [c for v in counts[lo : lo + len(batch)] for c in v], idx, len(a)
        )
        ratio = factors(decode(predictor(directions(a, idx)))[0])
        z = augment(a, idx, ratio, top)
        chunks = z.split([len(t[0]) for t in batch])
        rr = ratio.split([len(t[2]) // 2 for t in batch])
        for j, (r, w, v) in enumerate(zip(batch, chunks, rr, strict=True)):
            rows[lo + j] = (w.clone(), *r[1:5], v.clone(), r[-1])
    print("prepared", len(rows), flush=True)
    return offsets, rows, counts


def run(features, data, serial, plain, relations, fit, out, small):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    offsets, rows, counts = cache_rows(net, x, cfg, data, plain, relations, fit, small)
    orders = (
        [order_hash(batches(offsets, e)) for e in range(2)] if small else cfg["orders"]
    )
    if len(rows) != (128 if small else 10000) or len(cfg["orders"]) != 18:
        raise ValueError("Split")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": helpers(),
            "paired": cfg["paired"],
            "fits": [digest(d / "done.json") for d in (plain, relations, fit)],
            "seed": SEED,
            "orders": orders,
            "small": small,
            "iterations": 2,
            "axial_cost": 20,
            "loss": [1, 0.25, 0.25, 0.25],
        },
    )
    source = digest(out / "protocol.json")
    models = {}
    for m in MODES:
        torch.manual_seed(SEED)
        model = Context()
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, len(orders), eta_min=0.0003
        )
        models[m] = model, opt, sched
    history = []
    for epoch, stamp in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != stamp:
            raise ValueError("Order")
        total = {m: torch.zeros(4) for m in MODES}
        n = 0
        for ids in chunks:
            a, y, idx, k, c, r, target = pack([rows[i] for i in ids])
            top = topology([n for i in ids for n in counts[i]], idx, len(a))
            n += len(target)
            for m, (model, opt, _) in models.items():
                opt.zero_grad(set_to_none=True)
                output = model(masked(a, m), idx, k, c, r, False, top)
                loss = objective(output, y, target, top[1])
                (loss[0] + 0.25 * loss[1:].sum()).backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total[m] += loss.detach()
        if n != (3971 if small else 301662):
            raise ValueError("Lost stitches")
        for _, _, sched in models.values():
            sched.step()
        history.append(
            {
                "steps": len(chunks),
                "seams": n,
                "loss": {m: (v / len(chunks)).tolist() for m, v in total.items()},
            }
        )
        print(
            epoch + 1,
            n,
            {m: [round(t, 6) for t in v] for m, v in history[-1]["loss"].items()},
            flush=True,
        )
    weights = {}
    for m, (model, _, _) in models.items():
        file = out / (m + ".pt")
        if file.exists():
            old = torch.load(file, map_location="cpu", weights_only=True)
            if any(not torch.equal(old[k], v) for k, v in model.state_dict().items()):
                raise ValueError("Different training run")
        else:
            torch.save(model.state_dict(), file)
        weights[m] = digest(file)
    print("sealed", len(rows), flush=True)
    record_json(
        out / "done.json", {"source": source, "weights": weights, "history": history}
    )


def load(root, cfg, plain, relations, fit):
    meta = read(root / "protocol.json")
    done = read(root / "done.json")
    if (
        meta["code"] != digest(Path(__file__))
        or meta["helpers"] != helpers()
        or meta["paired"] != cfg["paired"]
        or meta["fits"] != [digest(d / "done.json") for d in (plain, relations, fit)]
        or done["source"] != digest(root / "protocol.json")
        or len(meta["orders"]) != len(done["history"])
        or (not meta["small"] and meta["orders"] != cfg["orders"])
    ):
        raise ValueError("Stale fit")
    layers = {}
    for m in MODES:
        file = root / (m + ".pt")
        if digest(file) != done["weights"][m]:
            raise ValueError("Stale weights")
        layer = Context()
        layer.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        layers[m] = layer.eval()
    return layers, meta["small"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "fit", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    run(**vars(ap.parse_args()))
