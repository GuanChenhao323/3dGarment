"""At a fixed fit compare gradients before and after guarding invalid centroids."""

import argparse
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import FREE
from curve_assignment_loss import auxiliary, chamfer, profile, sample
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_anonymous import batches
from train_curve_assignment import MODES, prepared, protocol
from train_pair_readout import backbone
from train_panel_vectors import Vectors, load, objective, topology
from train_receiver import pack
from train_remaining_counts import order_hash


def bound(xy, top, k, c):
    dense = sample(xy.double(), top, k, c)
    with torch.no_grad():
        ids, nxt, _, sizes = top
        paths = profile(xy.double(), nxt, k, c.double())
        lo = paths.new_full((len(sizes), 2), torch.inf).scatter_reduce_(
            0, ids[:, None].expand(-1, 2), paths.amin(1), "amin"
        )
        hi = paths.new_full((len(sizes), 2), -torch.inf).scatter_reduce_(
            0, ids[:, None].expand(-1, 2), paths.amax(1), "amax"
        )
        centroid = xy[sizes.cumsum(0) - sizes].double() - dense[:, 0]
        away = torch.maximum(lo - centroid, centroid - hi).amax(1) > 1e-3
        span = (hi - lo).amax(1)
    stable = torch.where(
        away[:, None, None], dense - dense.mean(1, keepdim=True), dense
    )
    return dense.to(xy), stable.to(xy), away, span


def comparison(net, args, top, kind, par, plans, targets):
    a, y, idx, k, c, r, target = args
    out = net(a, idx, k, c, r, False, top)
    loss = objective(out, y, target, top[1])
    base = loss[0] + 0.25 * loss[1:].sum()
    raw, safe, mask, span = bound(out[0], top, kind, par)
    if not torch.equal(raw.detach(), sample(out[0].detach(), top, kind, par)):
        raise ValueError("Altered original samples")

    def gradient(x, retain):
        diag, excess, _ = auxiliary(x, targets, plans)
        total = base + (0.25 * diag + excess) / 120
        values = torch.autograd.grad(
            total, tuple(net.parameters()), retain_graph=retain
        )
        v = torch.cat([u.flatten().double() for u in values])
        if not torch.isfinite(v).all() or v.norm() == 0:
            raise ValueError("Undefined direction")
        return v

    v = gradient(raw, bool(mask.any()))
    if mask.any():
        u = gradient(safe, False)
        cosine = float((v @ u) / (v.norm() * u.norm()))
    else:
        u = v
        cosine = 1.0
    with torch.no_grad():
        errors = chamfer(raw.double(), targets.double())
    return {
        "panels": len(mask),
        "outside": int(mask.sum()),
        "peak_um": round(1000 * raw.detach().abs().max().item()),
        "guarded_um": round(1000 * safe.detach().abs().max().item()),
        "span_um": round(1000 * span.max().item()),
        "diagonal_um": round(1000 * errors.sum().item()),
        "outside_um": round(1000 * errors[mask].sum().item()),
        "unguarded_norm": v.norm().item(),
        "guarded_norm": u.norm().item(),
        "cosine": cosine,
    }


def aggregate(rows):
    data = []
    for m in MODES:
        selected = [r["values"][m] for r in rows]
        n = len(rows)
        summary = dict(
            support="train",
            method=m,
            n=n,
            affected=sum(z["outside"] > 0 for z in selected),
            discordant=sum(z["cosine"] < 0.5 for z in selected),
            opposing=sum(z["cosine"] < 0 for z in selected),
            oversized=sum(
                z["unguarded_norm"] > 10 * z["guarded_norm"] for z in selected
            ),
            **{
                k: sum(z[k] for z in selected)
                for k in ("panels", "outside", "diagonal_um", "outside_um")
            },
            **{
                k: max(z[k] for z in selected)
                for k in ("span_um", "peak_um", "guarded_um")
            },
        )
        data.append(summary)
    return data


def run(features, data, serial, plain, relations, receiver, vectors, root, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    private(root)
    frozen, x, cfg = backbone(features, data, serial, plain, "train")
    base = vectors / "full"
    fit = receiver / "full"
    if load(base, cfg, plain, relations, fit)[1]:
        raise ValueError("Pilot weights")
    prior = root / "curve_assignment_v2/full"
    source = prior / "epoch_01.pt"
    check = torch.load(source, map_location="cpu", weights_only=True)
    if (
        read(prior / "protocol.json") != protocol(cfg, base)
        or check["protocol"] != digest(prior / "protocol.json")
        or len(check["history"]) != 1
        or check["history"][0]["panels"] != 109440
    ):
        raise ValueError("Wrong checkpoint")
    models = {}
    for m in MODES:
        net = Vectors()
        net.load_state_dict(check["models"][m][0])
        models[m] = net.train()
    out = root / "centroid_probe"
    out.mkdir(exist_ok=True)
    info = {
        "code": digest(Path(__file__)),
        "checkpoint": digest(source),
        "source": check["protocol"],
        "helpers": signature(
            (
                "train_curve_assignment",
                "curve_assignment_loss",
                "train_panel_vectors",
                "factor_panel_matches",
            )
        ),
        "plan": digest(Path("docs/centroid-control.md")),
        "paired": cfg["paired"],
        "order": cfg["orders"][1],
    }
    record_json(out / "protocol.json", info)
    stamp = digest(out / "protocol.json")
    prev = None if first else read(out / "first.json")
    if prev and prev["source"] != stamp:
        raise ValueError("Pilot source")
    offsets, rows, counts, controls, targets, plans = prepared(
        frozen, x, cfg, data, plain, relations, fit, False
    )
    chunks = batches(offsets, 1)
    if len(chunks) != 313 or order_hash(chunks) != info["order"]:
        raise ValueError("Wrong schedule")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        s, v = f["steps"], f["values"]
    hashes = {}
    records = []
    for j, ids in enumerate(chunks[:4] if first else chunks):
        args = pack([rows[i] for i in ids])
        top = topology([n for i in ids for n in counts[i]], args[2], len(args[0]))
        label = torch.cat([targets[i] for i in ids])
        ix = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in ids])
        ix = ix[s[ix, 0] >= FREE]
        with torch.no_grad():
            reference, _, bad, _ = bound(
                args[1].sinh() * 120,
                top,
                torch.from_numpy(s[ix, -1]),
                60 * torch.from_numpy(v[ix, 2:6]).sinh(),
            )
            if bad.any() or not torch.allclose(reference, label, rtol=1e-5, atol=0.001):
                raise ValueError(
                    f"Training target check {j + 1}, excursions {int(bad.sum())}, drift {float((reference - label).abs().max())}"
                )
        kind = torch.cat([controls[i][0] for i in ids])
        par = torch.cat([controls[i][1] for i in ids])
        books = [plans[i] for i in ids]
        values = {
            m: comparison(
                models[m], args, top, kind, par, books if m == "graph" else None, label
            )
            for m in MODES
        }
        record = {
            "source": stamp,
            "batch": j + 1,
            "ranks": (ids + 1).tolist(),
            "values": values,
        }
        name = f"batch_{j + 1:03d}.json"
        record_json(out / name, record)
        hashes[name] = digest(out / name)
        if prev and j < 4 and prev["files"][name] != hashes[name]:
            raise ValueError("Pilot drift")
        records.append(record)
        if (j + 1) % 50 == 0:
            print("batch", j + 1, flush=True)
    result = aggregate(records)
    record_json(
        out / ("first.json" if first else "all.json"),
        {"source": stamp, "files": hashes, "summary": result},
    )
    print("complete", len(records), result, flush=True)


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
