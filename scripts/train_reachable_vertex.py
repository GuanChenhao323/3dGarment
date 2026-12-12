"""Train coordinates with a lower bound on seam error remaining after bounded projection."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from torch.nn import functional as F
from train_anonymous import SEED, batches, gather
from train_pair_readout import backbone, encode
from train_remaining_counts import order_hash
from train_stitch_vertex import Vertex, combine, features, helpers, links

# Position units for the internal coordinate head are 120 mm. All loss inputs below are mm.
MODES = {"measured": (0, 10.0), "program": (1, 10.0), "direct": (1, 0.0)}
nodes, weights = np.polynomial.legendre.leggauss(12)
T = torch.tensor((nodes + 1) / 2, dtype=torch.float32)[None, :, None]
W = torch.tensor(weights / 2, dtype=torch.float32)


def lengths(d, kind, c):
    """Use the frozen decoder's line, offset Bezier or signed sagitta parameterization."""
    chord = d.norm(dim=1)
    out = chord.clone()
    for k in (1, 2, 3):
        mask = kind == k
        if not mask.any():
            continue
        delta = d[mask, None, :]
        u = c[mask, None, :2]
        if k == 3:
            a = u[:, 0, 0].abs()
            h = chord[mask] / 2
            radius2 = (a.square() + h.square()) / a.clamp_min(1e-6)
            out[mask] = torch.where(
                a < 1e-6, 2 * h, 2 * radius2 * torch.atan2(a, h.clamp_min(1e-7))
            )
            continue
        t = T.to(d)
        if k == 1:
            tangent = delta + 2 * (1 - 2 * t) * u
        else:
            v = c[mask, None, 2:]
            tangent = 3 * (
                (1 - t).square() * u
                + 2 * (1 - t) * t * (delta + v - u)
                - t.square() * v
            )
        out[mask] = tangent.norm(dim=2) @ W.to(d)
    return out


def remaining(length, span, label, budget):
    """Relax shared endpoints and curve interiors. Stop gradients through the allowance."""
    code = label[:, 0].long()
    flip = (code == 2) | (code == 4)
    ratio = torch.where(code == 0, 1.0, label[:, 1].exp())
    a, b = torch.where(flip[:, None], length.flip(1), length).unbind(1)
    margin = length.detach() * 2 * budget / span.detach().clamp_min(1e-6)
    u, v = torch.where(flip[:, None], margin.flip(1), margin).unbind(1)
    # Long-side equality after gathering, or a directed interval under ease.
    high = (a - u).clamp_min(0) / ratio - b - v
    low = (b - v).clamp_min(0) - (a + u) / torch.where(code >= 3, ratio, 1.0)
    return (torch.maximum(high, low) - 3.0).relu()


def penalty(pred, indices, kind, c, labels, budget):
    xy = 120 * pred.sinh()
    delta = xy[indices[:, 1]] - xy[indices[:, 0]]
    size = lengths(delta, kind, c).reshape(-1, 2)
    span = delta.abs().sum(1).reshape(-1, 2)
    err = remaining(size, span, labels, budget) / 120
    return F.smooth_l1_loss(err, torch.zeros_like(err), beta=0.1)


@torch.no_grad()
def prepare(net, x, models, data, small):
    meta = read(data / "protocol.json")
    for key in ("shapes.npz", "geometry.npy", "program.npy"):
        if digest(data / key) != meta["files"][key]:
            raise ValueError("Changed targets")
    with np.load(data / "shapes.npz", allow_pickle=False) as a:
        steps, values, offsets = (a[k] for k in ("steps", "values", "offsets"))
    labels = torch.from_numpy(
        np.stack(
            [
                np.load(data / (m + ".npy"), allow_pickle=False)
                for m in ("geometry", "program")
            ],
            axis=1,
        )
    )
    if len(offsets) != 10001 or len(labels) != len(steps):
        raise ValueError("Unpaired samples")
    if small:
        offsets = offsets[:129]
    cache = [None] * (len(offsets) - 1)
    empty = np.empty((len(steps), 0), np.float32)
    for ids in batches(offsets, 0):
        seq, lens, coords, _ = gather((steps, values, offsets), empty, ids)
        h, k, v = encode(net, x[ids], seq, lens)
        for j, i in enumerate(ids):
            n = int(lens[j])
            tokens = seq[j, :n, 0].tolist()
            (base, sides), _, mask = features(
                h[j, :n], k[j, :n], v[j, :n], tokens, models
            )
            idx, nxt, *_ = links(tokens)
            sides_idx = idx[:, :2].flatten()
            remap = mask.long().cumsum(0) - 1
            pair = torch.stack((sides_idx, nxt[sides_idx]), 1)
            if not mask[pair].all():
                raise ValueError("Missing vertex")
            cache[i] = (
                combine(base, sides, "paired"),
                coords[j, :n, :2][mask],
                remap[pair],
                k[j, sides_idx].argmax(1),
                60 * v[j, sides_idx, 2:6].sinh(),
                labels[int(offsets[i]) + idx[:, 2]],
            )
    return offsets, cache


def fit(cache, offsets, orders, out, mode):
    column, budget = MODES[mode]
    file = out / (mode + ".pt")
    marker = out / (mode + ".json")
    source = digest(out / "protocol.json")
    if marker.exists():
        existing = read(marker)
        if (
            existing["weights"] != digest(file)
            or existing["source"] != source
            or len(existing["history"]) != len(orders)
        ):
            raise ValueError("Stale fit")
        return
    torch.manual_seed(SEED)
    net = Vertex()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for epoch, order in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != order:
            raise ValueError("Changed order")
        total = np.zeros(2)
        count = 0
        for ids in chunks:
            group = [cache[i] for i in ids]
            idx = torch.cat(
                [
                    r[2] + int(offset)
                    for r, offset in zip(
                        group,
                        np.cumsum([0] + [len(r[0]) for r in group[:-1]]),
                        strict=True,
                    )
                ]
            )
            x, target, k, c, y = [
                torch.cat([r[j] for r in group]) for j in (0, 1, 3, 4, 5)
            ]
            opt.zero_grad(set_to_none=True)
            pred = net(x)
            position = F.smooth_l1_loss(pred, target, beta=0.1)
            metric = penalty(pred, idx, k, c, y[:, column], budget)
            loss = position + 0.25 * metric
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += np.array([float(position.detach()), float(metric.detach())])
            count += len(y)
        sched.step()
        if count != sum(len(r[5]) for r in cache):
            raise ValueError("Lost seams")
        history.append(
            {
                "seams": count,
                "steps": len(chunks),
                "loss": (total / len(chunks)).tolist(),
            }
        )
        print(
            mode,
            epoch + 1,
            count,
            np.round(total / len(chunks), 6).tolist(),
            flush=True,
        )
    torch.save(net.state_dict(), file)
    record_json(
        marker,
        {"mode": mode, "history": history, "weights": digest(file), "source": source},
    )


def run(features, data, serial, plain, relations, out, small):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    if len(x) != 10000 or len(cfg["orders"]) != 18:
        raise ValueError("Wrong cohort")
    offsets, cache = prepare(net, x, heads(relations, plain, cfg), data, small)
    orders = (
        [order_hash(batches(offsets, e)) for e in range(2)] if small else cfg["orders"]
    )
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": helpers(),
            "plain": digest(plain / "done.json"),
            "relations": digest(relations / "done.json"),
            "orders": orders,
            "n": len(cache),
            "small": small,
        },
    )
    files = {}
    for m in MODES:
        fit(cache, offsets, orders, out, m)
        files[m] = digest(out / (m + ".json"))
    record_json(
        out / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )
    print("complete", len(cache), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    run(**vars(ap.parse_args()))
