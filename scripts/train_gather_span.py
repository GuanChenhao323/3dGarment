"""Learn gather endpoint separations on a frozen image generator."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_pair_readout import heads
from predict_receiver import load as receiver
from predict_stitch_program import digest, read, record_json
from torch.nn import functional as F
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_reachable_vertex import penalty, prepare
from train_receiver import Receiver, manifest, pack
from train_remaining_counts import order_hash

ARMS = ("span", "contrast")


def spans(x, idx):
    xy = 120 * x.sinh()
    return (xy[idx[:, 1]] - xy[idx[:, 0]]).norm(dim=1).reshape(-1, 2)


def extra(arm, pred, idx, label, target):
    if arm not in ARMS:
        raise ValueError("Unknown objective")
    take = label[:, 0] >= 3
    if not take.any():
        return pred.sum() * 0
    e = (spans(pred, idx)[take] - target[take]) / 120
    # Half-difference has the same per-side maximal derivative as the mean side loss.
    if arm == "contrast":
        e = (e[:, 0] - e[:, 1]) / 2
    return F.smooth_l1_loss(e, torch.zeros_like(e), beta=0.1)


def fit(arm, cache, offsets, orders, out, control):
    stamp = digest(out / "protocol.json")
    torch.manual_seed(SEED)
    net = Receiver().vertex
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for epoch, order in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != order:
            raise ValueError("Order changed")
        stats = np.zeros(3)
        count = 0
        for ids in chunks:
            x, y, idx, k, c, label, target = pack([cache[i] for i in ids])
            opt.zero_grad(set_to_none=True)
            pred = net(x)
            pos = F.smooth_l1_loss(pred, y, beta=0.1)
            metric = penalty(pred, idx, k, c, label, 0.0)
            aux = (
                extra(arm, pred, idx, label, target)
                if arm != "replay"
                else pos.new_zeros(())
            )
            (pos + 0.25 * metric + 0.25 * aux).backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            count += len(label)
            stats += [float(t.detach()) for t in (pos, metric, aux)]
        sched.step()
        if count != sum(len(t[5]) for t in cache):
            raise ValueError("Missing labels")
        history.append(
            {
                "steps": len(chunks),
                "count": count,
                "loss": (stats / len(chunks)).tolist(),
            }
        )
        print(arm, epoch + 1, count, (stats / len(chunks)).round(6), flush=True)
    if arm == "replay":
        for key, t in control.state_dict().items():
            if not torch.equal(net.state_dict()[key], t):
                raise ValueError("Different control " + key)
        print("exact vertex replay", flush=True)
        return
    torch.save(net.state_dict(), out / (arm + ".pt"))
    record_json(
        out / (arm + ".json"),
        {
            "source": stamp,
            "arm": arm,
            "history": history,
            "weights": digest(out / (arm + ".pt")),
        },
    )


def protocol(cfg, plain, relations, coordinates, small):
    return {
        "parent": manifest(cfg, plain, relations, small),
        "code": digest(Path(__file__)),
        "control": digest(coordinates / "done.json"),
        "seed": SEED,
        "epochs": 2 if small else 18,
    }


def load(root, cfg, plain, relations, coordinates, first):
    meta = read(root / "protocol.json")
    small = meta["parent"]["small"]
    stamp = digest(root / "protocol.json")
    seal = read(root / "done.json")
    if (
        (small and not first)
        or seal["source"] != stamp
        or meta != protocol(cfg, plain, relations, coordinates, small)
    ):
        raise ValueError("Stale training protocol")
    models = {}
    for arm in ARMS:
        f = root / (arm + ".json")
        v = read(f)
        w = root / (arm + ".pt")
        if (
            seal["files"][arm] != digest(f)
            or v["arm"] != arm
            or v["source"] != stamp
            or len(v["history"]) != meta["epochs"]
            or v["weights"] != digest(w)
        ):
            raise ValueError("Stale vertex model")
        layer = Receiver().vertex
        layer.load_state_dict(torch.load(w, weights_only=True, map_location="cpu"))
        models[arm] = layer.eval()
    return models, small


def train(features, data, serial, plain, relations, coordinates, out, small):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    layers, tiny = receiver(coordinates, cfg, plain, relations, True)
    if (
        tiny != small
        or len(x) != 10000
        or len(cfg["orders"]) != 18
        or not out.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Wrong cohort")
    offsets, rows = prepare(net, x, heads(relations, plain, cfg), data, small)
    cache = [
        (x, y, idx, k, c, labels[:, 1], spans(y, idx))
        for x, y, idx, k, c, labels in rows
    ]
    orders = (
        [order_hash(batches(offsets, i)) for i in range(2)] if small else cfg["orders"]
    )
    out.mkdir(parents=True)
    record_json(
        out / "protocol.json", protocol(cfg, plain, relations, coordinates, small)
    )
    for arm in ("replay", *ARMS):
        fit(arm, cache, offsets, orders, out, layers["independent"].vertex)
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "files": {a: digest(out / (a + ".json")) for a in ARMS},
        },
    )
    print("complete", len(cache), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "coordinates",
        "out",
    ):
        ap.add_argument(name, type=Path)
    ap.add_argument("--small", action="store_true")
    train(**vars(ap.parse_args()))
