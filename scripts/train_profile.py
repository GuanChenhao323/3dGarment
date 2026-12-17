"""Direct ordinal supervision for the whole garment, independently of slot names."""

import argparse
from pathlib import Path

import numpy as np
import torch
from marginal_draw import examples
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import FIT
from seam_fragments import signature
from torch.nn import functional as F
from train_aligned_quotas import Slots
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_remaining_counts import order_hash

HEADS = ("profile", "shuffled", "totals")


def encode(y, widths):
    if y.shape[1] != len(widths) or (y < 0).any() or (y > widths).any():
        raise ValueError("Unsupported labels")
    target = np.concatenate(
        [v[:, None] >= np.arange(1, k + 1) for k, v in zip(widths, y.T, strict=True)],
        axis=1,
    )
    return torch.from_numpy(target).float()


def labels(y, n=None):
    widths = y.max(axis=0).tolist()
    endpoints = y @ np.arange(y.shape[1])
    if (endpoints % 2).any():
        raise ValueError("Odd endpoint count")
    totals = np.stack((y.sum(1), endpoints // 2), axis=1)
    w = totals.max(0)
    gap = sum(widths) - int(w.sum())
    if gap < 0:
        raise ValueError("Profile too narrow")
    counts = (w + np.array([gap // 2, gap - gap // 2])).tolist()
    y = y[:n]
    totals = totals[:n]
    a = encode(y, widths)
    shuffled = a[np.random.default_rng(SEED).permutation(len(y))]
    return {"profile": widths, "shuffled": widths, "totals": counts}, {
        "profile": a,
        "shuffled": shuffled,
        "totals": encode(totals, counts),
    }


def network(dim, out):
    return Slots(dim, [range(out)]).net


def protocol(root, data, plain, cfg):
    path = root / "marginal_draw"
    d = read(path / "protocol.json")
    if (
        d["training"] != digest(data / "protocol.json")
        or d["fit"] != FIT
        or d["code"] != digest(Path(__file__).with_name("marginal_draw.py"))
    ):
        raise ValueError("Wrong training features")
    return {
        "code": digest(Path(__file__)),
        "helpers": {
            **d["helpers"],
            **signature(
                (
                    "marginal_draw",
                    "train_aligned_quotas",
                    "train_anonymous",
                    "train_remaining_counts",
                    "train_pair_readout",
                )
            ),
        },
        "plan": digest(Path("docs/profile-heads.md")),
        "data": d["training"],
        "bins": d["bins"],
        "paired": cfg["paired"],
        "plain": digest(plain / "done.json"),
        "seed": SEED,
        "fit": FIT,
    }


def restore(root, data, plain, cfg, x, first=False):
    out = root / "profile_fit"
    path = out / ("first" if first else "all")
    m = read(path / "done.json")
    if (
        protocol(root, data, plain, cfg) != read(out / "protocol.json")
        or m["source"] != digest(out / "protocol.json")
        or m["n"] != (128 if first else 10000)
        or (len(m["orders"]) != 2 if first else m["orders"] != cfg["orders"])
    ):
        raise ValueError("Different fit")
    models = {}
    for arm in HEADS:
        file = path / (arm + ".pt")
        if (
            digest(file) != m["fits"][arm]["weights"]
            or len(m["fits"][arm]["history"]) != len(m["orders"])
            or sum(m["widths"][arm]) != m["outputs"]
        ):
            raise ValueError("Unverified checkpoint")
        net = network(x.size(1), m["outputs"])
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        models[arm] = net.eval()
    return models, m["widths"]


def train(features, data, serial, plain, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    meta = protocol(root, data, plain, cfg)
    y, offsets = examples(data, cfg, meta["bins"])
    if not (len(y) == len(x) == 10000 and len(cfg["orders"]) == 18):
        raise ValueError("Training size")
    n = 128 if first else 10000
    offsets = offsets[: n + 1]
    widths, targets = labels(y, n)
    size = sum(widths["profile"])
    if not first and size != 133:
        raise ValueError("Different range")
    orders = (
        [order_hash(batches(offsets, i)) for i in range(2)] if first else cfg["orders"]
    )
    out = root / "profile_fit"
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    if not first:
        restore(root, data, plain, cfg, x, True)
    path = out / ("first" if first else "all")
    path.mkdir()
    fits = {}
    for arm in HEADS:
        torch.manual_seed(SEED)
        model = network(x.size(1), size)
        torch.manual_seed(SEED)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        lr = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, len(orders), eta_min=0.0003
        )
        hist = []
        for epoch, h in enumerate(orders):
            chunks = batches(offsets, epoch)
            if order_hash(chunks) != h:
                raise ValueError("Changed order")
            total = 0.0
            for idx in chunks:
                opt.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(
                    model(x[idx]), targets[arm][idx]
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total += float(loss.detach()) * len(idx)
            lr.step()
            hist.append(total / n)
            print(arm, epoch + 1, hist[-1], flush=True)
        p = path / (arm + ".pt")
        torch.save(model.state_dict(), p)
        fits[arm] = {"history": hist, "weights": digest(p)}
    record_json(
        path / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "widths": widths,
            "outputs": size,
            "n": n,
            "orders": orders,
            "fits": fits,
        },
    )
    restore(root, data, plain, cfg, x, first)
    print("sealed", n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    train(**vars(p.parse_args()))
