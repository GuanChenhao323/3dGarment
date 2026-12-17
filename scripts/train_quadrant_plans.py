"""Fit the original exact cover logits on equal-width regional visual projections."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import SEED, Slots, backbone, batches, order_hash, train_rows
from extract_frozen_vision import DIM, verify
from mate_image_features import BLOCK, parts
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_frozen_vision import checksum, matrix
from propose_bundle_graphs import FIT
from seam_fragments import signature

ARMS = ("local", "principal")


def regions(tower, features, split, n):
    if (split, n) not in (("train", 128), ("train", 10000), ("val", 500)):
        raise ValueError("Wrong split")
    p = read(features / "protocol.json")
    m = read(tower / "done.json")
    if p["source"] != digest(tower / "done.json") or m["source"] != digest(
        tower / "protocol.json"
    ):
        raise ValueError("Changed tower")
    data = np.empty((n, 4, DIM), np.float32)
    for start, path in parts(tower, split, n):
        size = min(n - start, BLOCK)
        info = read((features / path.name).with_suffix(".json"))
        if digest(path.with_suffix(".json")) != m["files"][path.name] or info[
            "stamp"
        ] != digest(features / "protocol.json"):
            raise ValueError("Wrong block")
        data[start : start + size] = verify(path, size, m["source"], info["renders"])
    return data


def basis(x, d):
    t = x.reshape(-1, x.shape[-1])
    center = t.mean(0, dtype=np.float64).astype(np.float32)
    y = t - center
    gram = (y.T @ y).astype(np.float64)
    values, v = np.linalg.eigh(gram)
    a = v[:, -d:][:, ::-1].copy()
    a *= np.sign(a[np.abs(a).argmax(0), np.arange(d)])
    return center, a.astype(np.float32), float(values[-d:].sum() / values.sum())


def transform(raw, state, k):
    x = ((raw - state["mean"]) / state["std"]).clip(-5, 5)
    if k == "principal":
        x = x - state["center"]
    elif k != "local":
        raise ValueError("Bad input")
    z = (x.reshape(-1, x.shape[-1]) @ state[k]).reshape(len(x), -1)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite features")
    return torch.from_numpy(z)


def fit(k, x, y, vocab, offsets, orders, folder):
    mu = x.mean(0)
    sd = x.std(0).clamp_min(0.01)
    x = ((x - mu) / sd).clamp(-5, 5)
    torch.manual_seed(SEED)
    net = Slots(x.shape[1], vocab)
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, len(orders), eta_min=0.0003
    )
    history = []
    for epoch, h in enumerate(orders):
        blocks = batches(offsets, epoch)
        if order_hash(blocks) != h:
            raise ValueError("Order drift")
        loss_sum = 0
        for ids in blocks:
            opt.zero_grad(set_to_none=True)
            loss = net.loss(x[ids], y[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            loss_sum += float(loss.detach()) * len(ids)
        scheduler.step()
        history.append(loss_sum / len(x))
        print(k, epoch + 1, history[-1], flush=True)
    path = folder / f"{k}.pt"
    torch.save({"mean": mu, "std": sd, "net": net.state_dict()}, path)
    return {
        "weights": digest(path),
        "history": history,
        "images": checksum(x.numpy()),
        "parameters": sum(v.numel() for v in net.parameters()),
    }


def run(features, data, serial, plain, paired, tower, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    n = 128 if first else 10000
    old = root.parent / "fit/all/done.json"
    if not (
        len(x) == 10000 and digest(old) == FIT and read(old)["orders"] == cfg["orders"]
    ):
        raise ValueError("Changed Mixed planner")
    keys, vocab, y, offsets = train_rows(data, paired, cfg, n)
    if not first and json.loads(json.dumps([keys, vocab])) != [
        read(old)["keys"],
        read(old)["vocab"],
    ]:
        raise ValueError("Changed menu")
    out = root / "quadrant_fit"
    out.mkdir(exist_ok=True)
    meta = {
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "boundary_bundles",
                "train_aligned_quotas",
                "train_pair_readout",
                "train_anonymous",
                "train_remaining_counts",
                "extract_frozen_vision",
                "mate_image_features",
                "project_frozen_vision",
                "propose_bundle_graphs",
            )
        ),
        "plan": digest(Path("docs/quadrant-plans.md")),
        "features": digest(features / "protocol.json"),
        "tower": digest(tower / "done.json"),
        "paired": cfg["paired"],
        "fit": FIT,
        "seed": SEED,
    }
    record_json(out / "protocol.json", meta)
    h = digest(out / "protocol.json")
    if not first and read(out / "first/done.json")["source"] != h:
        raise ValueError("Missing pilot")
    raw = regions(tower, features, "train", n)
    mean = raw.mean(0, dtype=np.float64).astype(np.float32)
    std = raw.std(0, ddof=1, dtype=np.float64).clip(0.01).astype(np.float32)
    if not first and any(
        checksum(v) != read(features / "protocol.json")[k]
        for k, v in (("mean", mean), ("std", std))
    ):
        raise ValueError("Different training inputs")
    center, a, share = basis(((raw - mean) / std).clip(-5, 5), 360)
    print("retained", share, flush=True)
    state = {
        "mean": mean,
        "std": std,
        "center": center,
        "principal": a,
        "local": matrix(DIM, 360),
    }
    folder = out / ("first" if first else "all")
    folder.mkdir()
    np.savez(folder / "basis.npz", **state)
    orders = (
        [order_hash(batches(offsets, e)) for e in range(2)] if first else cfg["orders"]
    )
    fits = {
        k: fit(k, transform(raw, state, k), y, vocab, offsets, orders, folder)
        for k in ARMS
    }
    record_json(
        folder / "done.json",
        {
            "source": h,
            "basis": digest(folder / "basis.npz"),
            "n": n,
            "keys": keys,
            "vocab": vocab,
            "orders": orders,
            "share": share,
            "fits": fits,
        },
    )
    print("complete", n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "tower", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
